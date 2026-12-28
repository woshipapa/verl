"""Synthetic CPU probes of two separate RLinf worker paths at pinned sources.

Only the Python group methods are extracted. The engine boundary returns
controlled suffixes. No engines, workers, model weights or GPU calls run.
"""

from __future__ import annotations
import asyncio
import ast
from copy import deepcopy
import copy
import inspect
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from .pins import verify, check, sha
from .continuation import Progress, merge_segments, terminal

FILES = {
    "sglang": (
        "SGLangWorker",
        "29e49d5a52ac199d46f040244af9c89c0cf8ac091eed1b23da24e0d50a6cb0ef",
    ),
    "vllm": (
        "VLLMWorker",
        "68f9eb065809490189586d034af27c59de025c67722abfbbaf8c5f843a4cce51",
    ),
}


def method(root, engine):
    name, want = FILES[engine]
    path = Path(root, "rlinf/workers/rollout", engine, engine + "_worker.py")
    check(path.resolve(strict=True) == path and path.is_file(), "worker file")
    data = path.read_bytes()
    check(sha(data) == want, "worker version")
    (cls,) = (
        n
        for n in ast.parse(data).body
        if isinstance(n, ast.ClassDef) and n.name == name
    )
    (fn,) = (
        f
        for f in cls.body
        if isinstance(f, ast.AsyncFunctionDef) and f.name == "_async_generate_group"
    )
    scope = {"copy": copy, "asyncio": asyncio}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), scope)
    return scope[fn.name]


def segment(tokens, reason):
    return dict(
        output_ids=list(tokens),
        meta_info=dict(
            finish_reason=dict(type=reason),
            output_token_logprobs=[(-v / 100, v, None) for v in tokens],
        ),
    )


async def check_sg(cls, fn, first, n, limit):
    prompt = [201, 202, 203]
    grp = cls(id=1, input_ids=prompt, answer={}, group_size=1)
    values = list(range(1, first + n + 1))
    a = segment(values[:first], "abort")
    b = segment(values[first:], "stop")
    grp.record_sglang_result(0, deepcopy(a))
    calls = []

    async def simulate(
        *, input_ids, image_data, sampling_params, return_logprob, request_info
    ):
        check(return_logprob is True and image_data is None, "engine flags")
        calls.append((input_ids, sampling_params["max_new_tokens"]))
        return deepcopy(b), request_info

    owner = NS(
        _sampling_params=dict(max_new_tokens=limit),
        _return_logprobs=True,
        log_warning=lambda msg: None,
        _logger=None,
        async_generate=simulate,
    )
    await fn(owner, grp)
    check(grp.idx_completed == {0} and not grp.idx_aborted, "complete")
    rec = grp.results[0]
    kept = rec["meta_info"]["output_token_logprobs"]
    check(rec["output_ids"] == values, "suffix IDs")
    if first == limit:
        check(n == 0 and not calls and len(kept) == first, "no duplicate cap")
    else:
        state = Progress("x", tuple(prompt), tuple(a["output_ids"]), limit)
        state.check_received(*calls[0])
        check(
            len(calls) == 1
            and len(kept) == n
            and kept == b["meta_info"]["output_token_logprobs"],
            "suffix-only metadata reproducer",
        )
        merged = merge_segments([a, b], values, limit, contract="sglang-suffix")
        check(merged == tuple(-v / 100 for v in values), "diagnostic LP")
        try:
            merge_segments([rec], values, limit)
        except ValueError:
            pass
        else:
            raise AssertionError("missing LP admitted")
    return dict(
        engine="sglang",
        prior=first,
        new=n,
        limit=limit,
        ids=len(values),
        logp=len(kept),
        calls=len(calls),
    )


async def check_vllm(cls, fn, first, limit):
    g = cls(id=2, input_ids=[100, 101], answer={}, group_size=1)
    tokens = list(range(1, first + 1))
    item = NS(token_ids=tokens, finish_reason="abort")

    def add(next_output, aggregate):
        check(aggregate, "append")
        item.token_ids = item.token_ids + next_output.outputs[0].token_ids
        item.finish_reason = next_output.outputs[0].finish_reason

    g.record_vllm_result(0, NS(outputs=[item], add=add))
    calls = []

    async def simulate(input_ids, image_data, sampling_params):
        calls.append((input_ids, sampling_params.max_tokens))
        return [NS(outputs=[NS(token_ids=[51], finish_reason="length")])]

    owner = NS(_sampling_params=NS(max_tokens=limit), _logger=None, generate=simulate)
    issue = False
    try:
        await fn(owner, g)
    except KeyError as e:
        check(
            e.args == (0,)
            and first == limit
            and not calls
            and not g.idx_aborted
            and not g.idx_completed
            and item.finish_reason == "length",
            "unexpected cap error",
        )
        issue = True
    if first < limit:
        check(
            len(calls) == 1 and g.idx_completed == {0} and not g.idx_aborted,
            "generated",
        )
        Progress("x", tuple(g.input_ids), tuple(tokens), limit).check_received(
            *calls[0]
        )
        check(item.token_ids == tokens + [51], "suffix append")
    else:
        check(issue and terminal(tokens, [-1.0] * first, limit), "strict cap")
    return dict(
        engine="vllm",
        prior=first,
        limit=limit,
        calls=len(calls),
        key_error_at_cap=issue,
    )


async def main(root):
    root = Path(root).resolve(strict=True)
    commit = verify("rlinf", root)
    from rlinf.data.schema.reasoning_requests import SeqGroupInfo

    check(
        Path(inspect.getfile(SeqGroupInfo)).resolve()
        == root / "rlinf/data/schema/reasoning_requests.py",
        "schema origin",
    )
    s = method(root, "sglang")
    v = method(root, "vllm")
    rows = [
        await check_sg(SeqGroupInfo, s, a, b, k)
        for a, b, k in [(2, 1, 4), (1, 3, 7), (4, 2, 6), (4, 0, 4)]
    ]
    rows += [
        await check_vllm(SeqGroupInfo, v, a, b)
        for a, b in [(1, 2), (2, 3), (1, 1), (3, 3), (6, 6)]
    ]
    print(
        json.dumps(
            dict(
                scope="CPU extracted worker methods and real schema with synthetic engine replies",
                commit=commit,
                rows=rows,
            )
        )
    )


if __name__ == "__main__":
    asyncio.run(asyncio.wait_for(main(sys.argv[1]), 30))
