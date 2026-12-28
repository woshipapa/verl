"""Pure CPU source-contract test for the pinned RollPacker and vLLM 0.8.4.

Extract only the small, verified Python accessors for the two engine branches.
The receiver is RollPacker's original bound method. No model or service starts.
"""

from __future__ import annotations
import ast
from pathlib import Path
import subprocess
from types import SimpleNamespace as NS
import threading
import torch
from .upstream import dynamic
from .pins import sha, check
from .continuation import Progress, normalize

VER = "dc1b4a6f1300003ae27f033afbdff5e2683721ce"
STRATEGY = "roll/distributed/strategy/vllm_strategy.py"
FILES = {
    STRATEGY: "bdd8d515e5716df386b45eeb82342270f4ec60c2247d5bd3a26fa316555eb7e1",
    "vllm/v1/engine/detokenizer.py": "08caf6f71d3d7ec477d4d932b6e326b4ccd4dee3b5474822aaea6e4ebff380db",
    "vllm/sequence.py": "7526ebb9bc571c8f9aa5f68eb561e3e8c38547dfb91783e6ebe7dd61cac3ff4c",
}


def entry(root, rel, cls, name):
    if rel == STRATEGY:
        data = Path(root, rel).read_bytes()
    else:
        data = subprocess.check_output(
            ["git", "-C", str(root), "show", VER + ":" + rel]
        )
    check(sha(data) == FILES[rel], "unknown source")
    tree = ast.parse(data)
    if cls:
        (tree,) = (
            t for t in tree.body if isinstance(t, ast.ClassDef) and t.name == cls
        )
    (fn,) = (t for t in tree.body if isinstance(t, ast.FunctionDef) and t.name == name)
    scope = {}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), rel, "exec"), scope)
    return scope[name]


def check_case(m, receiver, info, prompt, output, budget):
    s = object.__new__(receiver)
    s.migrate_lock = threading.RLock()
    s.progress_profile = False
    s.migrate_completion_ranks = {}
    s.migrate_waiting_reqs = []
    s.generation_config = dict(num_return_sequences=2, max_new_tokens=budget)
    s.force_max_new_tokens = None
    s.meta_info = {}
    s.response_callback_fn = None
    s.requests_buffers = {
        "demo": m.proto.from_single_dict(
            dict(
                input_ids=torch.tensor([prompt]),
                attention_mask=torch.ones((1, len(prompt))),
                position_ids=torch.arange(len(prompt))[None, :],
            )
        )
    }
    s.migrate_response(info, 4, None)
    (q,) = s.migrate_waiting_reqs
    return dict(
        prefix_ok=q.batch["input_ids"].tolist() == [prompt + output],
        received_prefix=int(q.batch["input_ids"].numel()),
        expected_prefix=len(prompt + output),
        received_budget=q.meta_info["max_new_tokens"],
        expected_budget=budget - len(output),
    )


def run(rp, v):
    m, p = dynamic("rp", str(rp))
    proc0 = entry(rp, STRATEGY, None, "post_process_seq_groups")
    proc1 = entry(rp, STRATEGY, None, "post_process_request_states")
    output_ids = entry(
        v, "vllm/v1/engine/detokenizer.py", "IncrementalDetokenizer", "output_token_ids"
    )
    get = entry(v, "vllm/sequence.py", "SequenceData", "get_token_ids")
    get_seq = entry(v, "vllm/sequence.py", "Sequence", "get_token_ids")
    results = []
    separate = []
    for n in (1, 3, 7):
        prompt = [11, 12, 13, 14, 15]
        output = list(range(80, 80 + n))
        d = NS(_cached_all_token_ids=prompt + output)
        d.get_token_ids = lambda: get(d)
        seq = NS(prompt_token_ids=prompt, data=d)
        seq.get_token_ids = lambda: get_seq(seq)
        v0 = proc0([NS(request_id="demo", get_seqs=lambda: [seq])])
        prop = type("Detokenizer", (), {"output_token_ids": output_ids})()
        prop.token_ids = prompt + output
        prop.prompt_len = len(prompt)
        check(prop.output_token_ids == output, "unexpected output semantics")
        v1 = proc1([NS(request_id="demo", prompt_token_ids=prompt, detokenizer=prop)])
        original = [dict(v1[0])]
        state = Progress("demo", tuple(prompt), tuple(output), 20)
        expected = {"demo": state}
        check(normalize(v0, expected) == v0, "reference changed")
        try:
            normalize(v1, expected)
        except ValueError as e:
            check("prefix contract" in str(e), "unrelated failure")
        else:
            raise AssertionError("incomplete V1 was accepted")
        corrected = normalize(v1, expected, contract="v1-suffix")
        check(
            original == v1 and corrected == v0, "raw mutation or prefix reconstruction"
        )
        for cls in (m.multi, m.single):
            test = check_case(m, cls, corrected, prompt, output, 20)
            check(
                test["prefix_ok"]
                and test["expected_budget"] == test["received_budget"],
                "diagnostic",
            )
            separate.append(dict(scheduler=cls.__name__, generated=n, **test))
            for engine, records in (("v0", v0), ("v1", v1)):
                row = check_case(m, cls, records, prompt, output, 20)
                if engine == "v0":
                    check(
                        row["prefix_ok"]
                        and row["received_budget"] == row["expected_budget"],
                        "V0 contract changed",
                    )
                else:
                    check(
                        not row["prefix_ok"]
                        and row["received_budget"] - row["expected_budget"]
                        == len(prompt),
                        "V1 contract changed, re-audit",
                    )
                results.append(
                    dict(scheduler=cls.__name__, engine=engine, generated=n, **row)
                )
    return dict(
        scope="CPU contract reproduction with synthetic tokens only. No hardware, no inferred result.",
        rp=p["commit"],
        vllm=VER,
        sources=FILES,
        cases=results,
        diagnostic_v1_adapter=separate,
        no_replay_verified=False,
        table_eligible=False,
    )


if __name__ == "__main__":
    import sys
    import json

    print(json.dumps(run(*sys.argv[1:])))
