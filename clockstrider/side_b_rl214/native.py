"""Original dispatch and estimator functions for the pinned three-repository study.

A route uses all native servers by default. Planning can change admission before
routing. The reference entry never consumes a hardware estimate or a priority.
"""

from types import SimpleNamespace as NS
from functools import lru_cache
from pathlib import Path
import random
import math
import inspect
import numpy as np
import torch
from .pins import check, sha, digest, verify, PINS

SLOTS = 16
WORLD = 8


def native_pool(kind):
    check(kind in PINS, "unknown framework")
    return tuple(range(4 if kind == "rlinf" else 8))


def code(kind, root, fn):
    obj = inspect.unwrap(fn)
    path = Path(inspect.getfile(obj)).resolve()
    rel = str(path.relative_to(Path(root).resolve()))
    fingerprint = sha(path.read_bytes())
    check(PINS[kind]["files"][rel] == fingerprint, "unexpected module")
    return dict(entry=fn.__qualname__, file_sha256=fingerprint)


@lru_cache
def bindings(kind, root):
    verify(kind, root)

    def proof(fn):
        return code(kind, root, fn)

    if kind == "rp":
        from .rollpacker import native

        x = native(Path(root))
        meta = dict(
            loader="Pinned RollPacker methods hosted on the shared actor path.",
            files=x.sources,
            dispatch=proof(x.get_available_dp_rank),
            grpo=proof(x.compute_advantage),
        )
        return x, meta
    if kind == "rlinf":
        from rlinf.algorithms.advantages import compute_grpo_advantages as grpo
        from rlinf.workers.dynamic_scheduler.utils import get_valid_dp_sizes
        from rlinf.data.schema.reasoning_requests import (
            build_rollout_requests_from_batch as split,
        )

        return NS(split=split, grpo=grpo, valid=get_valid_dp_sizes), dict(
            loader="Static disaggregated FSDP2 placement, no Megatron AUTO worker.",
            dispatch=proof(split),
            grpo=proof(grpo),
            valid=proof(get_valid_dp_sizes),
        )
    check(kind == "verl", "approved cell")
    from verl import DataProto
    from verl.workers.rollout.router import GlobalRequestLoadBalancer
    from verl.trainer.ppo.core_algos import compute_grpo_outcome_advantage

    return NS(
        Proto=DataProto,
        Balancer=GlobalRequestLoadBalancer,
        grpo=compute_grpo_outcome_advantage,
    ), dict(
        loader="veRL native least-inflight router",
        dispatch=proof(GlobalRequestLoadBalancer.acquire_server),
        grpo=proof(compute_grpo_outcome_advantage),
    )


def native(kind, root, ids, handles):
    """Native reference and L2-only both enter here with input order unchanged."""
    return place(kind, root, ids, handles, native_pool(kind))


def place(kind, root, ids, handles, active):
    width = 4
    order = list(range(SLOTS))
    check(
        len(ids) == SLOTS
        and all(len(x) > 0 for x in ids)
        and all(ids[j] == ids[j ^ 1] for j in order[::2]),
        "prompt pairs",
    )
    check(
        len(active) in (2, 4, 8) and set(active) <= set(native_pool(kind)),
        "eligible servers",
    )
    x, context = bindings(kind, root)
    check(
        len(ids) == SLOTS
        and all(type(i) is int for i in active)
        and len(set(active)) == len(active)
        and len(handles) == 8
        and all(0 <= g < 8 for g in active),
        "native world",
    )
    assignments = [[] for _ in range(8)]
    if kind == "verl":
        state = random.getstate()
        random.seed(214)
        try:
            router = x.Balancer(
                {str(i): handles[i] for i in active}, full_determinism=False
            )
            for j in order:
                sid, handle = router.acquire_server(f"request{j}")
                check(handle is handles[int(sid)], "actor handle identity")
                assignments[int(sid)].append(j)
            check(router.get_total_inflight() == SLOTS, "admission count")
            # The scheduling instance is per batch. Close all its bookings.
            for gpu, row in enumerate(assignments):
                for slot in row:
                    router.release_server(str(gpu), request_id=f"request{slot}")
            check(router.get_total_inflight() == 0, "router drained")
        finally:
            random.setstate(state)
    elif kind == "rp":
        state = NS(
            mp_rank_zero={g: handles[g] for g in range(8)},
            first_half_ranks=set(active),
            load_balance_coordinator={g: 0 for g in range(8)},
            max_running_requests=SLOTS,
        )
        stream = x.get_available_dp_rank(state, first_half=len(active) < 8)
        batch = x.DataProto.from_dict(tensors={"slot": torch.tensor(order)})
        for j in batch.batch["slot"].tolist():
            g, cap = next(stream)
            check(g in active and cap > 0, "RollPacker committed capacity")
            assignments[g].append(j)
            state.load_balance_coordinator[g] += 1
    elif kind == "rlinf":
        check([v ^ 1 for v in order[::2]] == list(order[1::2]), "whole response pairs")
        cfg = NS(
            algorithm=NS(group_size=2, n_minibatches=1), data=NS(rollout_batch_size=8)
        )
        check(
            width in x.valid(cfg, 8, 1) and max(active) < 8 - width,
            "valid disaggregation",
        )
        rows = [ids[j] for j in order[::2]]
        meta = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(u) for u in rows], batch_first=True, padding_side="left"
        )
        # Only the upstream collator sees left padding. Verify removal on
        # the actual returned request before any model call.
        groups = x.split(
            dict(
                prompt=meta,
                length=torch.tensor(list(map(len, rows))),
                answer=[{} for _ in rows],
                image_data=[[] for _ in rows],
                multi_modal_inputs=[None] * len(rows),
            ),
            group_size=2,
            split_size=len(active),
            enforce_divisible_batch=False,
        )
        seen = []
        for g, group in zip(active, groups, strict=True):
            check(group.n == 2, "group size")
            for tok in group.input_ids:
                j = order[2 * len(seen)]
                check(tok == ids[j] == ids[j ^ 1], "upstream collation round trip")
                assignments[g].extend([j, j ^ 1])
                seen.append(j)

    check(
        {i for i, rows in enumerate(assignments) if rows} == set(active),
        "pool membership",
    )
    check(
        sorted(s for slots in assignments for s in slots) == order,
        "all requests assigned once",
    )
    return tuple(tuple(slots) for slots in assignments), dict(
        **context,
        framework=kind,
        commit=PINS[kind]["commit"],
        schedule_sha256=digest(assignments),
    )


def advantage(kind, root, entries):
    x, _ = bindings(kind, root)
    count = len(entries)
    check(
        count in (4, 12, 16) and len(set(r["slot"] for r in entries)) == count,
        "one complete wave",
    )
    for a, b in zip(entries[::2], entries[1::2], strict=True):
        check(
            a["slot"] % 2 == 0
            and b["slot"] == a["slot"] + 1
            and 0 <= a["slot"] < SLOTS
            and a["prompt"] == b["prompt"],
            "same GRPO pair",
        )
    lengths = [len(e["tokens"]) for e in entries]
    check(
        min(lengths) > 0 and all(len(e["tokens"]) == len(e["logp"]) for e in entries),
        "behavior LP",
    )
    mask = torch.arange(max(lengths))[None, :] < torch.tensor(lengths)[:, None]

    # This is a deterministic systems reward, no answer or external judge.
    # No text is executed. Local diagnostics make no correctness claim.
    def reward(e):
        check(
            all(math.isfinite(v) and v <= 0 for v in e["logp"]),
            "valid behavior log probabilities",
        )
        ts = e["tokens"]
        diversity = len(set(zip(ts, ts[1:]))) / (len(ts) - 1) if len(ts) > 1 else 0
        return diversity + 0.01 * sum(e["logp"]) / len(ts)

    rewards = torch.tensor([reward(e) for e in entries], dtype=torch.float32)
    end = mask.long().sum(-1) - 1
    terminal = torch.zeros_like(mask, dtype=torch.float32)
    terminal[torch.arange(count), end] = rewards
    if kind == "rp":
        proto = x.DataProto.from_dict(tensors={"response_level_rewards": rewards})
        std = x.group_reward_norm(proto, n_sample=2).batch["response_level_rewards"]
        terminal[torch.arange(count), end] = std
        batch = x.DataProto.from_dict(tensors={"token_level_rewards": terminal})
        result = x.compute_advantage(
            batch,
            gamma=1.0,
            lambd=1.0,
            adv_estimator="grpo",
            response_mask=mask.float(),
        )
        values = result.batch["advantages"]
    elif kind == "rlinf":
        values, _ = x.grpo(rewards, mask.T.float(), 2)
        values = values.T
    else:
        batch = x.Proto.from_dict(
            tensors={"token_level_rewards": terminal, "response_mask": mask}
        )
        values, _ = x.grpo(
            batch.batch["token_level_rewards"],
            batch.batch["response_mask"],
            np.arange(count) // 2,
        )
    check(
        values.shape == mask.shape
        and torch.isfinite(values).all()
        and (values[~mask] == 0).all(),
        "finite GRPO and valid lengths",
    )
    for j, e in enumerate(entries):
        e["advantages"] = values[j, : lengths[j]].tolist()
    return dict(
        reward="bigram diversity + 0.01 * mean behavior log probability",
        scores=rewards.tolist(),
        groups=[e["slot"] // 2 for e in entries[::2]],
        advantages_sha256=digest([e["advantages"] for e in entries]),
        count=int(mask.sum()),
        adv_nonzero=int((values[mask] != 0).sum()),
    )
