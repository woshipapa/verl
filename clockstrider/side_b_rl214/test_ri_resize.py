"""Pinned RLinf managers and scheduler loop, with CPU request/reply channels."""

import asyncio
import logging
import json
import sys
from types import SimpleNamespace as NS
from .upstream import dynamic
from .pins import check
from .test_ri_transition import Reply, Channel


async def run(root, tp, initial, wait, train_steps, batch):
    api, proof = dynamic("rlinf", str(root))
    cfg = NS(
        algorithm=NS(group_size=2, n_minibatches=train_steps),
        data=NS(rollout_batch_size=batch),
        rollout=NS(max_running_requests=max(8, batch // 2)),
    )
    count = 8 // tp
    place = NS(
        _components=["actor", "rollout"],
        _cluster_num_gpus=8,
        actor_dp_size=initial,
        actor_world_size=initial,
        rollout_world_size=8,
        rollout_num_model_instances=count,
    )
    trace = []
    allocations = []
    widths = []
    queues = []
    live = [list(range(i, batch, count)) for i in range(count)]

    def create(name):
        j = len(queues)
        check(name.endswith("_" + str(j)), "per-instance endpoint")
        queues.append(Channel(api, j, live, trace, 2 * batch // count))
        return queues[-1]

    logger = logging.getLogger(__name__)
    rollout = api.manager(cfg, place, True, wait, create, logger)

    class Endpoint:
        def put(self, payload, *, key, async_op):
            check(key and async_op, "actor send")
            if not allocations:
                check(
                    payload is None
                    and sorted(i for row in live for i in row) == list(range(batch)),
                    "preprocess barrier",
                )
            n = payload["world_size"] if payload is not None else actor.current_gpu_num
            check(
                n + rollout.current_gpu_num <= 8 and n in state.actor_valid_dp_sizes,
                "non-overlapping allocation",
            )
            allocations.append(n)
            return Reply()

        def get(self, *, key, async_op):
            check(
                key and async_op and len(allocations) == len(widths) + 1,
                "actor receive",
            )
            check(allocations[-1] == actor.current_gpu_num, "actor scale applied")
            widths.append((actor.current_gpu_num, rollout.current_gpu_num))
            # Supply one remaining group on the first live rollout, except
            # after a wait. No mock scheduling or actor resize decisions.
            survivor = next(
                (i for i, row in enumerate(live) if row and not queues[i].closed), None
            )
            if len(widths) < train_steps:
                check(survivor is not None, "lost simulated survivor")
            for i, row in enumerate(live):
                if i == survivor and len(widths) < train_steps:
                    row[:] = row[:1]
                else:
                    row.clear()
            return Reply()

    actor = api.actor(cfg, place, True, wait, lambda name: Endpoint(), logger)
    managers = {"rollout": rollout, "actor": actor}
    state = api.state(cfg, 8, managers)
    for m in managers.values():
        m.bind_scheduler_state(state)
    worker = NS(
        cfg=cfg,
        component_managers=managers,
        workflow=list(managers),
        scheduler_state=state,
        log_warning=lambda msg: check(False, msg),
        log_info=lambda msg: None,
    )
    await api.worker.pre_process(worker)
    try:
        await api.worker.main_loop(worker)
    except AssertionError as e:
        import traceback

        here = traceback.extract_tb(e.__traceback__)[-1]
        check(
            wait
            and batch == 16
            and train_steps == 4
            and here.name == "try_allocate"
            and here.lineno in (880, 881)
            and state.actor_valid_dp_sizes == [1, 2, 4]
            and actor.current_gpu_num == 4
            and state.available_gpu_num == 4
            and rollout.current_gpu_num == 0,
            "unexpected scheduler error",
        )
        return dict(
            tp=tp,
            initial=initial,
            wait=wait,
            steps=train_steps,
            batch=batch,
            actor_commands=allocations,
            actor_and_rollout=widths,
            assertion=here.name,
            valid_dp=state.actor_valid_dp_sizes,
            available=state.available_gpu_num,
        )
    check(
        not (wait and batch == 16 and train_steps == 4), "expected upper DP assertion"
    )
    check(
        len(widths) == train_steps and len(allocations) == train_steps + 1,
        "resize count",
    )
    check(
        allocations[0] == allocations[-1] == actor.current_gpu_num == initial,
        "actor restored",
    )
    check(
        rollout.current_gpu_num == 0 and all(q.closed and not q.rx for q in queues),
        "rollout offload",
    )
    waits = sum(e[0] == "Wait_For_Finish" for e in trace)
    migrated = sum(e[0] == "Migrate_Out" for e in trace)
    check(all(sum(w) == 8 for w in widths), "GPU conservation")
    check(
        (waits > 0) == wait and (allocations[-2] == 8) == wait,
        f"wait-before-last selection {allocations} {waits} {trace[-8:]}",
    )
    check(state.get_component_instance_num("actor") == initial, "manager state")
    return dict(
        tp=tp,
        initial=initial,
        wait=wait,
        steps=train_steps,
        batch=batch,
        actor_commands=allocations,
        actor_and_rollout=widths,
        migrated=migrated,
        waits=waits,
        methods=len(proof["entries"]),
    )


if __name__ == "__main__":
    for tp in (1, 2):
        for initial in (2, 4):
            for wait in (True, False):
                for steps, batch in ((2, 16), (4, 32), (4, 16)):
                    print(
                        json.dumps(
                            asyncio.run(
                                asyncio.wait_for(
                                    run(sys.argv[1], tp, initial, wait, steps, batch),
                                    10,
                                )
                            )
                        ),
                        flush=True,
                    )
