"""CPU exercise of original RLinf methods using deterministic in-memory service replies."""

import asyncio
import logging
from types import SimpleNamespace as NS
from .upstream import dynamic
from .pins import check


class Reply:
    def __init__(self, x=None):
        self.x = x

    async def async_wait(self):
        return self.x


class Channel:
    def __init__(self, api, i, live, trace, total):
        self.api, self.i, self.live, self.trace, self.total = api, i, live, trace, total
        self.rx = []
        self.closed = False

    def put(self, r, *, key, async_op):
        check(key and async_op and not self.closed, "command")
        k = r.action
        a = self.api.action
        b = self.live[self.i]
        q = self.api.info(instance_id=self.i, action=k)
        if k == a.Report:
            q.report = self.api.report(
                total_tasks=self.total,
                running_tasks=len(b),
                completed_tasks=self.total - len(b),
            )
        elif k == a.Migrate_Out:
            q.data = [NS(slot=z, num_aborted=1) for z in b]
            b.clear()
        elif k == a.Migrate_In:
            b.extend(z.slot for z in r.data)
        elif k in (a.Finish, a.Wait_For_Finish):
            self.closed = True
            q.action = a.Offloaded
        else:
            raise ValueError(k)
        self.trace.append([k.name, self.i, list(b)])
        if k != a.Migrate_In:
            self.rx.append(q)
        return Reply()

    def get(self, *, key, async_op):
        check(key and async_op and len(self.rx) == 1, "one reply")
        return Reply(self.rx.pop())


async def run(root, tp, world_actor):
    api, proof = dynamic("rlinf", str(root))
    cfg = NS(
        algorithm=NS(group_size=2, n_minibatches=2),
        data=NS(rollout_batch_size=16),
        rollout=NS(max_running_requests=8),
    )
    n = 8 // tp
    placement = NS(
        _components=["actor", "rollout"],
        rollout_world_size=8,
        rollout_num_model_instances=n,
        actor_world_size=world_actor,
    )
    history = []
    live = [list(range(i, 16, n)) for i in range(n)]
    channels = []

    def new(name):
        i = len(channels)
        check(name.endswith("_" + str(i)), "channel")
        channels.append(Channel(api, i, live, history, 32 // n))
        return channels[-1]

    m = api.manager(cfg, placement, True, False, new, logging.getLogger(__name__))
    events = []

    class Actor:
        model_parallel_size = 1
        current_instance_num = world_actor

        async def pre_process(self):
            events.append(["pre", m.current_gpu_num])
            check(
                sorted(z for row in live for z in row) == list(range(16)),
                "upstream sequential migration lost a group",
            )
            check(m.current_gpu_num == 8 - world_actor, "half-task barrier")

        async def wait_for_actor_update(self):
            events.append(["wait", m.current_gpu_num])
            # Feed a count-only report. The first surviving rollout has one
            # unfinished group. The other groups leave the queue.
            for i, slots in enumerate(live):
                if (
                    state.get_component_instance_num("actor") == world_actor
                    and i == m.current_instance_offset
                ):
                    slots[:] = slots[:1]
                else:
                    slots.clear()

        async def release_or_allocate(self, train_iter):
            count = state.available_gpu_num
            events.append(["actor", train_iter, count])
            self.current_instance_num += count
            return 0, count

    owners = {"rollout": m, "actor": Actor()}
    state = api.state(cfg, 8, owners)
    m.bind_scheduler_state(state)
    worker = NS(
        cfg=cfg,
        component_managers=owners,
        workflow=list(owners),
        scheduler_state=state,
        log_warning=lambda msg: check(False, msg),
        log_info=lambda msg: None,
    )
    await api.worker.pre_process(worker)
    check(state.actor_valid_dp_sizes == [1, 2, 4, 8], "actor DP divisors")
    await api.worker.main_loop(worker)
    check(
        m.current_instance_num == m.current_gpu_num == state.available_gpu_num == 0,
        "release",
    )
    check(all(c.closed and not c.rx for c in channels), "undrained channel")
    migrated = [x[1] for x in history if x[0] == "Migrate_Out"]
    check(migrated == list(range(4 // tp)), "TP boundaries")
    check(
        events[2] == ["actor", 0, 4 - world_actor] and events[-1] == ["actor", 1, 0],
        "actor allocation",
    )
    check(
        sum(1 for k, _, _ in history if k == "Report") == n + (8 - world_actor) // tp,
        "native report count",
    )
    return dict(
        tp=tp,
        initial_actor=world_actor,
        first_threshold=16,
        events=events,
        migrated=migrated,
        methods=len(proof["entries"]),
    )


if __name__ == "__main__":
    import sys
    import json

    for tp in (1, 2):
        for width in (2, 4):
            print(
                json.dumps(
                    asyncio.run(asyncio.wait_for(run(sys.argv[1], tp, width), 10))
                )
            )
