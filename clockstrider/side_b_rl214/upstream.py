"""Original strategy-transition entry points. Import each stack independently.

CPU fixtures provide service boundaries, not alternate dispatch decisions.
A production caller owns the upstream workers, channels and measurement.
"""

from functools import lru_cache
import inspect
from pathlib import Path
from types import SimpleNamespace as NS
from .pins import PINS, check, verify, sha

RP_PATH = "roll/distributed/scheduler/"
RL_PATH = "rlinf/workers/dynamic_scheduler/"
MORE = {
    "rp": {
        RP_PATH
        + "async_generate_scheduler.py": "75c847be0e9976d37cc18f1c61e01a154af9da7c56e6e7158c56697b94de8c2e",
    },
    "rlinf": {
        RL_PATH
        + "manager.py": "895c841171aa626b3f9e2a1bae20dc96c2c843ac31596db1d0cbd901742cccd3",
        RL_PATH
        + "scheduler_worker.py": "f927c21db4b9a55be911dd2e99c6c5f7145d969b678f612adf5f12c5c99e13e6",
    },
}


def hashes(kind, root):
    root = Path(root).resolve(strict=True)
    check(__debug__ and kind in MORE, "check upstream with assertions enabled")
    verify(kind, root)
    for rel, want in MORE[kind].items():
        path = root / rel
        check(
            path.resolve(strict=True) == path
            and path.is_file()
            and sha(path.read_bytes()) == want,
            "transition source mismatch",
        )
    return {**PINS[kind]["files"], **MORE[kind]}


@lru_cache
def dynamic(kind, root):
    root = Path(root).resolve(strict=True)
    files = hashes(kind, root)
    entries = []

    def trace(cls, *methods):
        for name in methods:
            f = inspect.unwrap(getattr(cls, name))
            path = Path(inspect.getfile(f)).resolve(strict=True)
            rel = str(path.relative_to(root))
            check(sha(path.read_bytes()) == files[rel], "upstream source origin")
            entries.append(
                dict(
                    file=rel,
                    entry=f.__qualname__,
                    line=f.__code__.co_firstlineno,
                    sha256=files[rel],
                )
            )

    if kind == "rlinf":
        from rlinf.workers.dynamic_scheduler.manager import ActorManager, RolloutManager
        from rlinf.workers.dynamic_scheduler.utils import (
            DynamicSchedulerState,
            RolloutAction,
            RolloutReport,
            RolloutScheduleInfo,
        )
        from rlinf.workers.dynamic_scheduler.scheduler_worker import SchedulerWorker

        trace(SchedulerWorker, "pre_process", "main_loop")
        trace(
            RolloutManager,
            "pre_process",
            "pre_process_impl",
            "release_or_allocate",
            "release_resource",
            "allocate_resource",
            "report",
            "migrate_policy",
            "find_release_instance_num_needed",
            "migrate",
            "migrate_out",
            "migrate_in",
            "assign_sequences",
            "_assign_sequences_sequential",
            "finish",
        )
        trace(
            ActorManager,
            "pre_process_impl",
            "wait_for_actor_update",
            "try_allocate",
            "release_or_allocate",
            "allocate_resource",
            "release_resource",
            "scale",
            "main_loop_finalize",
        )
        trace(DynamicSchedulerState, "__init__", "update")
        api = NS(
            worker=SchedulerWorker,
            manager=RolloutManager,
            actor=ActorManager,
            state=DynamicSchedulerState,
            action=RolloutAction,
            report=RolloutReport,
            info=RolloutScheduleInfo,
        )
    else:
        from roll.distributed.scheduler.multi_async_generate_scheduler import (
            MultiAsyncDynamicSamplingScheduler as multi,
        )
        from roll.distributed.scheduler.async_generate_scheduler import (
            AsyncDynamicSamplingScheduler as single,
        )
        from roll.distributed.scheduler.protocol import DataProto
        from roll.utils.functionals import GenerateRequestType

        # Ray wraps the class. CPU testing and in-process hosts bind only
        # original methods. The runtime actor classes remain available.
        m = multi.__ray_metadata__.modified_class.__mro__[1]
        s = single.__ray_metadata__.modified_class.__mro__[1]
        trace(
            m,
            "reset_status",
            "get_batch",
            "get_available_dp_rank",
            "migrate_requests",
            "migrate_response",
            "prefetch_completed_requests",
        )
        trace(
            s,
            "get_batch",
            "get_available_dp_rank",
            "migrate_requests",
            "migrate_response",
        )
        trace(DataProto, "from_single_dict", "concat")
        api = NS(
            multi_actor=multi,
            single_actor=single,
            multi=m,
            single=s,
            proto=DataProto,
            command=GenerateRequestType,
        )
    return api, dict(framework=kind, commit=PINS[kind]["commit"], entries=entries)
