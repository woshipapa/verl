"""Exact upstream Python files used by each native router and GRPO estimator."""

from pathlib import Path
import json
from hashlib import sha256

PINS = {
    "rlinf": {
        "commit": "d65825d4999ddc961b77d1ae574909131fd360ba",
        "files": {
            "rlinf/algorithms/advantages.py": "7d09b4811c7cdb35a110686294eb7d7748ab1cf3cb7752938fd9c2e2724980ad",
            "rlinf/algorithms/losses.py": "08b370e317cbed3af45bf2cd744ca5b6131c065d10571cefec5e2941b4dc59dd",
            "rlinf/data/schema/reasoning_requests.py": "b80786ccc456e7b68606ec6af7fae66dd13feb0f8d45df14334da548924f6f0f",
            "rlinf/workers/dynamic_scheduler/utils.py": "448dc712355f988cc4c69748016e0130672f008f90b28b3acc3023c5d6ea76b6",
        },
    },
    "rp": {
        "commit": "1dc8aae739ec4e5651929bd0c9c225b41dcb30f1",
        "files": {
            "roll/distributed/scheduler/multi_async_generate_scheduler.py": "87ddd5449c53a86f06d0a87bda3ed5ef5e021e553ac3cd25fb21750691c726ae",
            "roll/distributed/scheduler/protocol.py": "1a47b8ee4e9407de425a3e2bd43494e203ea27bc04ce31192d8316cf8c3dd2cd",
            "roll/distributed/strategy/strategy.py": "bb5f52b961d5c5e9279c6e4b9654c6ea0ead17e7734048320c4959b173e2bc28",
            "roll/pipeline/rlvr/actor_worker.py": "5de989f2ec3d6882303839d9fc33c28f907d4a4156aa55ff750420998b98915f",
            "roll/utils/functionals.py": "fcd4d3e5ea391c4411f7b488cccb6943747d3dfb627dc3f70b92ff9f53925063",
        },
    },
    "verl": {
        "commit": "fd999d4aafc296496da94e455056410764669607",
        "files": {
            "verl/protocol.py": "281201baa3e7f9e6fdf5a95d04e589b8f8a06dc56f8a0b3d5ee722934ab7a94b",
            "verl/trainer/ppo/core_algos.py": "32b9715a7b5f1c467b9bb1fcbc6fe7ad9054a0b6b074ed9eaf5094a9ba8afe28",
            "verl/workers/rollout/router.py": "e6caf097cb6d2efdb88d1d55c773446cb0c00ac7d39dee26a81657258feb3261",
        },
    },
}


def check(value, what):
    if not value:
        raise ValueError(what)


def sha(data):
    return sha256(data).hexdigest()


def digest(x):
    return sha(
        json.dumps(x, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()
    )


def read(kind, root, rel):
    path = Path(root).resolve(strict=True) / rel
    check(path.resolve(strict=True) == path and path.is_file(), "ordinary source file")
    data = path.read_bytes()
    check(sha(data) == PINS[kind]["files"][rel], "upstream mismatch " + rel)
    return data.decode()


def verify(kind, root):
    for rel in PINS[kind]["files"]:
        read(kind, root, rel)
    return PINS[kind]["commit"]
