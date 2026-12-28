"""Narrow RollPacker binding. The host provides the actor execution environment.

Keep original method bodies and line numbers. Avoid the FSDP1-only executor
and unused TRL value-head imports on the unified FSDP2 actor path.
"""

from __future__ import annotations
import ast
import os
import copy
from pathlib import Path
from collections import defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Dict, List, Optional, Union
from types import SimpleNamespace
import torch
import ray
import numpy as np
from torch.nn import functional as F
import tensordict
from tensordict import TensorDict
from torch.utils.data import DataLoader
from .pins import check, read, PINS


@lru_cache(maxsize=1)
def native(root: Path):
    scope = dict(globals())
    # These globals are also referenced within the upstream bodies bound below.
    required = (
        copy,
        defaultdict,
        dataclass,
        field,
        Any,
        Dict,
        List,
        Optional,
        Union,
        torch,
        ray,
        np,
        F,
        tensordict,
        TensorDict,
        DataLoader,
    )
    check(all(symbol is not None for symbol in required), "RollPacker method globals")
    check(
        os.environ.get("SKIP_OLD_LOG_PROBS", "False") in ("0", "False"),
        "behavior policy is measured",
    )
    seen = {}

    def run(rel, names=None):
        path = "roll/" + rel + ".py"
        text = read("rp", root, path)
        tree = ast.parse(text)
        nodes = []
        if names is None:
            nodes = [
                o for o in tree.body if isinstance(o, (ast.ClassDef, ast.FunctionDef))
            ]
        else:
            for obj in ast.walk(tree):
                if isinstance(obj, ast.FunctionDef) and obj.name in names:
                    check(
                        all(
                            ast.unparse(d) == "torch.no_grad()"
                            for d in obj.decorator_list
                        ),
                        "keep function body intact",
                    )
                    nodes.append(obj)
            check(
                len(nodes) == len(names) and set(n.name for n in nodes) == set(names),
                "pinned entry points",
            )
        # No function body or package file is patched. The module imports
        # are replaced by the explicit, local globals above.
        exec(compile(ast.Module(nodes, []), str(root / path), "exec"), scope)
        seen[path] = PINS["rp"]["files"][path]

    run(
        "utils/functionals",
        (
            "union_two_dict",
            "divide_by_chunk_size",
            "group_reward_norm",
            "compute_advantage",
            "compute_reinforce_return",
            "agg_loss",
            "masked_mean",
            "masked_sum",
            "log_probs_from_logits",
            "entropy_from_logits",
            "compute_approx_kl",
        ),
    )
    run("distributed/scheduler/protocol")
    run(
        "distributed/scheduler/multi_async_generate_scheduler",
        ("get_available_dp_rank", "reset_autoscaling_scaling_down_progress_ratio"),
    )
    run("distributed/strategy/strategy", ("op_compute_log_probs", "op_compute_entropy"))
    run("pipeline/rlvr/actor_worker", ("loss_func", "compute_sample_weights"))
    return SimpleNamespace(
        sources=seen,
        **{
            k: v
            for k, v in scope.items()
            if k not in globals() and not k.startswith("_")
        },
    )
