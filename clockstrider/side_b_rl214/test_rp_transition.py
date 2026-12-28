"""CPU fixture for the original RollPacker scheduler, stopping before the next prompt.

Only the incoming service replies and Ray transport boundary are fixtures.
The scheduler's count gate, migration commands, destination choices, callback
payloads, stop barrier and prefetch decisions run in the pinned source.
"""

import threading
from types import SimpleNamespace as NS
from unittest.mock import patch
import torch
from .pins import check
from .upstream import dynamic


class NextPrompt(Exception):
    pass


def run(root, finished, ratio):
    import ray

    api, proof = dynamic("rp", str(root))
    s = object.__new__(api.multi)
    s.dataset_epoch = 0
    s.domain2dataset = {"x": None}
    s.domains = ("x",)
    s.mp_rank_zero = s.dp_rank_to_global_ranks = dict(enumerate(range(8)))
    s.pipeline_config = NS(
        actor_train=NS(world_size=4),
        first_half_ranks=list(range(4)),
        second_half_ranks=list(range(4, 8)),
        autoscaling=True,
        scaling_down_train_batch_size=2,
        max_num_return_sequences=2,
        max_prompts_ratio=1,
    )
    for k in (
        "request_id_2_prompt_id",
        "prompt_id_2_request_ids",
        "prompt_id_2_domain",
        "prompt_id_2_hash_str",
        "abort_request_ids",
        "request_id_2_dp_rank",
        "requests_buffers",
        "pre_pass_query_prompts",
        "promp_hash_to_request_data",
        "reward_clusters",
    ):
        setattr(s, k, {})
    s.max_running_requests = 16
    s.infer_scaling_down_progress_ratio = ratio
    s.scaling_down_train_batch_size = 2
    s.progress_profile = False
    s.lock = threading.RLock()
    s.migrate_lock = threading.RLock()
    s.post_process_lock = threading.RLock()
    s.migrate_callback_fn = s.response_callback_fn = None
    s.migrate_waiting_reqs = []
    data = api.proto(
        meta_info={
            "domain2batchsize": {"x": 8},
            "generation_config": {"num_return_sequences": 2, "max_new_tokens": 20},
        }
    )
    phases = []
    logs = []

    def live(cluster, first_half):
        phases.append(first_half)
        if len(phases) == 1:
            s.num_finished_prompts = finished
            for i in range(finished):
                s.completed_buffers[i] = [
                    api.proto.from_single_dict(
                        {"input_ids": torch.tensor([[2 * i + j]])}
                    )
                    for j in (0, 1)
                ]
            for i in range(4, 8):
                s.request_id_2_dp_rank[str(i)] = i
                s.requests_buffers[str(i)] = api.proto.from_single_dict(
                    {
                        "input_ids": torch.tensor([[1, i]]),
                        "attention_mask": torch.ones(1, 2, dtype=torch.int64),
                        "position_ids": torch.tensor([[0, 1]]),
                    }
                )
                s.load_balance_coordinator[i] = 1
        check(len(phases) <= 3, "unbounded poll")

    def more():
        raise NextPrompt

    def stop(_ranks):
        check(
            set(s.migrate_completion_ranks) == set(_ranks), "stop before all migrations"
        )
        logs.append(["stop", _ranks])

    class Remote:
        def __init__(self, i):
            self.rank = i

        def remote(self, command, data):
            i = self.rank
            if command == api.command.MIGRATE_ALL:
                check(data.meta_info["dp_rank"] == i and i >= 4, "source identity")
                logs.append(["out", i])
                s.migrate_response(
                    [
                        dict(
                            request_id=str(i),
                            token_ids=[1, i, 9, 7],
                            prompt_token_ids=[1, i],
                            prompt_length=2,
                        )
                    ],
                    i,
                    None,
                )
                return ("ack", i)
            check(
                command == api.command.RESUME and i < 4 and s.stop_second_half_servers,
                "premature resume",
            )
            req = data.meta_info["request_id"]
            check(
                data.meta_info["max_new_tokens"] == 18
                and data.meta_info["generation_config"]["num_return_sequences"] == 1,
                "resumption length",
            )
            check(
                data.batch["input_ids"].tolist() == [[1, int(req), 9, 7]],
                "resume prefix",
            )
            logs.append(["in", i, int(req)])

    s.check_worker_alive = live
    s.get_next_dataset_item = more
    s.actor_cluster = NS(
        workers=[NS(add_request=Remote(i)) for i in range(8)],
        stop_server_second_half=stop,
    )

    def response(ack):
        check(
            ack[0] == "ack" and ack[1] in s.migrate_completion_ranks,
            "unexpected transport reply",
        )

    with patch.object(ray, "get", side_effect=response):
        try:
            s.get_batch(data, 8)
        except NextPrompt:
            pass
        else:
            raise AssertionError("fixture escaped observation boundary")
    s.progress_bar.close()
    if ratio > 0 and finished >= int(8 * ratio):
        expected = (
            [["out", i] for i in range(4, 8)]
            + [["stop", [4, 5, 6, 7]]]
            + [["in", i, 7 - i] for i in range(4)]
        )
        check(
            phases == [False, True, True]
            and logs == expected
            and not s.migrate_waiting_reqs,
            "unexpected migration",
        )
        early = s.prefetch_completed_requests(None, None)
        check(early.meta_info["indices"] == [0, 1, 2, 3], "early training batch")
        check(
            early.batch["input_ids"].flatten().tolist() == list(range(2 * finished)),
            "full buffer plus indices",
        )
    else:
        check(
            not logs and phases == [False] and not s.has_scaled_down,
            "spurious migration",
        )
    return dict(
        finished=finished, ratio=ratio, methods=len(proof["entries"]), events=logs
    )


if __name__ == "__main__":
    import sys
    import json

    for count, rho in ((3, 0.5), (4, 0.5), (5, 0.75), (6, 0.75), (6, 0.0)):
        print(json.dumps(run(sys.argv[1], count, rho)))
