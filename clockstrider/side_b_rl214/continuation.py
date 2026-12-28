"""Continuity checks around the original migration callback.

The opt-in v1-suffix adapter is a compatibility diagnostic. A successful
round trip of token IDs alone cannot establish a no-replay measurement.
"""

from dataclasses import dataclass
from math import isfinite
from .pins import check, digest


@dataclass(frozen=True)
class Progress:
    request_id: str
    prompt: tuple
    emitted: tuple
    new_token_limit: int

    def validate(self):
        check(type(self.request_id) is str and self.request_id, "request")
        check(
            isinstance(self.prompt, tuple)
            and self.prompt
            and isinstance(self.emitted, tuple)
            and all(type(i) is int and i >= 0 for i in (*self.prompt, *self.emitted)),
            "visible tokens",
        )
        check(
            type(self.new_token_limit) is int
            and 0 <= len(self.emitted) < self.new_token_limit,
            "generation allowance",
        )

    @property
    def prefix(self):
        return self.prompt + self.emitted

    @property
    def remaining(self):
        return self.new_token_limit - len(self.emitted)

    def check_received(self, payload, remaining):
        self.validate()
        check(
            type(remaining) is int and remaining == self.remaining,
            "remaining generation budget",
        )
        check(
            isinstance(payload, (tuple, list))
            and all(type(v) is int for v in payload)
            and tuple(payload) == self.prefix,
            "lost, duplicated or reordered tokens",
        )


def normalize(records, expected, *, contract="original"):
    """No guessing from token values. Require independent on-worker progress."""
    check(contract in ("original", "v1-suffix"), "unsupported contract")
    check(
        len(records) == len(expected) > 0
        and set(expected) == {e["request_id"] for e in records},
        "missing or repeated transfer",
    )
    output = []
    for r in records:
        state = expected[r["request_id"]]
        state.validate()
        check(
            r["request_id"] == state.request_id
            and r["prompt_length"] == len(state.prompt)
            and tuple(r["prompt_token_ids"]) == state.prompt,
            "prompt identity",
        )
        raw = tuple(r["token_ids"])
        check(all(type(t) is int and t >= 0 for t in raw), "wire IDs")
        if contract == "original":
            check(raw == state.prefix, "upstream prefix contract failed")
            output.append(r)
        else:
            check(raw == state.emitted, "V1 output disagrees with emitted suffix")
            output.append({**r, "token_ids": list(state.prompt + raw)})
    return output


def certificate(
    state, *, engine, weights_digest, kv_digest, rng_digest, behavior_logp, kv_positions
):
    """Snapshot of a paused, single-sequence frontier. Completions are private."""
    state.validate()
    check(engine and isinstance(engine, str), "same engine")
    check(
        all(
            type(x) is str and len(x) == 64 and not set(x) - set("0123456789abcdef")
            for x in (weights_digest, kv_digest, rng_digest)
        ),
        "migration state digests",
    )
    check(
        len(behavior_logp) == len(state.emitted)
        and all(
            type(x) in (float, int) and isfinite(x) and x <= 0 for x in behavior_logp
        ),
        "behavior LP",
    )
    # Generation samples one pending token beyond the cached prefix. A
    # prefill-only migration may have any explicitly accounted prefix cut.
    check(
        type(kv_positions) is int
        and 0 <= kv_positions < len(state.prefix)
        and (not state.emitted or kv_positions == len(state.prefix) - 1),
        "KV frontier",
    )
    return digest(
        [
            state.request_id,
            state.prompt,
            state.emitted,
            state.remaining,
            engine,
            weights_digest,
            kv_digest,
            rng_digest,
            behavior_logp,
            kv_positions,
        ]
    )


def verify_transfer(
    *,
    source_digest,
    destination_digest,
    seen_queries,
    final_prefix,
    final_emitted,
    pre_index,
    kv_positions,
):
    """Check actual causal query intervals. Each tuple includes its pair count."""
    check(
        type(source_digest) is str
        and len(source_digest) == 64
        and not set(source_digest) - set("0123456789abcdef")
        and source_digest == destination_digest,
        "KV/RNG/LP continuity",
    )
    check(
        all(type(x) is int and x > 0 for x in (final_prefix, final_emitted)),
        "final length",
    )
    check(
        type(pre_index) is int
        and 0 <= pre_index < len(seen_queries)
        and type(kv_positions) is int
        and kv_positions == seen_queries[pre_index][0],
        "transfer boundary",
    )
    cursor = pairs = 0
    for a, b, n in seen_queries:
        check(
            all(type(v) is int for v in (a, b, n)) and a == cursor and b > a,
            "repeated, missing or out-of-order query",
        )
        check(2 * n == (a + b + 1) * (b - a), "causal coordinates")
        cursor = b
        pairs += n
    check(
        cursor == final_prefix + final_emitted - 1
        and 2 * pairs == cursor * (cursor + 1),
        "extra forward or truncated work",
    )
    return dict(
        queries=cursor,
        causal_pairs=pairs,
        first_resumed_position=seen_queries[pre_index][0],
    )


def terminal(tokens, logp, limit):
    """At a verified token cap, complete locally. Reject any overrun."""
    check(
        type(limit) is int and 0 < limit and len(tokens) == len(logp) <= limit,
        "token cap",
    )
    check(all(type(x) is int and x >= 0 for x in tokens), "token identity")
    check(
        all(type(x) in (int, float) and isfinite(x) and x <= 0 for x in logp),
        "token LP",
    )
    return len(tokens) == limit


def merge_segments(segments, expected, limit, *, contract="original"):
    """Strict original result or an explicitly labelled SGLang suffix diagnostic."""
    check(contract in ("original", "sglang-suffix") and segments, "LP contract")
    check(contract != "original" or len(segments) == 1, "unmodified output required")
    values = []
    behavior = []
    for i, r in enumerate(segments):
        m = r["meta_info"]
        ids = r["output_ids"]
        lp = m["output_token_logprobs"]
        check(len(ids) == len(lp), "partial log probabilities")
        if i + 1 < len(segments):
            check(m["finish_reason"]["type"] == "abort", "non-causal concatenation")
        else:
            check(
                m["finish_reason"]["type"] in ("length", "stop"),
                "incomplete generation",
            )
        for token, entry in zip(ids, lp, strict=True):
            check(
                isinstance(entry, (list, tuple))
                and len(entry) >= 2
                and type(entry[1]) is int
                and entry[1] == token,
                "LP alignment",
            )
            values.append(token)
            behavior.append(entry[0])
        if terminal(values, behavior, limit):
            check(i + 1 == len(segments), "resumed after cap")
    check(tuple(values) == tuple(expected), "wrong completion")
    return tuple(behavior)
