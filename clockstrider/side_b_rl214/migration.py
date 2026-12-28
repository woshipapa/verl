"""Observation gate for strategy transitions. No routing or GPU calls.

Operate only on private, completed visits. The input represents independent
scheduler intents, callback records, source and receiver snapshots, and query
traces. Return counts and digests only. Evidence of continuity on a transfer
cannot establish full experimental eligibility.
"""

from dataclasses import asdict, dataclass
from .continuation import Progress, certificate, terminal, verify_transfer
from .pins import check, digest


@dataclass(frozen=True)
class Move:
    request_id: str
    ordinal: int
    source: tuple
    dest: tuple

    def validate(self):
        check(
            type(self.request_id) is str
            and self.request_id
            and type(self.ordinal) is int
            and self.ordinal >= 0,
            "movement key",
        )
        for ids in (self.source, self.dest):
            check(
                isinstance(ids, tuple)
                and ids
                and all(type(j) is int and 0 <= j < 8 for j in ids)
                and tuple(sorted(set(ids))) == ids,
                "TP group",
            )
        check(
            not set(self.source).intersection(self.dest)
            and len(self.source) == len(self.dest),
            "ownership",
        )
        return self.request_id, self.ordinal


def callbacks(sources, expected, acks, stop_ns, resume_ns):
    """Check evidence from a real stop and resume, including empty sources."""
    check(
        type(stop_ns) is int
        and stop_ns > 0
        and type(resume_ns) is int
        and resume_ns >= stop_ns,
        "stop order",
    )
    check(
        sources
        and len(set(sources)) == len(sources)
        and all(type(i) is int and 0 <= i < 8 for i in sources),
        "sources",
    )
    check(
        set(expected) == set(sources) and len(acks) == len(sources),
        "missing source callback",
    )
    seen = set()
    ids = set()
    for src, at, received in acks:
        check(
            type(src) is int
            and src in sources
            and src not in seen
            and type(at) is int
            and 0 < at <= stop_ns,
            "late or duplicate source",
        )
        seen.add(src)
        check(
            all(isinstance(x, str) and x for x in received)
            and sorted(received) == sorted(expected[src])
            and len(received) == len(set(received))
            and not ids.intersection(received),
            "callback conservation",
        )
        ids.update(received)
    return len(ids)


def verify_moves(
    planned, actual, snapshots, outcomes, *, protocol, registered, layers=36
):
    """No implicit repair. Require exact protocol, final LP and all layer traces."""
    check(
        protocol == registered
        and protocol in ("original", "v1-suffix", "sglang-suffix", "cap-aware"),
        "unregistered adapter",
    )
    check(layers == 36 and type(layers) is int, "decoder coverage")
    check(planned and len(planned) == len(actual) == len(snapshots), "missing moves")
    wanted = {m.validate(): m for m in planned}
    observed = {m.validate(): m for m in actual}
    check(
        wanted == observed
        and len(wanted) == len(planned)
        and set(observed) == set(snapshots),
        "movement identities",
    )
    check({k[0] for k in wanted} == set(outcomes), "missing outcome")
    by_id = {}
    for key, m in sorted(observed.items()):
        by_id.setdefault(m.request_id, []).append((m, snapshots[key]))
    total_pairs = 0
    total_queries = 0
    for req, chain in by_id.items():
        obj = outcomes[req]
        result = tuple(obj["tokens"])
        behavior = tuple(obj["behavior_logp"])
        prompt = tuple(obj["prompt"])
        limit = obj["limit"]
        at_cap = terminal(result, behavior, limit)
        check(
            result
            and obj["reason"] in ("stop", "length")
            and (obj["reason"] != "length" or at_cap),
            "terminal state",
        )
        traces = obj["queries"]
        check(
            set(traces) == set(range(layers)) and all(type(k) is int for k in traces),
            "query layers",
        )
        # End-to-end query ownership from the engine instrument on each
        # layer. The query partition at each cut must change exactly once.
        last_pos = -1
        previous = None
        boundaries = []
        for nth, (m, s) in enumerate(chain):
            check(
                m.ordinal == nth and (not nth or previous == m.source),
                "migration chain",
            )
            previous = m.dest
            src = s["source"]
            dst = s["destination"]
            check(
                tuple(src["owners"]) == m.source and tuple(dst["owners"]) == m.dest,
                "endpoint owners",
            )
            check(
                s["contract"] == protocol
                and src["request_id"] == dst["request_id"] == req,
                "endpoint identity",
            )
            visible = Progress(
                req, tuple(src["prompt"]), tuple(src["emitted"]), src["limit"]
            )
            visible.check_received(dst["prefix"], dst["remaining"])
            check(
                prompt == visible.prompt
                and limit == visible.new_token_limit
                and result[: len(visible.emitted)] == visible.emitted,
                "visible prefix",
            )
            z = src["state"]
            check(
                tuple(z["behavior_logp"]) == behavior[: len(visible.emitted)],
                "changed prior LP",
            )
            h = certificate(visible, **z)
            k = certificate(visible, **dst["state"])
            check(
                h == k and z["weights_digest"] == obj["weights_digest"],
                "cross-engine state",
            )
            pos = z["kv_positions"]
            check(pos > last_pos, "nonprogressing continuation")
            last_pos = pos
            boundaries.append((pos, m.dest, h, k))
        for layer in range(layers):
            pieces = traces[layer]
            check(pieces and all(len(r) == 4 for r in pieces), "query segment")
            seen = [(a, b, n) for a, b, n, ranks in pieces]
            group = chain[0][0].source
            idx = 0
            for j, (start, end, pairs, ranks) in enumerate(pieces):
                if idx < len(boundaries) and start == boundaries[idx][0]:
                    pos, group, h, k = boundaries[idx]
                    proof = verify_transfer(
                        source_digest=h,
                        destination_digest=k,
                        seen_queries=seen,
                        final_prefix=len(prompt),
                        final_emitted=len(result),
                        pre_index=j,
                        kv_positions=pos,
                    )
                    idx += 1
                check(tuple(ranks) == group, "query ownership")
            check(idx == len(boundaries), "query cut missing")
            total_queries += proof["queries"]
            total_pairs += proof["causal_pairs"]
    return dict(
        transfers=len(wanted),
        requests=len(by_id),
        layers=layers,
        layer_queries=total_queries,
        layer_pairs=total_pairs,
        protocol=protocol,
        summary_sha256=digest(
            [
                protocol,
                [[asdict(wanted[k]), snapshots[k]] for k in sorted(wanted)],
                outcomes,
            ]
        ),
        eligible=False,
    )
