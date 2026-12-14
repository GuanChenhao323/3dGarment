"""Exact finite-sample capacity with independently checked branching proofs."""

import argparse
from functools import lru_cache
from pathlib import Path

from bound_whole_instructions import LEVELS, conflicts, design, feasible, group
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from seam_fragments import signature


def bits(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


def select(adj):
    """Return one maximum independent set and a replayable proof of the upper bound."""
    edges = [sum(1 << i for i in g) for g in adj]
    steps = {}

    @lru_cache(None)
    def solve(universe):
        if not universe:
            return 0
        if len(steps) > 100000:
            raise RuntimeError("Unexpected proof size")
        active = universe
        chosen = 0
        order = []
        while active:
            for v in sorted(
                bits(active), key=lambda i: (edges[i] & active).bit_count()
            ):
                neighbors = edges[v] & active
                if all(not neighbors & ~(edges[x] | (1 << x)) for x in bits(neighbors)):
                    break
            else:
                break
            chosen |= 1 << v
            order.append(v)
            active ^= neighbors | (1 << v)
        if chosen:
            steps[str(universe)] = ["take", order]
            return chosen | solve(active)
        reached = active & -active
        prev = 0
        while prev != reached:
            unseen = reached ^ prev
            prev = reached
            for i in bits(unseen):
                reached |= active & edges[i]
        if reached != active:
            steps[str(universe)] = ["split", list(bits(reached))]
            return solve(reached) | solve(active ^ reached)
        v = max(bits(active), key=lambda i: (edges[i] & active).bit_count())
        steps[str(universe)] = ["branch", v]
        rest = active ^ (1 << v)
        yes = (1 << v) | solve(rest & ~edges[v])
        no = solve(rest)
        return max((yes, no), key=int.bit_count)

    chosen = list(bits(solve((1 << len(adj)) - 1)))
    return chosen, steps


def verify(adj, chosen, proof):
    """Check each claim with sets instead of trusting the bit-mask search."""
    vertices = frozenset(range(len(adj)))
    if not (
        len(set(chosen)) == len(chosen)
        and set(chosen) <= vertices
        and not any(adj[i].intersection(chosen) for i in chosen)
    ):
        raise ValueError("Bad witness")
    visited = set()

    @lru_cache(None)
    def upper(active):
        if not active:
            return 0
        key = str(sum(1 << v for v in active))
        visited.add(key)
        rule, arg = proof[key]
        if rule == "take" and arg:
            rest = set(active)
            for v in arg:
                if v not in rest:
                    raise ValueError("Missing vertex")
                clique = adj[v] & rest
                if any((clique - {i}) - adj[i] for i in clique):
                    raise ValueError("Not a clique")
                rest.difference_update(clique)
                rest.remove(v)
            return len(arg) + upper(frozenset(rest))
        if rule == "split":
            part = frozenset(arg)
            if (
                not part
                or not part < active
                or any(adj[i] & (active - part) for i in part)
            ):
                raise ValueError("Not separate")
            return upper(part) + upper(active - part)
        if rule == "branch" and arg in active:
            rest = active - {arg}
            return max(1 + upper(rest - adj[arg]), upper(rest))
        raise ValueError("Unknown step")

    if upper(vertices) != len(chosen) or visited != set(proof):
        raise ValueError("Proof mismatch")


def check(designs, prior):
    results = []
    witnesses = {}
    n = len(designs)
    for level in (*LEVELS, "give_ease", "give_gather"):
        subset = level.startswith("give_")
        groups = group(designs, "roles" if subset else level)
        if subset:
            kind = level.removeprefix("give_")
            # Types and directions are supplied. Remove tests for the supplied
            # amounts without exposing those values as inputs for other keys.
            groups = [g for g in groups if next(iter(g.values()))[0][0] != kind]
        adj, f, _ = conflicts(groups, n)
        selected, proof = select(adj)
        verify(adj, selected, proof)
        labels = feasible(groups, selected)
        if not subset:
            r = prior[level]
            if not (
                r["n"] == n
                and r["conflicts"] == len(f)
                and r["compatible"] <= len(selected) <= r["upper"]
            ):
                raise ValueError("Earlier certificate violated")
        results.append(
            {
                "method": level,
                "n": n,
                "conflicts": len(f),
                "exposed": sum(bool(z) for z in adj),
                "maximum": len(selected),
                "unavoidable": n - len(selected),
                "steps": len(proof),
            }
        )
        witnesses[level] = {"selected": selected, "assignment": labels, "proof": proof}
    return results, witnesses


def run(data, refs, prior, out, first):
    part = "first" if first else "all"
    meta, files = inputs(prior, part, "bound_whole_instructions")
    name = "pilot.json" if first else "bounds.json"
    if not (
        out.resolve().is_relative_to(Path.home().resolve())
        and meta["paired"] == digest(data / "paired.json")
        and meta["refs"] == digest(refs)
        and files[name] == digest(prior / name)
    ):
        raise ValueError("Different earlier bound")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(("bound_whole_instructions", "score_coupled_images")),
            "prior": digest(prior / "protocol.json"),
            "refs": meta["refs"],
        },
    )
    cases = cohort(data, refs)[: 8 if first else 500]
    old = read(prior / name)
    ids = [r["design_id"] for r in cases]
    if old["designs"] != ids:
        raise ValueError("Different rank order")
    values, proof = check(
        [design(r) for r in cases], {r["method"]: r for r in old["metrics"]}
    )
    if not first:
        _, pilot = inputs(out, "first", "certify_instruction_capacity")
        if (
            pilot["pilot.json"] != digest(out / "pilot.json")
            or read(out / "pilot.json")["designs"] != ids[:8]
        ):
            raise ValueError("Pilot mismatch")
    record_json(
        out / name,
        {"designs": ids, "index_origin": 0, "witnesses": proof, "prior": files[name]},
    )
    finish(out, part, {name: digest(out / name)}, {"scores.csv": values})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "refs", "prior", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
