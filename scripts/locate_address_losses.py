"""How many supplied designs can share a table while preserving existing successes?"""

import argparse
import json
from pathlib import Path

from bound_whole_instructions import conflicts, design, feasible, group
from certify_instruction_capacity import select, verify
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from seam_fragments import signature


def preserve(adj, passed):
    """Require each current success. Remove these vertices and their neighbors."""
    ids = set(range(len(adj)))
    protected = set(passed)
    excluded = {j for i in protected for j in adj[i]}
    if excluded & protected or not protected <= ids:
        raise ValueError("Incompatible claimed successes")
    remaining = sorted(ids - protected - excluded)
    pos = {v: i for i, v in enumerate(remaining)}
    smaller = [{pos[u] for u in adj[i] if u in pos} for i in remaining]
    extra, proof = select(smaller)
    verify(smaller, extra, proof)
    chosen = sorted(protected | {remaining[i] for i in extra})
    return chosen, {
        "protected": sorted(protected),
        "excluded": sorted(excluded),
        "remaining": remaining,
        "proof": proof,
    }


def run(data, refs, grades, capacity, out, first):
    part = "first" if first else "all"
    gm, gf = inputs(grades, part, "grade_stitch_addresses")
    cm, cf = inputs(capacity, part, "certify_instruction_capacity")
    name = "pilot.json" if first else "bounds.json"
    key = "first" if first else "all"
    if not (
        out.resolve().is_relative_to(Path.home().resolve())
        and gm["refs"] == cm["refs"] == digest(refs)
        and cf[name] == digest(capacity / name)
    ):
        raise ValueError("Stale comparison")
    cases = cohort(data, refs)[: 8 if first else 500]
    proof = read(capacity / name)
    if proof["designs"] != [r["design_id"] for r in cases]:
        raise ValueError("Cohort drift")
    groups = group([design(r) for r in cases], "address")
    n = len(cases)
    adj, _, _ = conflicts(groups, n)
    w = proof["witnesses"]["address"]
    verify(adj, w["selected"], w["proof"])
    if json.dumps(feasible(groups, w["selected"])) != json.dumps(w["assignment"]):
        raise ValueError("Wrong witness")
    maximum = len(w["selected"])
    results = []
    for i, ref in enumerate(cases, 1):
        r = checked(grades, gf, i)
        links = r["proof"]["program"]["initial"]
        triples = json.loads(ref["geometry_text"])["stitches"]
        if any(
            v["source"] != "gt_match"
            or v["stitch"] != j
            or pair(*v["gt"]) != pair(*s[:2])
            for j, (s, v) in enumerate(zip(triples, links, strict=True))
        ):
            raise ValueError("Address drift on supplied reference")
        if not r["results"]["program_emitted"]["full_rule"]:
            raise ValueError("Expected calibration")
        results.append(r["results"])
    table = []
    evidence = {}
    for method in ("program_equal", "program_length", "program_procedure"):
        current = [j for j, r in enumerate(results) if r[method]["full_rule"]]
        selected, details = preserve(adj, current)
        if len(selected) > maximum:
            raise ValueError("Impossible expansion")
        evidence[method] = dict(
            **details, selected=selected, assignment=feasible(groups, selected)
        )
        isolated = sum(not nbrs for nbrs in adj)
        isolated_hits = sum(not adj[i] for i in current)
        table.append(
            {
                "method": method,
                "n": n,
                "full": len(current),
                "isolated": isolated,
                "isolated_hits": isolated_hits,
                "blocked_by_hit": len(details["excluded"]),
                "remaining": len(details["remaining"]),
                "compatible": len(selected),
                "add": len(selected) - len(current),
                "ceiling": maximum,
                "tradeoff": maximum - len(selected),
            }
        )
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "bound_whole_instructions",
                    "certify_instruction_capacity",
                    "score_coupled_images",
                    "draw_port_stream",
                    "compare_visible_repairs",
                )
            ),
            "refs": digest(refs),
            "sources": [digest(x / "protocol.json") for x in (grades, capacity)],
        },
    )
    if not first:
        inputs(out, "first", "locate_address_losses")
    record_json(
        out / name,
        {
            "index_origin": 0,
            "evidence": evidence,
            "sources": [digest(x / key / "done.json") for x in (grades, capacity)],
        },
    )
    finish(out, part, {name: digest(out / name)}, {"scores.csv": table})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "refs", "grades", "capacity", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
