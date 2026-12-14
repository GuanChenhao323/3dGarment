"""How often does a saved image beam even contain the required panel capacity?"""

import argparse
import json
from pathlib import Path

from audit_edge_capacity import shortage
from check_drawn_requests import compatible, topology
from compare_vertex_transfer import inputs
from contact_guided_search import pick
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_stitch_program import digest, record_json
from score_anonymous_beam import shape
from score_contact_counts import joined, sources
from seam_fragments import signature
from stitch_topology import structure

FIELDS = ("panels", "slots", "degrees", "graph", "panel_count", "sizes")


def probe(sizes, links, target):
    need, stitches = target
    gt = topology(stitches)
    degrees = sorted(dict(gt.degree).values())
    absent, splits = shortage(sizes.values(), degrees)
    p = topology(links)
    result = {
        "panels": int(not absent),
        "slots": int(not absent and not splits),
        "degrees": int(sorted(dict(p.degree).values()) == degrees),
        "graph": int(compatible(p, gt)),
        "panel_count": int(len(sizes) == len(need)),
        "sizes": int(sorted(sizes.values()) == sorted(need.values())),
    }
    if (
        not result["graph"] <= result["degrees"] <= result["slots"] <= result["panels"]
        or result["sizes"] > result["slots"]
    ):
        raise ValueError("Broken capacity order")
    return result


def measure(d, g, p, ref, previous, c):
    target = structure(json.loads(ref["geometry_text"]))
    beams = {"original": d["beam"], "guided": p["beam"], **p["controls"]}
    prior = c["arms"]["learned"]["counts"]
    if prior["valid"] != int(bool(d["beam"])):
        raise ValueError("Generation failure outside beam")
    records = {}
    for m, b in beams.items():
        idx = d["pick"] if m == "original" else pick(b)
        rows = [probe(*shape(x["actions"]), target) for x in b]
        selected = rows[idx] if rows else dict.fromkeys(FIELDS, 0)
        best = {k: max((r[k] for r in rows), default=0) for k in FIELDS}
        if m == "original" and (
            selected["slots"] != prior["capacity"]
            or selected["panels"] != prior["valid"] - prior["insufficient_panels"]
        ):
            raise ValueError("Capacity drift")
        a = previous["metrics"][m]
        if a["graph"] != selected["graph"] or a["beam_graph"] != best["graph"]:
            raise ValueError("Beam drift")
        records[m] = dict(
            drawn=int(bool(rows)),
            **selected,
            **{"beam_" + k: v for k, v in best.items()},
        )
    for m, keys in (("union", ("original", "guided")), ("all_beams", tuple(beams))):
        records[m] = {k: max(records[x][k] for x in keys) for k in records["original"]}
    for r in records.values():
        for k in ("panels", "slots", "degrees", "graph"):
            r["new_" + k] = int(not records["original"][k] and r["beam_" + k])
            r["lost_" + k] = int(records["original"][k] and not r["beam_" + k])
        for cause, test in (
            ("empty", not prior["valid"]),
            ("short_panels", prior["insufficient_panels"]),
            ("short_edges", prior["insufficient_edges"]),
        ):
            r["rescue_" + cause] = int(test and r["beam_slots"])
    return records


def run(paired, refs, draw, grade, proposal, struct, domains, out, first):
    roots, files, hashes, cases = sources(paired, refs, draw, grade, proposal, out)
    sm, sf = inputs(struct, "all", "score_contact_counts")
    cm, cf = inputs(domains, "all", "audit_contour_domains")
    if (
        sm["sources"] != hashes
        or cm["large"]
        or cm["grade"] != digest(grade / "protocol.json")
    ):
        raise ValueError("Different studies")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "score_contact_counts",
                    "audit_edge_capacity",
                    "check_drawn_requests",
                    "score_anonymous_beam",
                    "stitch_topology",
                    "contact_guided_search",
                )
            ),
            "sources": hashes,
            "domains": digest(domains / "all/done.json"),
            "struct": digest(struct / "all/done.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "beam_contour_capacity")[1]
    rows = []
    output = {}
    for i in range(113, 121 if first else 501):
        name = f"case_{i:03d}.json"
        if pilot and i <= 120:
            r = checked(out, pilot, i)
        else:
            z = joined(i, roots, files, cases)
            c = checked(domains, cf, i)
            if c["input"] != files[1][name]:
                raise ValueError("Source drift")
            r = {
                "rank": i,
                "source": stamp,
                "support": c["support"],
                "results": measure(*z, checked(struct, sf, i), c),
            }
            record_json(out / name, r)
        rows.append(r)
        output[name] = digest(out / name)
    table = []
    for tag in ("all", "seen", "unseen"):
        group = [r["results"] for r in rows if tag in ("all", r["support"])]
        if not group:
            continue
        for method in group[0]:
            table.append(
                dict(
                    support=tag,
                    method=method,
                    n=len(group),
                    **{k: sum(r[method][k] for r in group) for k in group[0][method]},
                )
            )
    finish(out, "first" if first else "all", output, {"scores.csv": table})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "paired",
        "refs",
        "draw",
        "grade",
        "proposal",
        "struct",
        "domains",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
