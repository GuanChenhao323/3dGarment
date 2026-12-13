"""Test an equality-only count policy on the very same solved drawings."""

import argparse
import json
from pathlib import Path

from audit_boundary_lengths import errors, failed
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import restore
from grade_seam_sampling import read_lengths
from predict_stitch_program import digest, record_json
from score_live_address import cohorts
from score_stitch_program import parse_output
from seam_fragments import signature

from sewable.gen.stitch_program import compact
from sewable.pipeline.mesh import check_mesh
from sewable.pipeline.seam_sampling import mesh_with_counts, plans


def compare(q, ops, truth, g):
    z = dict.fromkeys(
        (
            "valid",
            "verified",
            "same",
            "program_added",
            "program_plain",
            "program_gather",
            "saved_equal",
            "saved_ease",
            "saved_gather",
            "saved_by_gather",
            "program_lost",
            "program_new",
            "program_retained",
            "equal_added",
            "equal_new",
            "equal_retained",
            "equal_issues",
            "equal_bad",
            "equal_skinny",
            "equal_wins",
            "program_wins",
        ),
        0,
    )
    if q is None:
        return z, {}
    base = g["scores"]["standard"]
    scored = g["scores"]["program"]
    z.update(
        valid=1,
        verified=base["verified"],
        program_added=scored["added"],
        program_new=scored["new"],
        program_retained=scored["retained"],
    )
    tab = {pair(*o[1:3]): o[0] for o in ops}
    kinds = {tuple(k): o[0] for o in ops for k in o[1:3]}
    old = g["proof"]["program"]
    old = g["proof"][old.get("owner", "program")]
    chosen = {tuple(k): n for k, n in old["increases"]}
    for k, n in chosen.items():
        z["program_gather" if kinds[k] == "gather" else "program_plain"] += n
    previous = set(g["proof"]["standard"]["new"])
    saved = previous - set(old["new"])
    for j in saved:
        o = truth[j]
        z["saved_" + ("equal" if o[0] == "seam_equal" else o[0])] += 1
        z["saved_by_gather"] += int(tab[pair(*o[1:3])] == "gather")
    z["program_lost"] = len(set(old["new"]) - previous)
    rules = [["seam_equal", *key] for key in sorted(tab)]
    scheme = plans(q, rules)
    new = scheme["program"]
    changes = {
        k: v - scheme["standard"][k]
        for k, v in new.items()
        if v != scheme["standard"][k]
    }
    z["equal_added"] = sum(changes.values())
    z["same"] = int(chosen == changes)
    proof = {"different": int(changes != chosen)}
    if z["same"] or not changes:
        source = scored if z["same"] else base
        for k in ("new", "retained", "issues", "bad", "skinny"):
            z["equal_" + k] = source[k]
    else:
        mesh = mesh_with_counts(q, new, 25, True)
        issues = check_mesh(mesh, q)
        bad = failed(errors(read_lengths(mesh), truth))
        prev = failed(errors({k: q.edge(k).length() for k in new}, truth))
        z.update(
            equal_new=len(bad - prev),
            equal_bad=len(bad),
            equal_retained=int(base["verified"] and not bad and not issues),
            equal_issues=int(bool(issues)),
            equal_skinny=int(mesh.quality["min_angle_deg"] < 5),
        )
        proof.update(bad=sorted(bad), new=sorted(bad - prev), issues=issues)
    z["equal_wins"] = int(z["equal_new"] < scored["new"])
    z["program_wins"] = int(scored["new"] < z["equal_new"])
    return z, proof


def run(vec, base, common, sampling, out, first):
    roots = (vec, base, common, sampling)
    names = (
        "draw_panel_vectors",
        "grade_panel_vectors",
        "project_common_start",
        "grade_seam_sampling",
    )
    meta, locks = zip(
        *(inputs(p, "all", k) for p, k in zip(roots, names, strict=True)), strict=True
    )
    hashes = [digest(p / "all/done.json") for p in roots]
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or meta[-1]["inputs"][:3] != hashes[:3]
        or any(
            digest(Path("sewable") / (k + ".py")) != v
            for k, v in meta[-1]["modules"].items()
        )
    ):
        raise ValueError("Mixed sources")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {**meta[-1]["helpers"], **signature(names)},
            "modules": meta[-1]["modules"],
            "inputs": hashes,
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    rows = []
    for i in range(1, 9 if first else 501):
        f = f"case_{i:03d}.json"
        v, b, c, g = [checked(p, h, i) for p, h in zip(roots, locks, strict=True)]
        hh = [h[f] for h in locks]
        if g["input"][:3] != hh[:3]:
            raise ValueError("Different cases")
        d = v["drafts"]["free"]["drawing"]
        e = c["entries"][c["owners"]["separate"]]
        q = (
            restore(
                parse_output(compact(d["geometry"]), "geometry")[0],
                **e["solution"]["step"],
            )
            if d["status"] == "ok"
            else None
        )
        z, proof = compare(
            q, e["ops"], b["proof"]["free"]["initial"]["ops"] if q else [], g
        )
        row = {
            "rank": i,
            "input": hh,
            "source": stamp,
            "scores": z,
            **{k: g[k] for k in ("population", "unseen", "novel")},
        }
        record_json(out / f, json.loads(compact({**row, "proof": proof})))
        files[f] = digest(out / f)
        rows.append(row)
        if i % 100 == 0:
            print(i, flush=True)
    table = []
    for tag, group in [("pilot", rows)] if first else cohorts(rows):
        table.append(
            {
                "support": tag,
                "n": len(group),
                **{k: sum(r["scores"][k] for r in group) for k in group[0]["scores"]},
            }
        )
    finish(out, "first" if first else "all", files, {"roles.csv": table})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("vec", "base", "common", "sampling", "out"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
