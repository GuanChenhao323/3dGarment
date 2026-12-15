"""Measure image-ranked numeric decisions on the frozen generated stitch correspondence."""

import argparse
from pathlib import Path

import numpy as np
from check_planned_controls import hits
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_boundary_bundles import STRATA
from grade_pinned_amounts import FEATURES, summarize
from predict_stitch_program import digest, record_json
from retrieve_bundle_amounts import MODES
from score_coupled_images import cohort
from score_joint_runs import effect
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from summarize_visual_mates import interval

from sewable.gen.stitch_program import expand


def tables(rows):
    scores = []
    pairs = []
    for tag in STRATA:
        g = [r["values"] for r in rows if tag in r["tags"]]
        if not g:
            continue
        for k in MODES:
            v = {f: sum(r[k][f] for r in g) for f in g[0][k]}
            scores.append(dict(support=tag, method=k, n=len(g), **v))
        for a, b in [(k, "predicted") for k in MODES] + [
            ("ranked", k) for k in ("shifted", "uniform", "anonymous")
        ]:
            delta = np.array([[r[a][k] - r[b][k] for k in FEATURES] for r in g])
            for k, z, ci in zip(FEATURES, delta.T, interval(delta), strict=True):
                entry = effect(tag, a, b, k, z, ci)
                if k != "full_rule":
                    entry["p_ppm"] = ""
                pairs.append(entry)
    return {"scores.csv": scores, "pairs.csv": pairs}


def run(paired, refs, root, out, first):
    part = "first" if first else "all"
    pm, pf = inputs(root / "ranked", part, "retrieve_bundle_amounts")
    cm, cf = inputs(root / "claims", "all", "score_bundle_claims")
    rm, rf = inputs(root / "roles", "all", "read_bundle_roles")
    dm, df = inputs(root / "draw", "all", "draw_boundary_bundles")
    if not (
        out.resolve().is_relative_to(Path.home().resolve())
        and cm["refs"] == digest(refs)
        and cm["roles"] == digest(root / "roles/all/done.json")
        and pm["paired"] == dm["paired"] == digest(paired / "paired.json")
        and rm["draw"] == pm["draw"] == digest(root / "draw/all/done.json")
    ):
        raise ValueError("Study mismatch")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "grade_pinned_amounts",
                    "retrieve_bundle_amounts",
                    "score_rule_recovery",
                    "score_stitch_program",
                    "score_coupled_images",
                    "check_planned_controls",
                    "draw_port_stream",
                    "score_joint_runs",
                    "summarize_visual_mates",
                )
            ),
            "ranked": digest(root / "ranked/protocol.json"),
            "claims": digest(root / "claims/all/done.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "grade_retrieved_amounts")[1]
    rows = []
    files = {}
    for i, ref in enumerate(cohort(paired, refs)[112 : 120 if first else 500], 113):
        k = f"case_{i:03d}.json"
        d = checked(root / "draw", df, i)
        v = checked(root / "ranked", pf, i)
        r = checked(root / "roles", rf, i)
        c = checked(root / "claims", cf, i)
        if c["roles"] != rf[k] or v["draw"] != df[k] or r["draw"] != df[k]:
            raise ValueError("Mixed rows")
        e = d["entries"][d["owners"]["joint"]]
        obj = e["drawing"]["geometry"]
        old = e["codes"]["predicted"]
        labels = expected(*reference(ref))
        results = {"anonymous": summarize(c["claims"]["anonymous"])}
        for m in ("predicted", *MODES):
            codes = old if m == "predicted" else v["codes"][m]
            a = hits(labels, obj, expand(obj, codes), c["trace"])
            orig = c["claims"]["predicted"]
            if m == "predicted" and a != orig:
                raise ValueError("Reference drift")
            if a["full_side"] != orig["full_side"] or a["all_side"] != orig["all_side"]:
                raise ValueError("Wrong roles")
            z = summarize(a)
            updates = 0
            for x, y, n in zip(old, codes, v["support"], strict=True):
                if (x and x[:2]) != (y and y[:2]) or (not n and x != y):
                    raise ValueError("Bad replacement")
                if x != y:
                    if (
                        m == "ease_only"
                        and x[0] != "ease"
                        or m == "gather_only"
                        and x[0] != "gather"
                    ):
                        raise ValueError("Role displacement")
                    updates += 1
            z.update(changed=int(bool(updates)), updates=updates)
            results[m] = z
        for f in ("all_three", "updates"):
            if (
                results["ranked"][f] + results["predicted"][f]
                != results["ease_only"][f] + results["gather_only"][f]
            ):
                raise ValueError("Unpaired amounts")
        row = {
            "rank": i,
            "source": stamp,
            "input": pf[k],
            "base": cf[k],
            "tags": c["tags"],
            "values": results,
        }
        if pilot and i <= 120 and checked(out, pilot, i) != row:
            raise ValueError("Pilot drift")
        record_json(out / k, row)
        files[k] = digest(out / k)
        rows.append(row)
    finish(out, part, files, tables(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "root", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
