"""Pre-solve amount transfer on frozen role and correspondence decisions."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from check_planned_controls import hits
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_boundary_bundles import STRATA
from pin_bundle_amounts import MODES
from predict_stitch_program import digest, record_json
from score_coupled_images import cohort
from score_joint_runs import effect
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from summarize_visual_mates import interval

from sewable.gen.stitch_program import expand

POLICIES = ("predicted", "anonymous", "bundle", *MODES)
FLAGS = (
    "pass_all",
    "only_ease",
    "only_modal",
    "only_other",
    "ease_modal",
    "ease_other",
    "modal_other",
    "all_types",
)
FEATURES = (
    "full_rule",
    "all_three",
    "ease_three",
    "gather_three",
    "other_gather_three",
)


def summarize(a):
    def miss(kind):
        return a[kind + "_target"] - a[kind + "_three"]

    flag = 0
    if a["full_side"]:
        errors = [
            miss("ease"),
            miss("gather") - miss("other_gather"),
            miss("other_gather"),
        ]
        if sum(errors) != miss("all") or min(errors) < 0:
            raise ValueError("Broken partition")
        key = tuple(i for i, v in enumerate(errors) if v)
        flag = ((), (0,), (1,), (2,), (0, 1), (0, 2), (1, 2), (0, 1, 2)).index(key)
        if int(flag == 0) != a["full_rule"]:
            raise ValueError("Wrong success")
    z = {
        k: a[k]
        for k in (
            *FEATURES,
            "full_side",
            "complete",
            "all_match",
            "all_target",
            "ease_target",
            "gather_target",
        )
    }
    z.update({k: int(a["full_side"] and flag == j) for j, k in enumerate(FLAGS)})
    return z


def tables(rows):
    scores = []
    pairs = []
    for tag in STRATA:
        g = [r["values"] for r in rows if tag in r["tags"]]
        if not g:
            continue
        for k in POLICIES:
            v = {f: sum(r[k][f] for r in g) for f in g[0][k]}
            scores.append(dict(support=tag, method=k, n=len(g), **v))
        for a, b in [(k, "predicted") for k in MODES] + [
            ("majority", "anonymous"),
            ("majority", "bundle"),
        ]:
            delta = np.array([[r[a][k] - r[b][k] for k in FEATURES] for r in g])
            for k, z, ci in zip(FEATURES, delta.T, interval(delta), strict=True):
                entry = effect(tag, a, b, k, z, ci)
                if k != "full_rule":
                    entry["p_ppm"] = ""
                pairs.append(entry)
    return {"scores.csv": scores, "pairs.csv": pairs}


def run(paired, refs, root, pinned, out, first):
    part = "first" if first else "all"
    pm, pf = inputs(pinned, part, "pin_bundle_amounts")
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
        raise ValueError("Different study")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "pin_bundle_amounts",
                    "score_rule_recovery",
                    "score_stitch_program",
                    "score_coupled_images",
                    "check_planned_controls",
                    "draw_port_stream",
                    "score_joint_runs",
                    "summarize_visual_mates",
                )
            ),
            "pinned": digest(pinned / "protocol.json"),
            "claims": digest(root / "claims/all/done.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "grade_pinned_amounts")[1]
    rows = []
    files = {}
    for i, ref in enumerate(cohort(paired, refs)[112 : 120 if first else 500], 113):
        k = f"case_{i:03d}.json"
        d = checked(root / "draw", df, i)
        v = checked(pinned, pf, i)
        r = checked(root / "roles", rf, i)
        c = checked(root / "claims", cf, i)
        if c["roles"] != rf[k] or v["draw"] != df[k] or r["draw"] != df[k]:
            raise ValueError("Wrong row")
        e = d["entries"][d["owners"]["joint"]]
        obj = e["drawing"]["geometry"]
        old = e["codes"]["predicted"]
        labels = expected(*reference(ref))
        results = {}
        for m in POLICIES:
            codes = (
                old
                if m == "predicted"
                else r["codes"][m]
                if m in r["codes"]
                else v["codes"][m]
            )
            a = hits(labels, obj, expand(obj, codes), c["trace"])
            if m in c["claims"] and a != c["claims"][m]:
                raise ValueError("Original scores changed")
            z = summarize(a)
            if m in MODES:
                if (
                    any(
                        (x and x[:2]) != (y and y[:2])
                        for x, y in zip(old, codes, strict=True)
                    )
                    or z["full_side"] != results["predicted"]["full_side"]
                ):
                    raise ValueError("Changed role")
                count = Counter(
                    source
                    for x, y, (source, _, _) in zip(
                        old, codes, v["evidence"], strict=True
                    )
                    if x != y
                )
                z.update(
                    changed=int(old != codes),
                    updates=sum(count.values()),
                    **{
                        "from_" + t: count[t]
                        for t in ("unanimous", "majority", "mixed", "sparse")
                    },
                )
            results[m] = z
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
        if i % 100 == 0:
            print(i, flush=True)
    # Public rows use a common schema for originals and substitutions.
    for row in rows:
        for v in row["values"].values():
            for f in (
                "changed",
                "updates",
                "from_unanimous",
                "from_majority",
                "from_mixed",
                "from_sparse",
            ):
                v.setdefault(f, 0)
    finish(out, part, files, tables(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "root", "pinned", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
