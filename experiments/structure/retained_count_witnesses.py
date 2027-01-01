"""Reference diagnostic for simultaneous named count changes on a fixed roster."""

import argparse
import json
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
from predict_stitch_program import digest, read
from scipy.optimize import Bounds, LinearConstraint, milp
from seam_fragments import signature

from experiments.structure import grade_cover_count_marginals as grade
from experiments.structure.explain_forced_panel_groups import named

pred = grade.pred
store = pred.store
SPEC = Path("docs/retained-count-witnesses.md")
STUDY = "retained_count_witnesses"
DRAW = "bd7f0f7fb007512d9c33143d68148ef941feddca668b4b4454cac3e4b051d426"
GRADE = "52f3186c4a20b936593228c69e53e373ed3f5d91956a096a2b17e8a49050d6bd"


def solve(s, old, roster, shared, ref, force):
    active = set(roster)
    keep = np.zeros_like(s.ind, dtype=bool)
    cost = np.zeros(len(s.ind))
    for j, k in enumerate(s.keys):
        a, b = s.offsets[j : j + 2]
        if not set(k) <= active:
            keep[a] = True
        elif len(k) == 1:
            keep[a + 1 : b] = True
        elif old[k] == ref[k] or k in force:
            keep[a:b] = s.classes[a:b] == ref[k]
        else:
            keep[a:b] = True
            if set(k) <= shared:
                cost[a:b] = s.classes[a:b] != ref[k]
    if (
        not force <= set(s.keys)
        or not np.logical_or.reduceat(keep, s.offsets[:-1]).all()
    ):
        return "infeasible", None
    idx = np.flatnonzero(keep)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="Unrecognized options detected.*threads.*"
        )
        sol = milp(
            cost[idx],
            integrality=1,
            bounds=Bounds(0, 1),
            constraints=LinearConstraint(s.A[:, idx], s.lo, s.hi),
            options={"threads": 1, "node_limit": 2000, "mip_rel_gap": 0.0},
        )
    if sol.status == 1:
        return "limit", None
    if sol.status == 2:
        return "infeasible", None
    if not sol.success:
        raise ValueError("MILP failure")
    ids = idx[np.rint(sol.x).astype(bool)]
    if (
        not np.array_equal(s.groups[ids], np.arange(len(s.keys)))
        or abs(cost[ids].sum() - sol.fun) > 1e-6
    ):
        raise ValueError("Invalid solution")
    plan = s.unpack(ids, cost, cost)
    counts = Counter(
        {k: int(s.classes[i]) for k, i in zip(s.keys, ids, strict=True) if len(k) == 2}
    )
    if {
        k[0] for k, i in zip(s.keys, ids, strict=True) if len(k) == 1 and s.classes[i]
    } != active:
        raise ValueError("Changed roster")
    for k in set(old) | set(counts) | set(ref):
        if (old[k] == ref[k] or k in force) and counts[k] != ref[k]:
            raise ValueError("Broken lock")
    return "solved", plan["picks"]


def assess(s, lookup, row, ctrl, draw, truth):
    h = ctrl["plans"]["height"]
    old = named(h)
    panels, stitches = grade.base.old.structure(json.loads(truth["geometry_text"]))
    ref = Counter(tuple(sorted((a[0], b[0]))) for a, b, _ in stitches)
    active = set(h["slots"])
    shared = active & set(panels)
    wrong = {k for k in set(old) | set(ref) if set(k) <= shared and old[k] != ref[k]}
    supported = {k for k in wrong if (k, ref[k]) in lookup}
    local = set()
    stats = Counter()
    if not draw["rejected"]:
        p = draw["marginals"]
        for k in sorted(supported):
            j = lookup[k, ref[k]]
            h0 = lookup[k, old[k]]
            plus = p["local"][j] > p["local"][h0] + 1e-10
            if plus:
                local.add(k)
            possible = p["cover"][j] > 0
            stats["positive"] += int(possible)
            stats["local_positive"] += int(plus and possible)
            stats["reversed"] += int(plus and p["cover"][j] + 1e-10 < p["cover"][h0])
        prior = row["parts"]["cover"]["retained"]
        if len(wrong) != prior.get("old", 0) or len(local) != row["parts"]["local"][
            "retained"
        ].get("prefers_truth", 0):
            raise ValueError("Changed count errors")

    def fixed(picks):
        result = Counter(
            {k: len(s.vocab[j][picks[j]]) for j, k in enumerate(s.keys) if len(k) == 2}
        )
        return {k for k in wrong if result[k] == ref[k]}

    status, picks = (
        solve(s, old, active, shared, ref, set())
        if wrong
        else ("unchanged", h["picks"])
    )
    if status == "infeasible":
        raise ValueError("Lost feasible baseline")
    recovered = fixed(picks) if picks is not None else set()
    if not local:
        forced, other = "none", None
    elif local <= recovered:
        forced, other = "solved", picks
    else:
        forced, other = solve(s, old, active, shared, ref, local)
    if forced == "solved" and not local <= fixed(other):
        raise ValueError("Missing local recovery")
    return {
        **{k: row[k] for k in ("unseen", "novel", "missing")},
        "reject": int(bool(draw["rejected"])),
        "status": status,
        "picks": picks,
        "forced": forced,
        "second": other,
        "counts": {
            "errors": len(wrong),
            "cases": int(bool(wrong)),
            "supported": len(supported),
            "fixed": len(recovered),
            "all_fixed": int(bool(wrong) and wrong == recovered),
            "local": len(local),
            "local_cases": int(bool(local)),
            "joint_local": len(local) if forced == "solved" else 0,
            "joint_cases": int(forced == "solved"),
            "unresolved": int(status == "limit"),
            "forced_limit": int(forced == "limit"),
            **{k: stats[k] for k in ("positive", "local_positive", "reversed")},
        },
    }


def tables(rows):
    out = []
    for g, n in (("all", 500), ("unseen", 111), ("novel", 42), ("missing", 26)):
        sub = [r for r in rows if g == "all" or r[g]]
        if len(sub) != n:
            raise ValueError("Cohort")
        for k in ("all", "solved", "rejected"):
            z = [r for r in sub if k == "all" or r["reject"] == int(k == "rejected")]
            out.append(
                {
                    "group": g,
                    "prior": k,
                    "n": len(z),
                    **{m: sum(r["counts"][m] for r in z) for m in rows[0]["counts"]},
                }
            )
    return {"retained_count_witnesses.csv": out}


def run(root, paired, refs, full, published):
    cfg = read(root / grade.STUDY / "protocol.json")
    if not (
        digest(Path(grade.__file__)) == cfg["code"]
        and digest(refs) == cfg["refs"]
        and digest(paired / "paired.json") == cfg["paired"]
        and cfg["archives"][pred.STUDY] == DRAW
        and digest(root / "regional_fit/all/done.json") == pred.pred.base.fit.FIT
    ):
        raise ValueError("Changed parent")
    cohort = grade.base.old.cohort(paired, refs)
    m = read(root / "regional_fit/all/done.json")
    s = pred.pred.dec.Search(list(map(tuple, m["keys"])), m["vocab"])
    lookup = {
        (s.keys[g], int(c)): int(j)
        for g, c, j in zip(s.groups, s.classes, s.codes, strict=True)
    }
    raw = pred.pred.base.STUDY
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "paired": cfg["paired"],
        "refs": cfg["refs"],
        "archives": {grade.STUDY: GRADE, raw: pred.pred.CONTROL, pred.STUDY: DRAW},
        "helpers": signature(
            (
                "anonymous_pattern",
                "boundary_bundles",
                "propose_bundle_graphs",
                "stitch_topology",
                "score_coupled_images",
            )
        ),
    }

    def process(i, items, sig):
        row, h, d = items
        if (
            row["input"][raw] != sig[raw]
            or row["input"][pred.STUDY] != sig[pred.STUDY]
            or d["input"][raw] != sig[raw]
            or row["rejected"] != d["rejected"]
        ):
            raise ValueError("Unpaired inputs")
        return assess(s, lookup, row, h, d, cohort[i - 1])

    if full:
        store.old.base.check(root / STUDY, "first")
    store.stage(root, STUDY, tag, full, published, process, tables)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
