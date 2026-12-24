"""Measure feasibility before and after incorporating generated length requests."""

import argparse
from pathlib import Path

import numpy as np
from minimum_seam_radius import isolated
from score_stitch_program import parse_output
from solve_local_seam_graph import residual
from summarize_visual_mates import interval

from experiments.structure import audit_novel_counts as old
from experiments.structure import draw_novel_counts as model
from experiments.structure import draw_shared_budget as src
from experiments.structure import vote_reach as reach
from sewable.gen.stitch_program import compact, expand

SPEC = Path("docs/motion-stages.md")
STUDY = "motion_stages"
ARCHIVES = {
    src.STUDY: "e0d917700f8968170efa5467cb8f7dd1f29dc4aeba867d340e914ea29bd975a6",
    "draw": src.ARCHIVES["draw"],
}
STAGES = ("neutral", "linked", "projected")
KEYS = (
    "missing",
    "seams",
    "over",
    "excess_um",
    "pass",
    "single_block",
    "joint_block",
    "witness",
)
PAIRS = (("shared", "independent"), ("shared", "free"), ("independent", "free"))


def measure(p, ops, check):
    s = dict.fromkeys(KEYS, 0)
    if p is None:
        s["missing"] = 1
        return s
    if not ops or len(ops) != len(p.stitches):
        raise ValueError("Missing operation")
    errors = np.array([residual(p, op) for op in ops], float)
    if not np.isfinite(errors).all():
        raise ValueError("Nonfinite residual")
    s.update(
        seams=len(ops),
        over=int((errors > 3).sum()),
        excess_um=round(float(np.maximum(errors - 3, 0).sum()) * 1000),
    )
    s["pass"] = int(s["over"] == 0)
    if check:
        fixed = isolated(p, ops)[1]
        if fixed:
            s["single_block"] = 1
        elif s["pass"] or reach.feasible(p, ops)[0]:
            s["witness"] = 1
        else:
            s["joint_block"] = 1
        if s["pass"] > s["witness"]:
            raise ValueError("Rejected zero motion")
    return s


def stages(entry, base):
    drawings = [entry["unlinked"]["drawing"], entry["drawing"]]
    ops = expand(base["geometry"], entry["rules"])
    panels = []
    for d in drawings:
        src.unchanged(base, d)
        panels.append(
            parse_output(compact(d["geometry"]), "geometry")[0]
            if d["status"] == "ok"
            else None
        )
    sol = entry["solution"]
    q = model.match.restore(panels[1], **sol["step"]) if sol["status"] == "ok" else None
    check = [measure(p, ops, True) for p in panels] + [measure(q, ops, False)]
    if check[-1]["pass"] > check[1]["witness"]:
        raise ValueError("Existing projection refutes exclusion")
    return dict(zip(STAGES, check, strict=True))


def evaluate(items, sig):
    changed, parent = items
    if changed["input"][2] != sig[1] or changed["input"][1] != parent["input"]:
        raise ValueError("Wrong control")
    raw = parent["drawings"][parent["owners"]["joint"]]
    free = {**raw["entries"]["separate"], "unlinked": raw["free"]}
    entries = {"free": free, **changed["entries"]}
    if set(changed["entries"]) != set(src.ARMS[1:]) or any(
        e["rules"] != free["rules"] for e in entries.values()
    ):
        raise ValueError("Mismatched policies")
    return {k: stages(entries[k], free["drawing"]) for k in src.ARMS}


def tables(rows):
    if [r["rank"] for r in rows] != list(range(1, 501)):
        raise ValueError("Missing ranks")
    totals = []
    changes = []
    transitions = []
    for k in src.ARMS:
        sub = [r["scores"][k] for r in rows]
        for stage in STAGES:
            s = {key: sum(z[stage][key] for z in sub) for key in KEYS}
            if (
                stage != "projected"
                and sum(
                    s[f] for f in ("single_block", "joint_block", "missing", "witness")
                )
                != 500
            ):
                raise ValueError("Feasibility partition")
            totals.append({"arm": k, "stage": stage, "n": 500, **s})
        for i in (0, 1):
            for j in (0, 1):
                group = [
                    z
                    for z in sub
                    if z["neutral"]["witness"] == i and z["linked"]["witness"] == j
                ]
                transitions.append(
                    {
                        "arm": k,
                        "neutral": i,
                        "linked": j,
                        "n": len(group),
                        "projected": sum(z["projected"]["pass"] for z in group),
                        "missing": sum(
                            any(z[t]["missing"] for t in STAGES) for z in group
                        ),
                    }
                )
    for stage in STAGES:
        f = "pass" if stage == "projected" else "witness"
        diff = np.array(
            [
                [r["scores"][a][stage][f] - r["scores"][b][stage][f] for a, b in PAIRS]
                for r in rows
            ]
        )
        for (a, b), d, (m, lo, hi) in zip(PAIRS, diff.T, interval(diff), strict=True):
            changes.append(
                {
                    "stage": stage,
                    "metric": f,
                    "a": a,
                    "b": b,
                    "gain": int((d > 0).sum()),
                    "loss": int((d < 0).sum()),
                    "diff_ppm": int(m),
                    "lo": int(lo),
                    "hi": int(hi),
                }
            )
    return {
        "motion_stages_scores.csv": totals,
        "motion_stages_pairs.csv": changes,
        "motion_stages_transitions.csv": transitions,
    }


def run(root, published, full):
    old.private(root)
    arc = [(root / k, old.bind(root / k, h)) for k, h in ARCHIVES.items()]
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": old.digest(SPEC),
        "archives": ARCHIVES,
        "helpers": model.signature(
            (
                "minimum_seam_radius",
                "free_boundary_lengths",
                "solve_local_seam_graph",
                "summarize_visual_mates",
                "score_stitch_program",
            )
        ),
        "extra": [
            old.digest(Path(m.__file__))
            for m in (src, src.replay, model, model.match, reach)
        ],
    }
    out = root / STUDY
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", stamp)
    if old.read(out / "protocol.json") != stamp:
        raise ValueError("Inputs changed")
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            sig = [idx[f"case_{i:03d}.json"] for _, idx in arc]
            items = [old.checked(p, idx, i) for p, idx in arc]
            rows.append({"rank": i, "input": sig, "scores": evaluate(items, sig)})
            if i % 50 == 0:
                print(i, flush=True)
        model.save(out, part, rows, published, tables(rows) if n == 500 else None)
        if not (published or full):
            break


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--full", action="store_true")
    cli.add_argument("--published", action="store_true")
    run(**vars(cli.parse_args()))
