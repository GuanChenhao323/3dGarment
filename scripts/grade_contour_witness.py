"""Score precomputed votes against the sealed fresh assignments on both candidates."""

import argparse
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from cluster_plan_rules import cluster
from compare_contour_covariance import METRICS, breakdown
from compare_vertex_transfer import inputs
from contour_witness import PLAN
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_contour_covariance import gate
from grade_panel_identity import SEALS, choice_flow, scores
from grade_stronger import SUPPORT
from panel_identity import LOCK
from plan_conditional_links import private
from predict_stitch_program import digest, record_json
from seam_fragments import signature
from summarize_visual_mates import interval

VOTE = "bcfdb0261587b32adb7ae28c265c2c11d5b998aca3581e782dc8a33d0f2b4681"
ARMS = ("both", "wrong", "distance", "geometry", "program")
BASE = ("no_ease", "strong")


def direction(rows, k):
    counts = {
        t + "_" + u: 0 for t in ("gain", "loss", "tie") for u in ("old", "new", "skip")
    }
    for r in rows:
        v = r["margins"][k]
        d = r["scores"]["strong"]["f1_ppm"] - r["scores"]["no_ease"]["f1_ppm"]
        counts[
            ("gain" if d > 0 else "loss" if d < 0 else "tie")
            + "_"
            + ("old" if v > 0 else "new" if v < 0 else "skip")
        ] += 1
    win = counts["gain_new"] + counts["loss_old"]
    loss = counts["gain_old"] + counts["loss_new"]
    return {**counts, "win": win, "loss": loss, "net": win - loss, "called": win + loss}


def paired(rows, info):
    terms = [(k, m) for k in (*BASE, *ARMS[1:]) for m in METRICS]
    x = np.array(
        [
            [
                (scores(r, "both")[m] - scores(r, k)[m])
                / (1e6 if m.endswith("_ppm") else 1)
                for k, m in terms
            ]
            for r in rows
        ]
    )
    group = cluster([r["label"] for r in rows], x)
    return [
        {
            **info,
            "vs": k,
            "metric": m,
            "higher": int(sum(x[:, j] > 0)),
            "lower": int(sum(x[:, j] < 0)),
            "delta_ppm": int(ci[0]),
            "lo_ppm": int(ci[1]),
            "hi_ppm": int(ci[2]),
            "groups": g["groups"],
            "positive": g["positive"],
            "negative": g["negative"],
            "group_lo_ppm": g["lo_ppm"],
            "group_hi_ppm": g["hi_ppm"],
        }
        for j, ((k, m), ci, g) in enumerate(zip(terms, interval(x), group, strict=True))
    ]


def tables(rows):
    summary = []
    flows = []
    effects = []
    changes = []
    available = []
    totals = {}
    for tag, n in SUPPORT.items():
        part = [r for r in rows if tag in r["tags"]]
        if len(part) != n:
            raise ValueError("Missing designs")
        info = {"support": tag, "n": n}
        totals[tag] = {}
        for arm in ("geometry", "program"):
            valid = sum(r["valid"][arm] for r in part)
            shift = sum(r["shift"][arm] is not None for r in part)
            available.append(
                {
                    **info,
                    "arm": arm,
                    "invalid": n - valid,
                    "shifted": shift,
                    "unpaired": valid - shift,
                }
            )
        for k in (*BASE, *ARMS):
            records = [scores(r, k) for r in part]
            z = {m: sum(x[m] for x in records) for m in records[0]}
            totals[tag][k] = z.copy()
            for m in ("iou_ppm", "f1_ppm"):
                z[m + "_sum"] = z[m]
                z[m] = round(z[m] / n)
            z["max_um"] = max(x["motion_um"] for x in records)
            z["motion_um"] = round(z["motion_um"] / z["valid"]) if z["valid"] else -1
            summary.append(
                {
                    **info,
                    "policy": k,
                    "fallback": sum(r["choice"][k] for r in part),
                    **z,
                }
            )
            flows.append(
                {
                    **info,
                    "policy": k,
                    **breakdown([choice_flow(r, k) for r in part], "base"),
                }
            )
            if k in ARMS:
                changes.append({**info, "policy": k, **direction(part, k)})
        if tag in ("all", "remaining"):
            effects.extend(paired(part, info))
    a, t = totals["all"], totals["remaining"]
    aux = {
        k: {"safe": sum(r["scores"][k]["safe"] for r in rows)}
        for k in ("diagonal", "isotropic")
    }
    gains = sum(
        scores(r, "both")["safe"] > scores(r, "no_ease")["safe"]
        for r in rows
        if "unseen" in r["tags"]
    )
    flags = gate({**aux, "no_ease": a["no_ease"], "full": a["both"]}, gains)
    flags.pop("advance")
    flags["strict_clean"] = int(a["both"]["clean"] > a["no_ease"]["clean"])
    flags["remaining_no_ease"] = int(t["both"]["clean"] >= t["no_ease"]["clean"])
    flags["remaining_full"] = int(
        t["both"]["clean"]
        > sum(r["scores"]["full"]["clean"] for r in rows if "remaining" in r["tags"])
    )
    flags["controls_clean"] = int(
        a["both"]["clean"] >= max(a[k]["clean"] for k in ("wrong", "distance"))
    )
    flags["controls_f1"] = int(
        a["both"]["f1_ppm"] > max(a[k]["f1_ppm"] for k in ("wrong", "distance"))
    )
    flags["direction"] = int(
        direction(rows, "both")["net"] > max(0, direction(rows, "wrong")["net"])
    )
    flags["advance"] = int(all(flags.values()))
    return {
        "vote_scores.csv": summary,
        "vote_flows.csv": flows,
        "vote_effects.csv": effects,
        "vote_gate.csv": [flags],
        "vote_direction.csv": changes,
        "vote_availability.csv": available,
    }


def run(root, published):
    private(root)
    pred = root / "contour_witness"
    grade = root / "strong_grade"
    m, f = inputs(pred, "all", "contour_witness")
    g, index = inputs(grade, "all", "grade_stronger")
    if not (
        digest(pred / "all/done.json") == VOTE
        and m["plan"] == digest(PLAN)
        and digest(grade / "all/done.json") == SEALS["strong_grade"]
        and all(m["sources"][k] == g["sources"][k] == v for k, v in LOCK.items())
    ):
        raise ValueError("Wrong archive")
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": m["plan"],
        "sources": {"contour_witness": VOTE, "strong_grade": SEALS["strong_grade"]},
        "helpers": {
            **m["helpers"],
            **g["helpers"],
            **signature(("grade_stronger", "contour_witness", "grade_panel_identity")),
        },
    }
    rows = []
    for i in range(1, 501):
        r = checked(pred, f, i)
        z = checked(grade, index, i)
        if any(r["input"][k] != z["input"][k] for k in LOCK) or any(
            v == i - 1 for v in r["shift"].values()
        ):
            raise ValueError("Unpaired row or wrong-image control")
        r.update(
            {
                "scores": z["scores"],
                "tags": z["tags"],
                "flow": z["flow"]["no_ease"],
                "label": z["label"],
                "pairs": z["pairs"],
                "choice": {
                    "no_ease": 1,
                    "strong": 0,
                    **{k: int(r["margins"][k] > 0) for k in ARMS},
                },
            }
        )
        rows.append(r)
    data = tables(rows)
    out = root / "witness_vote_grade"
    if published:
        old, _ = inputs(out, "all", Path(__file__).stem)
        if old != meta or any(
            render(v) != p.read_bytes()
            for k, v in data.items()
            for p in (out / "all" / k, Path("reports") / k)
        ):
            raise ValueError("Table changed")
        print("Verified image vote comparison")
        return
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", meta)
    finish(out, "all", {}, data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
