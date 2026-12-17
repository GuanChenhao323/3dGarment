"""Assess blind warnings against sealed independent matches without rerunning the matcher."""

import argparse
from pathlib import Path

import numpy as np
from attribute_strong_f1 import GRADE
from check_plan_evidence import render
from cluster_plan_rules import cluster
from compare_contour_covariance import METRICS, breakdown
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_contour_covariance import gate
from grade_stronger import SUPPORT
from panel_identity import LOCK, PLAN, decisions
from plan_conditional_links import private
from predict_stitch_program import digest, record_json
from seam_fragments import signature
from summarize_visual_mates import interval

PARENTS = {
    "panel_identity": "panel_identity",
    "strong_grade": "grade_stronger",
    "strong_attribution": "attribute_strong_f1",
}
SEALS = {
    "panel_identity": "dcca16e4f7c6f76444a1b5f95d1e2cec37d02e03a2b7fd0bc021ad967314b36f",
    "strong_grade": GRADE,
    "strong_attribution": "35dcea63618d54d368965a69b6f80210a3d42eddc57b2e24fe001228a1061a0c",
}
CONTROLS = ("no_ease", "strong", "count", "motion")


def auc(event, scores, counts):
    y = np.array(event, bool)
    x = np.array(scores)
    k = np.array(counts)
    d = x[y, None] - x[~y]
    if not d.size:
        raise ValueError("Empty event")
    same = k[y, None] == k[~y]
    wins = (d > 0) * 2 + (d == 0)
    return {
        "pairs": d.size,
        "twice_wins": int(wins.sum()),
        "auc_ppm": round(5e5 * wins.mean()),
        "within_pairs": int(same.sum()),
        "within_twice": int(wins[same].sum()),
        "within_ppm": round(5e5 * wins[same].mean()) if same.any() else -1,
    }


def warning(rows, alarms):
    out = []
    for name in ("change", "loss", "gain"):
        event = [r[name] for r in rows]
        for k in ("relative", "count", "motion"):
            flags = alarms[k]
            tp = sum(r[name] and r["rank"] in flags for r in rows)
            out.append(
                {
                    "event": name,
                    "feature": k,
                    "events": sum(event),
                    "flagged": len(flags),
                    "hit": tp,
                    "miss": sum(event) - tp,
                    "false": len(flags) - tp,
                    **auc(event, [r[k] for r in rows], [r["count"] for r in rows]),
                }
            )
    return out


def scores(row, k):
    return row["scores"]["no_ease" if row["choice"][k] else "strong"]


def compare(part, info):
    terms = [(k, m) for k in CONTROLS for m in METRICS]
    x = np.array(
        [
            [
                (scores(r, "relative")[m] - scores(r, k)[m])
                / (1e6 if m.endswith("_ppm") else 1)
                for k, m in terms
            ]
            for r in part
        ]
    )
    group = cluster([r["label"] for r in part], x)
    rows = []
    for j, ((k, m), ci, g) in enumerate(zip(terms, interval(x), group, strict=True)):
        rows.append(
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
        )
    return rows


def choice_flow(row, k):
    a = row["scores"]["no_ease"]
    z = scores(row, k)
    f = (
        row["flow"]
        if not row["choice"][k]
        else {
            "stable": a["matched"],
            "absent": a["unmatched"],
            "still_bad": a["over"],
            "still_good": a["matched"] - a["over"],
        }
    )
    return {
        "pairs": row["pairs"],
        "scores": {"base": a, "full": z},
        "changes": {"base": f},
    }


def tables(rows, alarms):
    curves = warning(rows, alarms)
    report = []
    flow = []
    effects = []
    totals = {}
    for tag, n in SUPPORT.items():
        part = [r for r in rows if tag in r["tags"]]
        if len(part) != n:
            raise ValueError("Missing designs")
        info = {"support": tag, "n": n}
        totals[tag] = {}
        for k in alarms:
            v = [scores(r, k) for r in part]
            z = {m: sum(s[m] for s in v) for m in v[0]}
            totals[tag][k] = z.copy()
            for m in ("iou_ppm", "f1_ppm"):
                z[m + "_sum"] = z[m]
                z[m] = round(z[m] / n)
            z["max_um"] = max(s["motion_um"] for s in v)
            z["motion_um"] = round(z["motion_um"] / z["valid"]) if z["valid"] else -1
            report.append(
                {
                    **info,
                    "policy": k,
                    "fallback": sum(r["choice"][k] for r in part),
                    **z,
                }
            )
            flow.append(
                {
                    **info,
                    "policy": k,
                    **breakdown([choice_flow(r, k) for r in part], "base"),
                }
            )
        if tag in ("all", "remaining"):
            effects.extend(compare(part, info))
    a, t = totals["all"], totals["remaining"]
    aux = {
        k: {"safe": sum(r["scores"][k]["safe"] for r in rows)}
        for k in ("diagonal", "isotropic")
    }
    gains = sum(
        scores(r, "relative")["safe"] > scores(r, "no_ease")["safe"]
        for r in rows
        if "unseen" in r["tags"]
    )
    flags = gate({**aux, "no_ease": a["no_ease"], "full": a["relative"]}, gains)
    flags.pop("advance")
    flags["strict_clean"] = int(a["relative"]["clean"] > a["no_ease"]["clean"])
    flags["remaining_no_ease"] = int(t["relative"]["clean"] >= t["no_ease"]["clean"])
    flags["remaining_full"] = int(
        t["relative"]["clean"]
        > sum(r["scores"]["full"]["clean"] for r in rows if "remaining" in r["tags"])
    )
    for m in ("clean", "f1_ppm"):
        flags["controls_" + m] = int(
            a["relative"][m] >= max(a[k][m] for k in ("motion", "count"))
        )
    flags["advance"] = int(all(flags.values()))
    c = {v["feature"]: v for v in curves if v["event"] == "change"}
    z = c["relative"]
    flags["warning"] = int(
        z["twice_wins"] > max(c[k]["twice_wins"] for k in ("motion", "count"))
        and z["within_twice"] * 5 > 6 * z["within_pairs"]
    )
    return {
        "identity_auc.csv": curves,
        "identity_effects.csv": effects,
        "identity_scores.csv": report,
        "identity_flows.csv": flow,
        "identity_gate.csv": [flags],
    }


def run(root, published):
    private(root)
    src = {k: inputs(root / k, "all", v) for k, v in PARENTS.items()}
    if any(
        digest(root / k / "all/done.json") != SEALS[k]
        or any(m["sources"][u] != h for u, h in LOCK.items())
        for k, (m, _) in src.items()
    ):
        raise ValueError("Unlinked sources")
    pred = src["panel_identity"][0]
    if pred["plan"] != digest(PLAN):
        raise ValueError("Changed plan")
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": pred["plan"],
        "sources": SEALS,
        "helpers": {
            **pred["helpers"],
            **src["strong_attribution"][0]["helpers"],
            **signature(PARENTS.values()),
        },
    }
    rows = [
        checked(root / "panel_identity", src["panel_identity"][1], i)
        for i in range(1, 501)
    ]
    alarms = decisions(rows)
    for i, r in enumerate(rows, 1):
        z, a = [
            checked(root / k, src[k][1], i)
            for k in ("strong_grade", "strong_attribution")
        ]
        if not (
            all(r["input"][k] == z["input"][k] == a["input"][k] for k in LOCK)
            and a["input"]["strong_grade"]
            == src["strong_grade"][1][f"case_{i:03d}.json"]
            and z["tags"] == a["tags"]
            and all(
                a["cells"][cell]["ppm"] == z["scores"][k]["f1_ppm"]
                for cell, k in (("p0e0", "no_ease"), ("p1e1", "strong"))
            )
        ):
            raise ValueError("Changed proposal or grade")
        d = z["scores"]["strong"]["f1_ppm"] - z["scores"]["no_ease"]["f1_ppm"]
        r.update(
            {
                "scores": z["scores"],
                "tags": z["tags"],
                "flow": z["flow"]["no_ease"],
                "label": z["label"],
                "pairs": z["pairs"],
                "change": 1 - a["same"],
                "loss": int(d < 0),
                "gain": int(d > 0),
                "choice": {k: int(i in v) for k, v in alarms.items()},
            }
        )
    data = tables(rows, alarms)
    out = root / "identity_grade"
    if published:
        old, _ = inputs(out, "all", Path(__file__).stem)
        if old != meta or any(
            render(v) != p.read_bytes()
            for k, v in data.items()
            for p in (out / "all" / k, Path("reports") / k)
        ):
            raise ValueError("Table changed")
        print("Verified panel identity comparison")
        return
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", meta)
    finish(out, "all", {}, data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
