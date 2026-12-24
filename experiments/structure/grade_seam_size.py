"""Compare predicted seam scales before and after closing the original drawings."""

import argparse
import math
from pathlib import Path

import numpy as np

from experiments.structure import draw_seam_size as draw
from experiments.structure import pair_magnitude as src

old = src.old
model = src.model
prior = src.prior
STUDY = "grade_seam_size"
ARMS = draw.ARMS
PAIRS = (
    ("pair", "original"),
    ("pair", "raw"),
    ("pair", "side"),
    ("side", "raw"),
    ("raw", "original"),
)
ERRORS = ("goal", "drawn", "rms")
GROUPS = (
    ("all", 500, 301),
    ("separated", 296, 143),
    ("unseen", 111, 29),
    ("novel", 42, 4),
)


def norm(v):
    a = np.asarray(v, dtype=float)
    if a.ndim != 2 or a.shape[1] != 2 or not np.isfinite(a).all() or (a < 0).any():
        raise ValueError("Invalid length array")
    return np.hypot(a[:, 0], a[:, 1])


def check(goals, before):
    original = np.asarray(goals["original"], dtype=float)
    scale = norm(original)
    baseline = norm(before)
    if (scale <= 0).any() or scale.shape != baseline.shape:
        raise ValueError("Invalid projection")
    for k, v in goals.items():
        if v is None and k in draw.fit.MODES:
            continue
        mag = norm(v)
        if (
            (mag <= 0).any()
            or mag.shape != scale.shape
            or not np.allclose(
                np.asarray(v) / mag[:, None],
                original / scale[:, None],
                atol=2e-6,
                rtol=0,
            )
        ):
            raise ValueError("Changed command")
        if k == "raw" and not np.allclose(mag, baseline, atol=2e-5, rtol=2e-6):
            raise ValueError("Raw norm")
        if k in draw.fit.MODES and (
            (mag < 0.499998 * baseline).any() or (mag > 2.000002 * baseline).any()
        ):
            raise ValueError("Unbounded change")


def evaluate(items, sig, ref):
    _, raw, loc, sep, generated = items
    if (
        generated["input"] != sig[:2]
        or raw["input"] != sig[0]
        or sep["input"][0] != sig[2]
        or sep["input"][2] != sig[1]
    ):
        raise ValueError("Unpaired drawing")
    item = raw["drawings"][raw["owners"]["joint"]]
    orig = item["entries"]["separate"]
    entries = generated["entries"]
    if (
        orig["rules"] != generated["rules"]
        or entries["original"]["drawing"] != orig["drawing"]
    ):
        raise ValueError("Original changed")
    check({k: entries[k]["goal"] for k in ARMS}, item["free"]["before"])
    row = {
        **{k: loc[k] for k in ("key", "unseen", "novel")},
        "separated": int(sep["group"] == "separated"),
        "eligible": sep["order"],
        "instructions": sep["amounts"],
        "scores": {},
    }
    if bool(loc["scores"]) != bool(row["eligible"]):
        raise ValueError("Eligibility")
    if not row["eligible"]:
        row["scores"] = {k: {**src.flags(None), **dict.fromkeys(ERRORS)} for k in ARMS}
        return row
    m = {tuple(a): tuple(b) for a, b in loc["addresses"]}
    gt, decl = src.base.reference(ref)
    truth = src.base.expected(gt, decl)
    pairs = [
        (tuple(a), tuple(b)) for a, b, _ in orig["drawing"]["geometry"]["stitches"]
    ]
    target = norm([[gt.edge(m[e]).length() for e in pair] for pair in pairs])
    for k in ARMS:
        entry = entries[k]
        p = src.screen.radius.geometry(entry["drawing"])
        z = src.screen.measure(p, m, gt, truth) if p is not None else None
        if k == "original":
            src.screen.check(z, loc["scores"]["predicted"])
        score = {**src.flags(z), **dict.fromkeys(ERRORS)}
        if z is not None:
            drawn = norm([[p.edge(e).length() for e in pair] for pair in pairs])
            goal = norm(entry["goal"])
            score.update(
                goal=float(np.abs(goal - target).mean()),
                drawn=float(np.abs(drawn - target).mean()),
                rms=z["rms"],
            )
        row["scores"][k] = score
    return row


def decision(s):
    z = s["pair"]
    tests = {
        "combined": int(
            z["combined"] > max(s[a]["combined"] for a in ("raw", "original"))
            and z["combined"] >= s["side"]["combined"]
        ),
        "located": int(
            all(z["located"] > s[a]["located"] for a in ARMS if a != "pair")
        ),
        "error": int(all(z["goal"] < s[a]["goal"] for a in ARMS if a != "pair")),
        "cut": int(z["cut_ok"] >= s["original"]["cut_ok"]),
    }
    return {**tests, "advance": int(all(tests.values()))}


def median(seq, k, f):
    values = [r["scores"][k][f] for r in seq if r["eligible"]]
    return float(np.median([v if v is not None else math.inf for v in values]))


def transitions(seq):
    out = dict.fromkeys(
        (
            "better_goal",
            "better_drawn",
            "lower_rms",
            "located",
            "cut",
            "length",
            "gathers",
        ),
        0,
    )
    for r in seq:
        if not r["eligible"]:
            continue
        a, b = r["scores"]["pair"], r["scores"]["original"]
        if not a["valid"]:
            continue
        tests = (
            a["goal"] < b["goal"],
            a["drawn"] < b["drawn"],
            a["rms"] < b["rms"],
            a["located"],
            a["cut_ok"],
            a["length_ok"],
            r["instructions"],
        )
        for key, value in zip(out, tests, strict=True):
            if not value:
                break
            out[key] += 1
    return out


def tables(rows):
    if [r["rank"] for r in rows] != list(range(1, 501)):
        raise ValueError("Missing inputs")
    totals = []
    effects = []
    flow = []
    for group, n, count in GROUPS:
        seq = [r for r in rows if group == "all" or r[group]]
        if len(seq) != n or sum(r["eligible"] for r in seq) != count:
            raise ValueError("Wrong denominator")
        sums = {
            k: {f: sum(r["scores"][k][f] for r in seq) for f in src.FIELDS}
            for k in ARMS
        }
        expected = {
            "all": (84, 60),
            "separated": (22, 1),
            "unseen": (4, 1),
            "novel": (0, 0),
        }
        ctrl = sums["original"]
        if (ctrl["located"], ctrl["combined"]) != expected[group] or ctrl[
            "valid"
        ] != count:
            raise ValueError("Baseline drift")
        for arm, z in sums.items():
            vals = {f: median(seq, arm, f) for f in ERRORS}
            totals.append(
                {
                    "group": group,
                    "n": n,
                    "eligible": count,
                    "arm": arm,
                    "rejected": count - z["valid"],
                    **z,
                    **{f + "_mm": format(v, ".10f") for f, v in vals.items()},
                }
            )
            z.update(vals)
        flow.append({"group": group, "eligible": count, **transitions(seq)})
        if group == "all":
            gate = decision(sums)
        for f in ("combined", "located", "cut_ok", "length_ok"):
            dif = np.array(
                [[r["scores"][a][f] - r["scores"][b][f] for a, b in PAIRS] for r in seq]
            )
            bounds = prior.interval(dif)
            clusters = prior.cluster([r["key"] for r in seq], dif.tolist())
            for (a, b), v, (mean, lo, hi), z in zip(
                PAIRS, dif.T, bounds, clusters, strict=True
            ):
                if mean != z["delta_ppm"] or int(v.sum()) != sums[a][f] - sums[b][f]:
                    raise ValueError("Wrong delta")
                effects.append(
                    {
                        "group": group,
                        "metric": f,
                        "arm": a,
                        "control": b,
                        "gain": int((v == 1).sum()),
                        "loss": int((v == -1).sum()),
                        "delta_ppm": int(mean),
                        "lo": int(lo),
                        "hi": int(hi),
                        "orders": z["groups"],
                        "cluster_lo": z["lo_ppm"],
                        "cluster_hi": z["hi_ppm"],
                    }
                )

    return {
        "seam_size_counts.csv": totals,
        "seam_size_pairs.csv": effects,
        "seam_size_flow.csv": flow,
        "seam_size_gate.csv": [gate],
    }


def run(root, paired, refs, archive, published):
    old.private(root)
    sources = {**src.ARCHIVES, draw.STUDY: archive}
    arc = [(root / k, old.bind(root / k, h)) for k, h in sources.items()]
    tag = old.read(root / prior.STUDY / "protocol.json")
    stage = old.read(root / draw.STUDY / "protocol.json")
    if (
        stage["code"] != old.digest(Path(draw.__file__))
        or stage["spec"] != old.digest(draw.fit.SPEC)
        or stage["paired"] != tag["paired"]
        or tag["paired"] != old.digest(paired / "paired.json")
        or tag["refs"] != old.digest(refs)
    ):
        raise ValueError("Changed population")
    cohort = old.cohort(paired, refs)
    out = root / STUDY
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": stage["spec"],
        "archives": sources,
        "paired": tag["paired"],
        "refs": tag["refs"],
        "modules": [
            old.digest(Path(m.__file__))
            for m in (model, old, src, prior, src.screen, src.base, src.screen.radius)
        ],
        "helpers": model.signature(
            (
                "cluster_plan_rules",
                "summarize_visual_mates",
                "score_rule_recovery",
                "guard_cut_geometry",
            )
        ),
    }
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", stamp)
    if old.read(out / "protocol.json") != stamp:
        raise ValueError("Protocol drift")
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            sig = [idx[f"case_{i:03d}.json"] for _, idx in arc]
            items = [old.checked(p, idx, i) for p, idx in arc]
            z = evaluate(items, sig, cohort[i - 1])
            rows.append({"rank": i, "input": sig, **z})
            if i % 50 == 0:
                print(i, flush=True)
        model.save(out, part, rows, published, tables(rows) if n == 500 else None)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "paired", "refs"):
        p.add_argument(name, type=Path)
    p.add_argument("archive")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
