"""Check actual connected drawings and recover pre-veto estimates."""

import argparse
import csv
from pathlib import Path

import numpy as np
from predict_stitch_program import digest, read, record_json
from summarize_visual_mates import interval

from experiments.structure import connected_correction as front

g = front.audit.g
m = g.residual
base = front.base
SPEC = front.SPEC
STUDY = "grade_connected_correction"
SCORES = "629921a0cf7051a5af0762df46943470f7f18b6542ab3d368dff91956d8f72bc"
FEASIBLE = Path("reports/advice_feasibility.csv")
CONTROLS = ("projected", "cut", "advice")


def measure(v, arm, item, grade, text, ref, original):
    if not v:
        if original:
            raise ValueError("Generation rejection drift")
        return None
    if (
        not original
        or v["extra"] != original["choice"]["advice"] - original["choice"]["cut"]
    ):
        raise ValueError("Different switch")
    row = {k: g.vector(original, k).tolist() for k in CONTROLS}
    mode = v["source"]
    if not v["extra"]:
        if row["cut"] != original["values"][mode]:
            raise ValueError("Cut baseline drift")
        return {
            **row,
            "connected": row["cut"],
            "before": row["cut"][-4:],
            "extra": 0,
            "veto": 0,
            "mixed": 0,
        }
    p = base.parse_output(text, arm)[0]
    q, _ = base.reconstruct(p, item["variants"], front.ARMS[arm])
    z = front.proj.restore(p, q, {tuple(k) for k in v["selected"]})
    if front.proj.veto(z, p) != v["guard"]:
        raise ValueError("Different veto")
    target = base.reference(ref)
    links = grade["proof"][arm]["initial"]
    refs = m.recover(p, target[0], m.rule.expected(*target), links)
    a, b = m.evaluate(p, refs), m.evaluate(z, refs)
    d = m.totals([m.changes(a[key], b[key]) for key in refs])
    before = [d[k] for k in ("fixed", "broken", "net", "saved")]
    proof = {}
    if mode == "mixed":
        r = grade["results"][arm + "_" + front.ARMS[arm]]
        x, proof = m.prev.fixed(text, arm, item, target, p, z, r, links)
        if any(x[k] != d[k] for k in ("repair", "harm")) or x["cut"]:
            raise ValueError("Checker drift")
        actual = [x[k] for k in g.FIELDS[:8]] + [
            x["iou_ppm"] / 1e6,
            x["f1_ppm"] / 1e6,
            *before,
        ]
    else:
        actual = original["values"][mode]
        if not v["guard"]:
            np.testing.assert_allclose(before, actual[-4:], rtol=0, atol=1e-6)
    return {
        **row,
        "connected": actual,
        "before": before,
        "extra": 1,
        "mixed": int(mode == "mixed"),
        "veto": int(bool(v["guard"])),
        "proof": proof,
    }


def qualifies(index):
    ok = True
    index = index.copy()
    for arm in front.ARMS:
        a = index[arm, "connected"]
        p = index[arm, "projected"]
        ok &= a["iou"] >= p["iou"] - 0.001 * 500
        index[arm, "advice"] = a
    return int(ok and g.decide(index, "advice"))


def tables(rows):
    if [r["rank"] for r in rows] != list(range(1, 501)):
        raise ValueError("Wrong denominator")
    scores = []
    pairs = []
    index = {}
    with FEASIBLE.open(encoding="ascii") as f:
        estimates = {r["arm"]: r for r in csv.DictReader(f)}
    for arm in front.ARMS:
        x = [r[arm] for r in rows]
        good = [v for v in x if v]
        pilot = estimates[arm]
        a, b, net, saved = np.sum([v["before"] for v in good], axis=0)
        if [a, b, net, round(saved * 1000)] != [
            float(pilot[k]) for k in ("repair", "harm", "net", "saved_um")
        ]:
            raise ValueError("Inconsistent pre-veto prediction")
        data = {}
        for key in (*CONTROLS, "connected"):
            z = np.array([r[key] if r else np.zeros(len(g.FIELDS)) for r in x])
            data[key] = z
            r = dict(zip(g.FIELDS, z.sum(0), strict=True))
            index[arm, key] = r
            scores.append(
                {
                    "arm": arm,
                    "policy": key,
                    "n": 500,
                    "rejected": 500 - len(good),
                    **{
                        k: sum(v[k] for v in good) if key == "connected" else 0
                        for k in ("extra", "mixed", "veto")
                    },
                    **{
                        k: int(r[k])
                        for k in g.FIELDS
                        if k not in ("iou", "f1", "saved")
                    },
                    "iou_ppm": round(r["iou"] * 2000),
                    "f1_ppm": round(r["f1"] * 2000),
                    "saved_um": round(1000 * r["saved"]),
                }
            )
        for k in CONTROLS:
            diff = data["connected"] - data[k]
            for field, d, (avg, lo, hi) in zip(
                g.FIELDS, diff.T, interval(diff), strict=True
            ):
                pairs.append(
                    {
                        "arm": arm,
                        "base": k,
                        "metric": field,
                        "n": 500,
                        "up": int((d > 1e-9).sum()),
                        "down": int((d < -1e-9).sum()),
                        "diff_millionths": int(avg),
                        "lo": int(lo),
                        "hi": int(hi),
                    }
                )
    return {
        "connected_scores.csv": scores,
        "connected_pairs.csv": pairs,
        "connected_gate.csv": [{"pass": qualifies(index)}],
    }


def run(val, adr, refs, root, published):
    base.private(root)
    studies = {
        front.STUDY: digest(root / front.STUDY / "all/done.json"),
        g.STUDY: SCORES,
    }
    arc = [(root / k, front.src.bind(root / k, d)) for k, d in studies.items()]
    pred = read(root / front.STUDY / "protocol.json")
    if (
        pred["code"] != digest(Path(front.__file__))
        or pred["spec"] != digest(SPEC)
        or pred["archives"] != front.ARCHIVES
    ):
        raise ValueError("Changed selection")
    hashes, get, _, cases, texts, truth = base.load_sources(val, adr, refs)
    if pred["draw"] != hashes["draw8"]:
        raise ValueError("Different predictions")
    stamp = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "archives": studies,
        "sources": hashes,
        "refs": digest(refs),
        "feasible": digest(FEASIBLE),
        "dependencies": [
            digest(Path(y.__file__)) for y in (g, front, m, m.prev, m.prev.grade, base)
        ],
    }
    out = root / STUDY
    if not published:
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", stamp)
    if read(out / "protocol.json") != stamp:
        raise ValueError("Different protocol")
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            key = f"case_{i:03d}.json"
            sig = [idx[key] for _, idx in arc]
            choice, previous = [base.archive(p, idx, i) for p, idx in arc]
            draw, grade, _ = get(i)
            ref = truth[i - 1]
            if choice["input"][0] != previous["input"][0] or any(
                cases[i - 1][k] != ref[k] for k in ("design_id", "garment_id", "images")
            ):
                raise ValueError("Different input")
            rows.append(
                {
                    "rank": i,
                    "input": sig,
                    **{
                        k: measure(
                            choice["arms"][k],
                            k,
                            draw["drawings"][k],
                            grade,
                            texts[k][i - 1],
                            ref,
                            previous[k],
                        )
                        for k in front.ARMS
                    },
                }
            )
            if i % 50 == 0:
                print(i, flush=True)
        front.writer.save(
            out, part, rows, published, tables(rows) if n == 500 else None
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("val", "adr", "refs", "root"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--published", action="store_true")
    run(**vars(cli.parse_args()))
