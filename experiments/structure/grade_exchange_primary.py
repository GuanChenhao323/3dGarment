"""Grade both primary roles against the same declarations on the same drawings."""

import argparse
from pathlib import Path

import numpy as np
from predict_stitch_program import digest, read, record_json
from summarize_visual_mates import interval

from experiments.structure import exchange_primary as front
from experiments.structure import grade_connected_correction as previous

base = front.base
g = previous.g
m = previous.m
SPEC = front.SPEC
STUDY = "grade_exchange_primary"
SCORES = "181839236e11f95186753b8385a1cb1f5d71d8c77b6975a7c94ab04774ceebb9"
KEYS = ("emitted", "procedure", "emitted_full", "procedure_full")
PAIRS = (
    KEYS[:2],
    KEYS[2:],
    ("emitted", "emitted_full"),
    ("procedure", "procedure_full"),
)


def vector(t, d):
    if (
        any(t[k] != d[k] for k in ("repair", "harm", "matched"))
        or t["over"] != d["end"]
    ):
        raise ValueError("Directed mismatch")
    return [
        t[k] for k in ("t2", "verified", "joint", "own", "t1_fail", "repair", "harm")
    ] + [
        t["repair"] - t["harm"],
        t["iou_ppm"] / 1e6,
        t["f1_ppm"] / 1e6,
        d["fixed"],
        d["broken"],
        d["net"],
        d["saved"],
    ]


def measure(choice, old, excess, text, item, history, ref):
    if choice is None:
        if old or excess or "invalid" not in item:
            raise ValueError("Wrong rejection")
        return None
    t = history["results"]["program_procedure"]
    v = m.totals(list(excess["scores"]["procedure"].values()))
    full = vector(t, v)
    if t["own"] != int(choice["procedure"]["pick"]["after"] == t["n_pred"]):
        raise ValueError("Wrong primary")
    if not choice["emitted"]["changed"] and old["projected"] != old["connected"]:
        raise ValueError("Unexpected score change")
    result = {
        "emitted": old["connected"],
        "emitted_full": old["projected"],
        "procedure_full": full,
        "procedure": full,
        "changed": {k: r["changed"] for k, r in choice.items()},
    }
    if not choice["procedure"]["changed"]:
        return result
    p = base.parse_output(text, "program")[0]
    q, ops = base.reconstruct(p, item["variants"], "procedure")
    z = front.proj.restore(p, q, {tuple(k) for k in choice["procedure"]["keep"]})
    if not front.proj.travel(q, z):
        raise ValueError("Identical outcome")
    target = base.reference(ref)
    links = history["proof"]["program"]["initial"]
    pos = {k: y.vertices.tolist() for k, y in z.panels.items()}
    motion = base.displacement(p, z)
    variants = {
        k: {**r, "vertices": pos, "motion": motion} if "owner" not in r else r
        for k, r in item["variants"].items()
    }
    rows, proof = m.prev.grade.assess(
        text, "program", {**item, "variants": variants}, target
    )
    x = rows["procedure"]
    if any(
        t[k] != x[k]
        for k in ("correct", "full_rule", "matched", "complete", "n_pred", "n_gt")
    ) or base.compact(proof["initial"]) != base.compact(links):
        raise ValueError("Different addresses or instructions")
    if x["own_bad"] != int(sum(front.proj.errors(z, ops) > 3)):
        raise ValueError("Own requests drift")
    refs = m.recover(p, target[0], m.rule.expected(*target), links)
    a, b = m.evaluate(p, refs), m.evaluate(z, refs)
    d = m.totals([m.changes(a[k], b[k]) for k in refs])
    result.update(procedure=vector(x, d), proof=proof["post"])
    return result


def prefer(a, b):
    return int(
        a["joint"] - b["joint"] >= 5
        and all(a[k] >= b[k] for k in ("verified", "t2", "directed", "saved"))
        and a["broken"] <= b["broken"]
        and min(a[k] - b[k] for k in ("iou", "f1")) >= -1 - 1e-9
    )


def tables(rows):
    if [r["rank"] for r in rows] != list(range(1, 501)):
        raise ValueError("Wrong population")
    sub = [r["scores"] for r in rows]
    if sub.count(None) != 32:
        raise ValueError("Wrong rejections")
    values = {}
    index = {}
    summaries = []
    pairs = []
    for k in KEYS:
        z = np.stack([x[k] if x else np.zeros(len(g.FIELDS)) for x in sub])
        values[k] = z
        r = dict(zip(g.FIELDS, z.sum(0), strict=True))
        index[k] = r
        summaries.append(
            {
                "policy": k,
                "n": 500,
                "rejected": 32,
                "changed": sum(x["changed"].get(k, 0) for x in sub if x),
                **{
                    name: int(r[name])
                    for name in g.FIELDS
                    if name not in ("iou", "f1", "saved")
                },
                "iou_ppm": round(r["iou"] * 2000),
                "f1_ppm": round(r["f1"] * 2000),
                "saved_um": round(1000 * r["saved"]),
            }
        )
    for k, b in PAIRS:
        diff = values[k] - values[b]
        for field, d, (avg, lo, hi) in zip(
            g.FIELDS, diff.T, interval(diff), strict=True
        ):
            pairs.append(
                {
                    "policy": k,
                    "base": b,
                    "metric": field,
                    "n": 500,
                    "up": int((d > 1e-9).sum()),
                    "down": int((d < -1e-9).sum()),
                    "diff_millionths": int(avg),
                    "lo": int(lo),
                    "hi": int(hi),
                }
            )
    gate = [
        {"policy": k, "pass": prefer(index[k], index[b])}
        for k, b in (KEYS[:2], KEYS[1::-1])
    ]
    return {
        "exchange_roles.csv": summaries,
        "exchange_pairs.csv": pairs,
        "exchange_gate.csv": gate,
    }


def run(val, adr, refs, root, published):
    base.private(root)
    studies = {
        front.STUDY: digest(root / front.STUDY / "all/done.json"),
        previous.STUDY: SCORES,
        m.STUDY: g.EXCESS,
    }
    arc = [(root / k, front.src.bind(root / k, d)) for k, d in studies.items()]
    blind = front.src.bind(root / front.proj.STUDY, front.src.BLIND)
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
            choice, prior, excess = [base.archive(p, idx, i) for p, idx in arc]
            draw, grade, original = get(i)
            ref = truth[i - 1]
            if (
                choice["input"][0] != prior["input"][0]
                or choice["input"][2] != excess["input"][0]
                or original["draw8"]
                != base.archive(root / front.proj.STUDY, blind, i)["input"]
                or any(
                    cases[i - 1][k] != ref[k]
                    for k in ("design_id", "garment_id", "images")
                )
            ):
                raise ValueError("Different input")
            scores = measure(
                choice["methods"],
                prior["program"],
                excess["program"],
                texts["program"][i - 1],
                draw["drawings"]["program"],
                grade,
                ref,
            )
            rows.append({"rank": i, "input": sig, "scores": scores})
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
