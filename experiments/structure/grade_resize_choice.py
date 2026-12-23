"""Test choices on independent fixed-address grades after sealing predictions."""

import argparse
from fractions import Fraction
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json

from experiments.structure import evaluate_walk as base
from experiments.structure import predict_resize_choice as src

orig = src.src.src
prev = src.src.prev
SPEC = src.SPEC
STUDY = "grade_resize_choice"
EARLY = "462df1383d0aa7b6c34a63b4d60879021e60ea19270a1abdacf369a86651fa53"


def check_edit(row, old):
    scores = {k: {**v, "risk": Fraction(v["risk"])} for k, v in row["scores"].items()}
    if bool(row["zero"]) != (not scores):
        raise ValueError("Different eligibility")
    if scores and (
        set(scores) != set(src.OPTIONS) or src.decision(scores) != row["choices"]
    ):
        raise ValueError("Different choices")
    out = {}
    for k in src.OPTIONS:
        label = old[k]
        if scores:
            v = scores[k]
            if (v["motion"], v["cut"], int(v["bad"] > 0)) != (
                label["motion"],
                label["cut"],
                label["own_fail"],
            ):
                raise ValueError("Old solution drift")
            if v["cert"] != int(not v["cut"] and not v["risk"]):
                raise ValueError("Wrong certificate")
        cert = scores[k]["cert"] if scores else 0
        if cert and not label["ok"]:
            raise ValueError("False certificate")
        if row["zero"] != label["zero"]:
            raise ValueError("Availability drift")
        out[k] = {
            "ok": label["ok"],
            "motion": label["motion"],
            "cut": label["cut"],
            "cert": cert,
            "zero": row["zero"],
        }
    return {"solutions": out, "choices": row["choices"]}


def select(e, reader, m):
    b = e["choices"][reader][m]
    return {**e["solutions"][reader if b else "equal"], "picked": b}


def summary(seq, reader, m, n):
    data = [select(e, reader, m) for r in seq for e in r["edits"]]
    pairs = [
        (e["solutions"]["equal"], e["solutions"][reader])
        for r in seq
        for e in r["edits"]
    ]

    def mean(k, f):
        return round(
            f
            * np.mean(
                [np.mean([select(e, reader, m)[k] for e in r["edits"]]) for r in seq]
            )
        )

    z = {
        "source": reader,
        "method": m,
        "inputs": n,
        "parents": len(seq),
        "attempts": len(data),
        **{k: sum(x[k] for x in data) for k in ("ok", "zero", "cut", "cert")},
        "picked": sum(x["picked"] for x in data if not x["zero"]),
        "ok_ppm": mean("ok", 1e6),
        "motion_um": mean("motion", 1),
    }
    for tag, p in (("guard", 0), ("reader", 1)):
        idx = [i for i, t in enumerate(pairs) if t[p]["ok"] > t[1 - p]["ok"]]
        z[tag + "_only"] = len(idx)
        z[tag + "_won"] = sum(data[i]["ok"] for i in idx)
        z[tag + "_cert"] = sum(pairs[i][p]["cert"] for i in idx)
    z["both"] = sum(a["ok"] and b["ok"] for a, b in pairs)
    z["neither"] = sum(not (a["ok"] or b["ok"]) for a, b in pairs)
    if z["ok"] != z["both"] + z["reader_won"] + z["guard_won"]:
        raise ValueError("Unpaired edit")
    return z


def contrasts(seq, reader, c, m):
    stats = []
    for r in seq:
        v = [
            {"a": select(e, reader, "protected"), "b": select(e, c, m)}
            for e in r["edits"]
        ]
        stats.append(prev.compare(v, "a", "b"))
    rows = []
    for t in ("rank", "graph"):
        labels = [r[t] for r in seq]
        effects = {}
        for k, unit in (("ok", 1e6), ("shared", 1), ("motion", 1)):
            h = prev.bootstrap(
                [v[k] * unit if v[k] is not None else None for v in stats], labels
            )
            effects.update(
                {
                    k + suffix: num
                    for suffix, num in zip(("", "_lo", "_hi"), h, strict=True)
                }
            )
        rows.append(
            {
                "source": reader,
                "method": "protected",
                "other": c,
                "control": m,
                "grouping": t,
                "groups": len(set(labels)),
                **{k: sum(v[k] for v in stats) for k in ("gain", "loss", "common")},
                "shared_parents": sum(v["common"] is not None for v in stats),
                **effects,
            }
        )
    return rows


def tables(rows):
    seq = [r for r in rows if r["edits"]]
    scores = []
    pairs = []
    for k in src.READERS:
        for m in src.alg.RULES:
            scores.append(summary(seq, k, m, len(rows)))
            if m != "protected":
                pairs.extend(contrasts(seq, k, k, m))
    pairs.extend(contrasts(seq, "emitted", "lookup", "protected"))
    return {"resize_choice.csv": scores, "resize_choice_pairs.csv": pairs}


def validate(reports):
    data = {(r["source"], r["method"]): r for r in reports["resize_choice.csv"]}
    for k, n in (("emitted", 718), ("lookup", 705)):
        z = data[k, "reader"]
        if (
            z["inputs"],
            z["parents"],
            z["attempts"],
            z["zero"],
            z["ok"],
            data[k, "guard"]["ok"],
        ) != (500, 58, 888, 20, n, 728):
            raise ValueError("Original totals changed")
    z = data["emitted", "protected"]
    if (z["guard_only"], z["reader_only"], z["both"]) != (30, 20, 698):
        raise ValueError("Original disagreement drift")


PRED = "e6a6d16d53a17c3284c18a29d730f8b86fd92ff316aee679e63c51ed4afcfd83"


def run(root, published):
    private(root)
    mask = src.src.membership(root)
    archives = []
    for d, h in ((root / src.STUDY, PRED), (root / "grade_resize_parents", EARLY)):
        archives.append((d, orig.bind(d, h)))
    if read(root / src.STUDY / "protocol.json")["spec"] != digest(SPEC):
        raise ValueError("Changed protocol")
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "prediction": PRED,
        "earlier": EARLY,
        "evaluation": digest(Path(prev.__file__)),
        "src": digest(Path(src.__file__)),
        "engine": digest(Path(src.alg.__file__)),
    }
    if not published:
        record_json(out / "protocol.json", stamp)
    if read(out / "protocol.json") != stamp:
        raise ValueError("Protocol changed")
    pilot = [i for i, v in mask.items() if "raw" in v][:8]
    for part, ids in (("first", pilot), ("all", range(1, 501))):
        if published:
            base.check(out, part)
        if part == "all":
            base.check(out, "first")
        files = {}
        rows = []
        for i in ids:
            f = out / f"case_{i:03d}.json"
            raw, early = [checked(d, ff, i) for d, ff in archives]
            if bool(raw["edits"]) != ("raw" in mask[i]) or set(
                early["by_parent"]
            ) != set(mask[i]):
                raise ValueError("Different pool")
            old = early["by_parent"].get("raw", {}).get("outcomes", [])
            edits = [check_edit(r, b) for r, b in zip(raw["edits"], old, strict=True)]
            obj = {
                "rank": i,
                "source": digest(out / "protocol.json"),
                "graph": early["graph"],
                "edits": edits,
            }
            if not published and (part == "first" or i not in pilot):
                record_json(f, obj)
            if read(f) != obj:
                raise ValueError("Different result")
            files[f.name] = digest(f)
            rows.append(obj)
        reports = tables(rows) if part == "all" else {}
        if reports:
            validate(reports)
        if not published:
            finish(out, part, files, reports)
        base.check(out, part)
        for name, t in reports.items():
            if render(t) != (out / part / name).read_bytes() or (
                published and render(t) != Path("reports", name).read_bytes()
            ):
                raise ValueError("Stale table")
        print(part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
