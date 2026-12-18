"""Reassemble cached grades and separate construction from projection policy."""

import argparse
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_combined_contacts import COMBINED, FORM, GRADE, PRED, SPEC
from grade_contact_contours import LOCK
from predict_stitch_program import digest
from summarize_contact_contours import METRICS, MODES, resolve, tables
from summarize_contact_swap import RULES, paired, score, verify

FINAL = "c3ce493560338bc1658e359a4f70927ddc1a249e6e5dd75dac66e976c8d6c984"


def merge(old, new):
    z = {"owners": new["owners"]}
    for key in ("scores", "motion", "audit"):
        z[key] = {
            **new[key],
            **{"prior_" + k: v for k, v in old[key].items() if k != "free"},
        }
        if "free" in old[key]:
            z[key]["free"] = old[key]["free"]
        required = set(new["owners"].values()) - {"free"}
        if not required <= z[key].keys():
            raise ValueError("Missing reused grade")
    return z


def factorial(r, k, c, rule):
    if c == "free":
        return score(r, "free", rule)
    z = r[k]
    owner = z["owners"][c]
    if owner == "free":
        return score(r, "free", rule)
    return z["scores"][owner][rule]


def fold(rows):
    counts = []
    for name, seq in [
        ("all", rows),
        ("edited", [r for r in rows if r["new"]["audit"]]),
        ("unchanged", [r for r in rows if not r["new"]["audit"]]),
    ]:
        for stage in ("crossing", "new"):
            for c in ("free", *MODES):
                for rule in RULES:
                    values = [factorial(r, stage, c, rule) for r in seq]
                    counts.append(
                        {
                            "group": name,
                            "stage": stage,
                            "construction": c,
                            "projection": rule,
                            "n": len(seq),
                            **{
                                k: sum(x[k] for x in values)
                                for k in (
                                    "t2",
                                    "complete",
                                    "verified",
                                    "joint",
                                    "full_rule",
                                    "t1_fail",
                                )
                            },
                        }
                    )
    return counts


def compare(r, stage, m, c, k):
    a, b = (r["new"], r["crossing"]) if stage == "both" else (r[stage], r[stage])
    x, y = (m, c) if stage == "both" else ("procedure", "length")
    first = factorial({**r, "t": a}, "t", m, x)
    second = factorial({**r, "t": b}, "t", c, y)
    return (first[k] - second[k]) / (1e6 if k.endswith("_ppm") else 1)


def summarize(rows):
    result = {
        k.replace("contour_edit", "combined_edit"): v for k, v in tables(rows).items()
    }
    keys = [("both", "emitted", "emitted", k) for k in METRICS]
    keys.extend(
        (stage, m, m, k)
        for stage in ("crossing", "new")
        for m in MODES
        for k in METRICS
    )
    dif = paired(rows, keys, compare)
    for r in dif:
        if r["source"] == "both":
            r.update(method="program", baseline="crossing")
        else:
            r.update(
                source=r["source"] + "_" + r["method"],
                method="procedure",
                baseline="length",
            )
    result["combined_edit_pairs.csv"].extend(dif)
    v = {
        k: sum(
            resolve(r, "program")[k]
            - resolve({**r, "new": r["crossing"]}, "program")[k]
            for r in rows
        )
        for k in METRICS
    }
    win = (
        min(v["verified"], v["joint"]) > 0
        and v["t1_fail"] <= 0
        and min(v["iou_ppm"], v["f1_ppm"]) >= -5000 * len(rows)
    )
    result["combined_edit_decision.csv"].append(
        {
            "control": "crossing",
            **{
                k: round(x / len(rows)) if k.endswith("_ppm") else x
                for k, x in v.items()
            },
            "pass": int(win),
        }
    )
    result["combined_edit_factorial.csv"] = fold(rows)
    return result


def run(root, lookup, published):
    if not root.resolve().is_relative_to((Path.home() / "sim_outputs").resolve()):
        raise ValueError("Private directory")
    rows = verify(root, lookup)
    sources = [
        ("contact_contours", "form_contact_contours", FORM),
        ("contact_contours_grade", "grade_contact_contours", GRADE),
        ("combined_contacts", "form_combined_contacts", COMBINED),
        ("combined_grade", "grade_combined_contacts", FINAL),
        ("contact_grade", "grade_contact_swap", LOCK),
    ]
    files = []
    for k, code, h in sources:
        path = root / k
        meta, f = inputs(path, "all", code)
        if (
            digest(path / "all/done.json") != h
            or (h in (COMBINED, FINAL) and meta["plan"] != digest(SPEC))
            or (h == FINAL and meta["sources"] != [PRED, FORM, GRADE, COMBINED])
        ):
            raise ValueError("Source drift")
        files.append(f)
    for r in rows:
        i = r["rank"]
        name = f"case_{i:03d}.json"
        a, b, c, d = [
            checked(root / k, f, i)
            for (k, _, _), f in zip(sources[:4], files[:4], strict=True)
        ]
        fa, fb, fc, _, fo = [f[name] for f in files]
        if (
            a["input"] != r["input"][:2]
            or b["input"] != [*r["input"][:2], fo, fa]
            or c["input"] != [*r["input"][:2], fa]
            or d["input"] != [r["input"][0], fa, fb, fc]
            or a["owners"] != b["owners"]
            or c["owners"] != d["owners"]
        ):
            raise ValueError("Unpaired scores")
        r["crossing"] = b
        r["new"] = merge(b, d)
        for m in MODES:
            owner = d["owners"][m]
            if owner != "free":
                v = r["new"]["scores"][owner]["emitted"]
                bad = sum(
                    x.get("final", 0)
                    for x in r["new"]["audit"][owner]["mixed"].values()
                )
                if (v["ok"] or v["no_match"]) and v["own_bad"] != bad:
                    raise ValueError("Inconsistent mixed outcome")
    out = root / "combined_edit_summary"
    if not published:
        out.mkdir(exist_ok=True)
    for k, v in summarize(rows).items():
        data = render(v)
        path = out / k
        if not published and not path.exists():
            with path.open("xb") as f:
                f.write(data)
        if path.read_bytes() != data or (
            published and (Path("reports") / k).read_bytes() != data
        ):
            raise ValueError("Changed table")
        print(k, digest(path))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("lookup", type=Path)
    ap.add_argument("--published", action="store_true")
    run(**vars(ap.parse_args()))
