"""Explain why the modal plan wins under a pairwise expected error criterion."""

import argparse
import math
from pathlib import Path

from check_plan_evidence import render
from predict_stitch_program import digest, read

from experiments.structure import grade_cover_count_marginals as grade

pred = grade.pred
store = pred.store.old
REPORT = Path("reports/cover_count_concentration.csv")


def summarize(rows):
    out = []
    for g in ("all", "unseen", "novel", "missing"):
        sub = [r for r in rows if g == "all" or r[0][g]]
        for cat in ("reject", "plan", "pairs", "diffuse"):
            z = [(r, h) for r, h, k in sub if k == cat]
            out.append(
                {
                    "group": g,
                    "category": cat,
                    "n": len(z),
                    "incidence": sum(r["scores"]["height"]["incidence"] for r, h in z),
                    "signed": sum(r["scores"]["height"]["oriented"] for r, h in z),
                    "changed": sum(r["scores"]["cover"]["changed"] for r, h in z),
                    "right_set": sum(h["roster"] for r, h in z),
                    "wrong_right_set": sum(
                        h["roster"] * (1 - h["incidence"]) for r, h in z
                    ),
                    "wrong_retained": sum(
                        r["parts"]["height"]["retained"].get("wrong", 0)
                        for r, h in z
                        if r["parts"]
                    ),
                    "wrong_retained_right_set": sum(
                        h["roster"] * r["parts"]["height"]["retained"].get("wrong", 0)
                        for r, h in z
                        if r["parts"]
                    ),
                }
            )
    return out


def run(root, receipt, full, published):
    store.private(root)
    path = root / grade.STUDY
    c = read(path / "protocol.json")
    if c["code"] != digest(Path(grade.__file__)):
        raise ValueError("Changed grade")
    arc = {
        k: store.bind(root / k, v)
        for k, v in {grade.STUDY: receipt, **c["archives"]}.items()
    }
    m = read(root / "regional_fit/all/done.json")
    search = pred.pred.dec.Search(list(map(tuple, m["keys"])), m["vocab"])
    rows = []
    for i in range(1, 501 if full else 9):
        records = {k: store.checked(root / k, v, i) for k, v in arc.items()}
        r = records[grade.STUDY]
        if any(r["input"][k] != arc[k][f"case_{i:03d}.json"] for k in c["archives"]):
            raise ValueError("Pairing changed")
        h = records[grade.previous.STUDY]["scores"]["height"]
        v = records[pred.pred.base.STUDY]["plans"]["height"]
        z = records[pred.STUDY]
        if r["rejected"]:
            kind = "reject"
        else:
            mode = math.exp(-r["log_mass"])
            probs = z["marginals"]["cover"]
            ids = search.offsets[:-1] + v["picks"]
            least = min(probs[search.codes[j]] for j in ids if not search.is_panel[j])
            if least + 1e-7 < mode:
                raise ValueError("Plan exceeds one of its own count marginals")
            kind = "plan" if mode > 0.5 else "pairs" if least > 0.5 else "diffuse"
            if kind != "diffuse" and r["scores"]["cover"]["changed"]:
                raise ValueError("An incumbent majority was changed")
        rows.append((r, h, kind))
    b = render(summarize(rows))
    if published and full and REPORT.read_bytes() != b:
        raise ValueError("Counts changed")
    print(b.decode("ascii"), end="")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("receipt")
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
