"""Account for earlier matched-stitch outcomes retained or discarded by global guards."""

import argparse
import csv
from pathlib import Path

import numpy as np
from predict_stitch_program import digest, read, record_json
from summarize_visual_mates import interval

from experiments.structure import grade_panel_retention as prior

SPEC = Path("docs/retention-seams.md")
STUDY = "retention_seams"
ARCHIVES = {
    prior.STUDY: "4353f74f24671cb3aec34feab5292c141d4036065bafe60692e333968762d732",
    prior.src.STUDY: "d119a6e3231e90ccbd55866be056e912fc8ecbc1d0d22a058b10736aec27aada",
    prior.cross.prev.prev.STUDY: prior.cross.prev.PARENT,
}
base = prior.base


def analyze(seq, k, mode):
    r = h = lost = avoided = matched = 0
    cases = [0] * 4
    diff = []
    for row in seq:
        p = row[k]
        discard = p["choices"].get(mode, 0)
        a, b = p["repair"], p["harm"]
        matched += p["matched"]
        r += a
        h += b
        if discard:
            cases[int(a > 0) + 2 * int(b > 0)] += 1
            lost += a
            avoided += b
        diff.append((b - a) * discard)
    assert sum(diff) == avoided - lost
    return {
        "matched": matched,
        "kept": r - lost,
        "lost": lost,
        "remaining": h - avoided,
        "avoided": avoided,
        "net": r - lost - h + avoided,
        "change": avoided - lost,
        **dict(
            zip(("neither", "repair_only", "harm_only", "both"), cases, strict=True)
        ),
    }, diff


def tables(rows):
    if [r["rank"] for r in rows] != list(range(1, 501)):
        raise ValueError("Wrong population")
    with Path("reports/paired8_lookup_scores.csv").open(encoding="ascii") as f:
        ctrl = {r["method"]: r for r in csv.DictReader(f)}
    changes = []
    scores = []
    for k, p in prior.src.ARMS.items():
        ref = ctrl[k + "_" + p]
        for mode in ("projected", *prior.src.MODES):
            for tag in ("all", "complete", "incomplete"):
                sub = (
                    rows
                    if tag == "all"
                    else [
                        r
                        for r in rows
                        if not r[k]["rejected"]
                        and r[k]["complete"] == int(tag == "complete")
                    ]
                )
                t, z = analyze(sub, k, mode)
                if tag == "all":
                    if (
                        t["matched"],
                        t["kept"] + t["lost"],
                        t["remaining"] + t["avoided"],
                    ) != tuple(int(ref[m]) for m in ("matched", "repair", "harm")):
                        raise ValueError("Changed parent scores")
                    m, lo, hi = interval(np.array(z)[:, None])[0]
                    changes.append(
                        {
                            "arm": k,
                            "policy": mode,
                            "n": 500,
                            "total": t["change"],
                            "diff_ppm": int(m),
                            "lo": int(lo),
                            "hi": int(hi),
                        }
                    )
                scores.append(
                    {"arm": k, "policy": mode, "subset": tag, "n": len(sub), **t}
                )
    return {"retention_seams.csv": scores, "retention_changes.csv": changes}


def run(adr, root, published):
    base.private(root)
    dirs = [(root / k, prior.cross.prev.bind(root / k, h)) for k, h in ARCHIVES.items()]
    g = adr / "grade/generated"
    cmd, h = base.SOURCES["grade8"]
    if digest(g / "all/done.json") != h:
        raise ValueError("Changed grades")
    _, idx = base.inputs(g, "all", cmd)
    stamp = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "archives": ARCHIVES,
        "lookup": h,
        "table": digest(Path("reports/paired8_lookup_scores.csv")),
        "helpers": base.signature(("summarize_visual_mates", "grade_stitch_addresses")),
    }
    out = root / STUDY
    if not published:
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", stamp)
    if read(out / "protocol.json") != stamp:
        raise ValueError("Different analysis")
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            key = f"case_{i:03d}.json"
            sig = [f[key] for _, f in dirs]
            grade, blind, old = [base.archive(p, d, i) for p, d in dirs]
            ref = base.archive(g, idx, i)
            if not (
                grade["input"][0] == sig[1]
                and grade["input"][3] == sig[2]
                and old["input"]["grade8"] == idx[key]
                and ref["input"] == blind["input"] == old["input"]["draw8"]
            ):
                raise ValueError("Wrong design")
            row = {"rank": i, "input": sig}
            for arm, policy in prior.src.ARMS.items():
                x = grade[arm]
                s = ref["results"][arm + "_" + policy]
                use = x["use_raw"] if x else {}
                if (
                    bool(x) == bool(s["generation_rejected"])
                    or x
                    and any(use[k] != blind["arms"][arm][k] for k in prior.src.MODES)
                ):
                    raise ValueError("Different choice")
                row[arm] = {
                    "rejected": s["generation_rejected"],
                    "choices": use,
                    **{f: s[f] for f in ("matched", "complete", "repair", "harm")},
                }
            rows.append(row)
        prior.src.writer.save(
            out, part, rows, published, tables(rows) if n == 500 else None
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("adr", "root"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--published", action="store_true")
    run(**vars(cli.parse_args()))
