"""Decompose paired whole-drawing differences by initial coverage on frozen outputs."""

import argparse
import csv
from pathlib import Path

import numpy as np
from cluster_plan_rules import cluster
from predict_stitch_program import digest, read, record_json
from summarize_visual_mates import interval

from experiments.structure import grade_protection_transfer as transfer

grade = transfer.grade
base = transfer.base
SPEC = Path("docs/reader-coverage.md")
STUDY = "reader_coverage"
PROGRAM = "204b5fafda711875bf4c753c5310d23b01b912932c84da7413678b051b3399e5"
METRICS = ("t2", "strict", "verified", "joint", "iou", "f1")
BUCKETS = ("neither", "program", "geometry", "both")
ARMS = (
    "full_E",
    "full_P",
    "full_C",
    "full_G",
    "least_E",
    "least_P",
    "least_C",
    "least_G",
    "equal",
)
REPORTS = ("paired8_lookup_scores", "protect_scores", "transfer_protect_scores")


def score(record, complete):
    if record is None:
        if complete:
            raise ValueError("Rejected but complete")
        return [0.0] * len(METRICS)
    x = dict(zip(grade.FIELDS, record, strict=True))
    if not 0 <= x["joint"] <= x["verified"] <= x["t2"] * complete <= 1:
        raise ValueError("Invalid pass")
    return [x["t2"], x["t2"] * complete, x["verified"], x["joint"], x["iou"], x["f1"]]


def original(r):
    return [r[k] for k in METRICS[:4]] + [r[k + "_ppm"] / 1e6 for k in METRICS[4:]]


def extract(x, p, g):
    b = x["results"]
    rp, rg = b["program_procedure"], b["geometry_procedure"]
    for raw, protected in ((rp, p), (rg, g)):
        if bool(raw["generation_rejected"]) != (protected is None):
            raise ValueError("Different rejection")
    cp, cg = rp["complete"], rg["complete"]
    out = {
        "equal": original(b["geometry_equal"]),
        "full_E": original(b["program_emitted"]),
        "full_P": original(rp),
    }
    for k, v in (("E", "emitted"), ("P", "procedure")):
        out["least_" + k] = score(p[v]["least"] if p else None, cp)
    for k, v in (("C", "continued"), ("G", "procedure")):
        for mode in ("full", "least"):
            out[mode + "_" + k] = score(g[v][mode] if g else None, cg)
    if out["full_G"] != original(rg):
        raise ValueError("Changed lookup")
    return BUCKETS[cp + 2 * cg], out


def contrasts(z):
    v = {}
    for s in ("full", "least"):
        e, p, c, g = [z[s + "_" + a] for a in "EPCG"]
        ds = {
            "EP": e - p,
            "PG": p - g,
            "EG": e - g,
            "EC": e - c,
            "CG": c - g,
            "interaction": (e - p) - (c - g),
        }
        for left, right in (("EP", "PG"), ("EC", "CG")):
            if not np.allclose(ds[left] + ds[right], ds["EG"], atol=1e-12, rtol=0):
                raise ValueError("Path mismatch")
        for k, y in ds.items():
            v[s + "_" + k] = y
    v["least_E_full_G"] = z["least_E"] - z["full_G"]
    for mode in ("full", "least"):
        v[mode + "_E_equal"] = z[mode + "_E"] - z["equal"]
    return v


def decision(tag, z):
    e = z["least_E"]
    g = z["full_G"]
    missed = int(g[tag == "geometry", 2].sum())
    reverse = int(e[tag == "program", 2].sum())
    space = int((e[:, 2] - e[:, 3]).sum())
    return {
        "missed": missed,
        "reverse": reverse,
        "verified_only": space,
        "priority": int(missed > space),
    }


def check_scores(rows):
    data = {}
    for file in REPORTS:
        with Path("reports", file + ".csv").open(encoding="ascii") as f:
            for r in csv.DictReader(f):
                key = r["method"] if "method" in r else r["policy"] + "_" + r["primary"]
                data[file, key] = r
    keys = (
        "program_emitted",
        "program_procedure",
        "full_continued",
        "full_procedure",
        "least_emitted",
        "least_procedure",
        "least_continued",
        "least_procedure",
        "geometry_equal",
    )
    for line, key in zip(rows, keys, strict=True):
        slot = {
            "full_C": 2,
            "full_G": 2,
            "least_E": 1,
            "least_P": 1,
            "least_C": 2,
            "least_G": 2,
        }.get(line["arm"], 0)
        r = data[REPORTS[slot], key]
        if any(int(r[k]) != v for k, v in line.items() if k in r):
            raise ValueError("Control drift " + key)


def tables(rows):
    if [r["rank"] for r in rows] != list(range(1, 501)):
        raise ValueError("Changed cohort")
    tag = np.array([r["coverage"] for r in rows])
    if (
        set(tag) != set(BUCKETS)
        or sum(np.isin(tag, ["program", "both"])) != 126
        or sum(np.isin(tag, ["geometry", "both"])) != 141
    ):
        raise ValueError("Wrong coverage")
    z = {k: np.array([r["outputs"][k] for r in rows], dtype=float) for k in ARMS}
    totals = []

    def add(key, arm, idx):
        a = z[arm][idx]
        totals.append(
            {
                "support": key,
                "arm": arm,
                "n": len(a),
                **{
                    k: int(d.sum())
                    for k, d in zip(METRICS[:4], a[:, :4].T, strict=True)
                },
                "iou_ppm": round(a[:, 4].mean() * 1e6),
                "f1_ppm": round(a[:, 5].mean() * 1e6),
            }
        )

    for arm in ARMS:
        add("all", arm, tag != "")
    check_scores(totals)
    for k in BUCKETS:
        for arm in ARMS:
            add(k, arm, tag == k)
    contrasts_by_method = contrasts(z)
    x = np.hstack(list(contrasts_by_method.values()))
    pairs = []
    strata = []
    axes = [(k, m) for k in contrasts_by_method for m in METRICS]
    labels = [r["sewn"] for r in rows]
    if len(set(labels)) != 262:
        raise ValueError("Wrong partition")
    for (k, m), d, (avg, lo, hi), v in zip(
        axes, x.T, interval(x), cluster(labels, x), strict=True
    ):
        pairs.append(
            {
                "contrast": k,
                "metric": m,
                "n": len(d),
                "up": int((d > 1e-9).sum()),
                "down": int((d < -1e-9).sum()),
                "delta_ppm": int(avg),
                "lo": int(lo),
                "hi": int(hi),
                "group_lo": v["lo_ppm"],
                "group_hi": v["hi_ppm"],
            }
        )
        for key in BUCKETS:
            part = d[tag == key]
            strata.append(
                {
                    "contrast": k,
                    "metric": m,
                    "support": key,
                    "n": len(part),
                    "up": int((part > 1e-9).sum()),
                    "down": int((part < -1e-9).sum()),
                    "contribution_ppm": round(part.sum() * 1e6 / 500),
                }
            )
    return {
        "reader_totals.csv": totals,
        "reader_contrasts.csv": pairs,
        "reader_strata.csv": strata,
        "reader_priority.csv": [decision(tag, z)],
    }


def run(adr, root, published):
    base.private(root)
    studies = {
        grade.STUDY: PROGRAM,
        transfer.STUDY: digest(root / transfer.STUDY / "all/done.json"),
    }
    files = [
        (root / k, transfer.src.old.src.bind(root / k, h)) for k, h in studies.items()
    ]
    info = [read(path / "protocol.json") for path, _ in files]
    if (
        info[0]["sources"] != info[1]["sources"]
        or info[0]["refs"] != info[1]["refs"]
        or info[1]["code"] != digest(Path(transfer.__file__))
    ):
        raise ValueError("Mixed inputs")
    prior = adr / "grade/generated"
    script, h = base.SOURCES["grade8"]
    if h != info[0]["sources"]["grade8"] or digest(prior / "all/done.json") != h:
        raise ValueError("Changed reference")
    _, idx = base.inputs(prior, "all", script)
    stamp = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "archives": studies,
        "inputs": info[0]["sources"],
        "reports": [digest(Path("reports", name + ".csv")) for name in REPORTS],
        "helpers": base.signature(
            ("cluster_plan_rules", "summarize_visual_mates", "paired8_transfer")
        ),
    }
    out = root / STUDY
    if not published:
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", stamp)
    if read(out / "protocol.json") != stamp:
        raise ValueError("Protocol drift")
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            key = f"case_{i:03d}.json"
            x = base.archive(prior, idx, i)
            p, g = [base.archive(path, f, i) for path, f in files]
            if g["input"][2] != idx[key]:
                raise ValueError("Wrong grade")
            bucket, z = extract(x, p["result"], g["result"])
            rows.append(
                {
                    "rank": i,
                    "input": [idx[key], *[f[key] for _, f in files]],
                    "sewn": g["sewn"],
                    "coverage": bucket,
                    "outputs": z,
                }
            )
        transfer.src.old.writer.save(
            out, part, rows, published, tables(rows) if n == 500 else None
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("adr", "root"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--published", action="store_true")
    run(**vars(cli.parse_args()))
