"""Attribute failed matched gathers to geometric bounds and directed prediction categories."""

import argparse
from collections import Counter
from pathlib import Path

from compare_visible_repairs import pair
from metric_policy_factorial import restrict
from minimum_seam_radius import isolated
from predict_stitch_program import digest, read, record_json
from score_modal_gather import split
from score_stitch_program import parse_output
from seam_fragments import signature
from summarize_visual_mates import write

from sewable.gen.stitch_program import compact, expand

STAGES = ("mobile", "blocked", "missed", "reverse", "correct")


def category(i, truth, pred, mobile, blocked):
    if pair(*truth[1:3]) != pair(*pred[1:3]) or truth[0] != "gather":
        raise ValueError("Different address")
    if i in mobile:
        return "mobile"
    if i in blocked:
        return "blocked"
    if pred[0] != "gather":
        return "missed"
    if tuple(pred[1]) != tuple(truth[1]):
        return "reverse"
    return "correct"


def audit(d, r, base, s):
    if len({v["rank"] for v in (d, r, base, s)}) != 1 or r["status"] != d["status"]:
        raise ValueError("Different inputs")
    if d["status"] != "ok":
        if s["labels"] or not s["program"]["generation_rejected"]:
            raise ValueError("Lost failure")
        return []
    ops = base["paths"]["trace"]["oracle"]
    if split(ops) != s["labels"]:
        raise ValueError("Different groups")
    g = d["geometry"]
    p = parse_output(compact(g), "geometry")[0]
    mobile, blocked = map(set, isolated(p, ops))
    rows = []
    for m in ("program", "measured"):
        pred = {pair(*t[1:3]): t for t in expand(g, restrict(r[m]))}
        bad, prior = (set(s["bad"][k]) for k in (m, "modal_" + m))
        if not mobile <= blocked <= bad & prior:
            raise ValueError("Bound contradicted by witness")
        for i, t in enumerate(ops):
            if t[0] != "gather":
                continue
            stage = category(i, t, pred[pair(*t[1:3])], mobile, blocked)
            rows.append((m, s["labels"][i], stage, int(i in bad), int(i in prior)))
    return rows


def summarize(records):
    c = Counter(t for group in records for t in group)
    out = []
    for m in ("program", "measured"):
        for k in ("mode", "other"):
            for a in STAGES:
                x, y, z, w = [
                    c[m, k, a, i, j] for i, j in ((0, 0), (0, 1), (1, 0), (1, 1))
                ]
                out.append(
                    {
                        "method": m,
                        "kind": k,
                        "stage": a,
                        "matched": x + y + z + w,
                        "over": z + w,
                        "previous": y + w,
                        "fixed": y,
                        "harmed": z,
                    }
                )
    if sum(v["matched"] for v in out) != sum(c.values()):
        raise ValueError("Uncounted seam")
    return out


def run(pred, rules, base, archive, modal, grade, out, first):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    seal = read(grade / "solve/all/done.json")
    old = read(archive / "solve/all/done.json")
    cfg = read(grade / "protocol.json")
    stamps = [digest(p / "protocol.json") for p in (archive, modal)]
    if (
        seal["source"] != digest(grade / "protocol.json")
        or old["source"] != stamps[0]
        or [cfg["stamps"][i] for i in (0, 3)] != stamps
        or read(archive / "protocol.json")["baseline"] != digest(base / "protocol.json")
        or read(modal / "protocol.json")["source"] != digest(rules / "sealed.json")
        or read(rules / "sealed.json")["rules"] != digest(rules / "rules.json")
        or read(rules / "sealed.json")["source"] != digest(pred / "sealed.json")
        or read(pred / "sealed.json")["files"]["draw.json"]
        != digest(pred / "draw.json")
    ):
        raise ValueError("Changed archives")
    ds = read(pred / "draw.json")
    rs = read(rules / "rules.json")
    if len(ds) != 500 or len(rs) != 500:
        raise ValueError("Changed cohort")
    out.mkdir(exist_ok=True, parents=True)
    records = []
    for i in range(8 if first else 500):
        name = f"case_{i+1:03d}.json"
        path = grade / "solve" / name
        prior = archive / "solve" / name
        row = read(path)
        if (
            row["rank"] != i + 1
            or seal["files"][name] != digest(path)
            or old["files"][name] != digest(prior)
            or row["source"][0] != old["files"][name]
            or read(prior)["source"][0] != digest(base / name)
        ):
            raise ValueError("Broken case seal")
        rec = audit(ds[i], rs[i], read(base / name), row)
        records.append(rec)
    table = summarize(records)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                ("minimum_seam_radius", "score_modal_gather", "metric_policy_factorial")
            ),
            "source": digest(grade / "solve/all/done.json"),
            "records": records,
        },
    )
    write(out / "summary.csv", table)
    print("complete", len(records), len(table), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("pred", "rules", "base", "archive", "modal", "grade", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
