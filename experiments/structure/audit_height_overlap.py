"""Attribute paired differences to plans, instructions or failures after sealing."""

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

BASE = "draw_height_programs"
EXTRA = "draw_supervision"
ARMS = ("mean", "reverse", "regional")
CONTROLS = ("direct", "marginal", "shuffled")
METRICS = ("t2", "verified", "joint", "full_rule", "self_pass")


def checked(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Changed archive {path.name}")
    return json.loads(data)


def rows(root, study, digest):
    p = root / study
    receipt = checked(p / "all" / "done.json", digest)
    protocol = checked(p / "protocol.json", receipt["source"])
    for i in range(1, 501):
        name = f"case_{i:03d}.json"
        h = receipt["files"][name]
        r = checked(p / name, h)
        if r["source"] != receipt["source"] or r["rank"] != i:
            raise ValueError("Invalid source or order")
        yield r, h, protocol


def drawing(record, k):
    owner = record["owners"][k]
    if owner is None:
        return None
    z = record["entries"][owner]
    if z["drawing"]["status"] != "ok":
        return None
    return z


def category(original, control, k):
    a, b = drawing(original, "height"), drawing(control, k)
    if a is None or b is None:
        return "failure"
    if control is original:
        same = original["owners"]["height"] == control["owners"][k]
    else:
        same = b["previous"] == original["owners"]["height"]
    if not same:
        return "different_plan"
    if a["drawing"] != b["drawing"]:
        raise ValueError("Same actions gave different geometry")
    key = k + ("_mode" if k in ("direct", "marginal") else "_predicted")
    if a["rules"]["height_predicted"] != b["rules"][key]:
        return "different_command"
    if a["solutions"]["height_predicted"] != b["solutions"][key]:
        raise ValueError("Same commands gave different solutions")
    return "identical"


def update(counts, kind, scores, k):
    counts["n"] += 1
    if scores is None:
        return
    a = scores["height"]["predicted"]
    b = scores[k]["mode" if k in ("direct", "marginal") else "predicted"]
    if kind == "identical" and a != b:
        raise ValueError("Identical inputs gave different scores")
    if kind == "different_command" and scores["height"]["raw"] != scores[k]["raw"]:
        raise ValueError("Raw scores changed")
    for m in METRICS:
        counts[m + "_gain"] += int(a[m] > b[m])
        counts[m + "_loss"] += int(a[m] < b[m])


def audit(root, base, extra=None, grade=None):
    sources = [rows(root, BASE, base)]
    arms = CONTROLS if extra else ARMS
    expected = {BASE: base}
    if extra:
        sources.append(rows(root, EXTRA, extra))
        expected[EXTRA] = extra
    if grade:
        sources.append(
            rows(root, "grade_supervision" if extra else "grade_height_programs", grade)
        )
    out = {
        (k, d): Counter(n=0)
        for k in arms
        for d in ("identical", "different_command", "different_plan", "failure")
    }
    for group in zip(*sources, strict=True):
        original, h, _ = group[0]
        control = original
        if extra:
            control, _, tag = group[1]
            if control["input"][BASE] != h or tag["archives"][BASE] != base:
                raise ValueError("Different reference drawing")
        scores = None
        if grade:
            r, _, tag = group[-1]
            for j, (name, value) in enumerate(expected.items()):
                if tag["archives"][name] != value or r["input"][name] != group[j][1]:
                    raise ValueError("Different graded drawings")
            scores = r["scores"]
        for k in arms:
            kind = category(original, control, k)
            update(out[k, kind], kind, scores, k)
    fields = ["control", "comparison", "n"]
    if grade:
        fields.extend(m + "_" + d for m in METRICS for d in ("gain", "loss"))
    writer = csv.DictWriter(
        sys.stdout, fieldnames=fields, restval=0, lineterminator="\n"
    )
    writer.writeheader()
    for (k, d), c in out.items():
        writer.writerow({"control": k, "comparison": d, **c})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("base")
    ap.add_argument("--extra")
    ap.add_argument("--grade")
    audit(**vars(ap.parse_args()))
