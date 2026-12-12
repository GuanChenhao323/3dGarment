"""Topology sign sensitivity for independent address counts under crossed supervision."""

import argparse
import json
from collections import Counter
from pathlib import Path

from audit_bounded_gathers import sign_flip
from cross_gather_supervision import PAIRS
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from stitch_topology import contour_key, structure
from summarize_visual_mates import write

COMPARE = (
    *PAIRS,
    ("median_count", "measured"),
    ("median_count", "equal_count"),
    ("measured", "equal_count"),
)


def sensitivity(weights):
    if not weights:
        raise ValueError("Empty topology list")
    net = sum(weights)
    largest = max(weights, key=abs)
    mag = sum(abs(x) for x in weights)
    return {
        "net": net,
        "clusters": len(weights),
        "positive": sum(x > 0 for x in weights),
        "negative": sum(x < 0 for x in weights),
        "max_gain": max(0, max(weights)),
        "max_loss": min(0, min(weights)),
        "drop_max_gain": net - max(0, max(weights)),
        "share_ppm": round(1e6 * abs(largest) / mag) if mag else 0,
        "p_ppm": round(1e6 * sign_flip(weights)),
    }


def summarize(rows):
    out = []
    for a, b in COMPARE:
        for k in ("all", "ordinary", "mode", "other"):
            weights = Counter()
            matched = 0
            for r in rows:
                keep = {
                    i for i, label in enumerate(r["labels"]) if k == "all" or label == k
                }
                matched += len(keep)
                weights[r["cluster"]] += len(keep & set(r["bad"][b])) - len(
                    keep & set(r["bad"][a])
                )
            out.append(
                dict(
                    method=a,
                    control=b,
                    kind=k,
                    n=len(rows),
                    matched=matched,
                    **sensitivity(list(weights.values())),
                )
            )
    return out


def run(paired_dir, refs, pred, diag, mixed, out, first):
    from score_coupled_images import cohort

    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    part = "first" if first else "all"
    dp = diag / part / "done.json"
    mp = mixed / part / "done.json"
    d, c = read(dp), read(mp)
    if (
        c["prior"] != digest(dp)
        or d["source"] != digest(diag / "protocol.json")
        or c["source"] != digest(mixed / "protocol.json")
        or read(pred / "sealed.json")["paired"] != digest(paired_dir / "paired.json")
        or read(diag / "protocol.json")["source"]
        != read(mixed / "protocol.json")["prior"]
    ):
        raise ValueError("Unpaired scores")
    cases = cohort(paired_dir, refs)
    rows = []
    for i in range(8 if first else 500):
        name = f"case_{i + 1:03d}.json"
        r, z = read(diag / name), read(mixed / name)
        if (
            d["files"][name] != digest(diag / name)
            or c["files"][name] != digest(mixed / name)
            or d["files"][name] != z["prior"]
            or r["source"] != d["source"]
            or z["source"] != c["source"]
            or not r["rank"] == z["rank"] == i + 1
            or set(r["bad"]) & set(z["bad"])
        ):
            raise ValueError("Stale outcome")
        r["bad"].update(z["bad"])
        for key, ids in r["bad"].items():
            if (
                len(set(ids)) != len(ids)
                or len(ids) != (z if key in z["bad"] else r)[key]["over"]
                or any(t < 0 or t >= len(r["labels"]) for t in ids)
            ):
                raise ValueError("Changed error count")
        r["cluster"] = contour_key(*structure(json.loads(cases[i]["geometry_text"])))
        rows.append(r)
    table = summarize(rows)
    if not first and (table[0]["matched"] != 8187 or table[0]["clusters"] != 325):
        raise ValueError("Different cohort")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "source": digest(mp),
            "paired": digest(paired_dir / "paired.json"),
            "refs": digest(refs),
            "helpers": signature(
                ("audit_bounded_gathers", "cross_gather_supervision", "stitch_topology")
            ),
            "summary": table,
        },
    )
    write(out / "summary.csv", table)
    print("complete", len(rows), table[0]["clusters"], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ["paired_dir", "refs", "pred", "diag", "mixed", "out"]:
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
