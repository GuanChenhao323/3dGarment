"""Keep every originally complete assignment fixed through learned closure."""

import argparse
import json
from pathlib import Path

from audit_shared_endpoint_bound import NO, YES, classify
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_stitch_program import digest, read, record_json
from score_stitch_program import parse_output
from seam_disagreement import conflicts
from seam_fragments import signature

from sewable.gen.stitch_program import compact

LABELS = ("excluded", "compatible", "conflict", "unknown")
CAUSES = ("type", "direction", "amount")


def label(r):
    if r["both"]["status"] == "inherited":
        return "excluded"
    if r["both"]["status"] in YES:
        return "compatible"
    if r["both"]["status"] in NO and all(
        r[k]["status"] in YES for k in ("reference", "predicted")
    ):
        return "conflict"
    return "unknown"


def assess(d, g, r, b):
    entry = d["entry"]
    if entry["status"] != "ok" or not g["scores"]["fixed"]["complete"]:
        return {"skip": "rejected" if entry["status"] != "ok" else "incomplete"}
    anchor = g["proof"]["free"]["initial"]
    ops = anchor["ops"]
    req = r["results"]["free"]["proof"]["requests"]["original"]
    owner = entry["owners"]["learned"]
    new = g["proof"][owner]["initial"]
    out = {
        "same_reference": int(new == anchor),
        "same_assignment": int(new["correspondence"] == anchor["correspondence"]),
        "same_ops": int(new["ops"] == ops),
        "complete_after": g["scores"]["learned"]["complete"],
    }
    for stage, who in (("free", "free"), ("closed", owner)):
        obj = entry["drafts"][who]["geometry"]
        p, _, err = parse_output(compact(obj), "geometry")
        if (
            err
            or obj["stitches"] != entry["drafts"]["free"]["geometry"]["stitches"]
            or req != r["results"][stage]["proof"]["requests"]["original"]
        ):
            raise ValueError("Predictions changed")
        if stage == "free" or (out["complete_after"] and out["same_ops"]):
            z = b["data"][stage]
        else:
            a = classify(p, ops)
            h = classify(p, req)
            both = (
                {"status": "inherited"}
                if a["status"] in NO or h["status"] in NO
                else classify(p, ops + req)
            )
            z = {"reference": a, "predicted": h, "both": both}
        kind = label(z)
        issues = conflicts(p, ops, req)
        if issues and kind == "compatible":
            raise ValueError("Inconsistent with a measured witness")
        out[stage] = {"status": kind, "proof": z, "issues": issues}
    return out


def summarize(rows):
    complete = [x for x in rows if "skip" not in x]
    table = []
    pairs = []
    for support, seq in (
        ("all", rows),
        ("same_ops", [x for x in complete if x["same_ops"]]),
        ("changed_ops", [x for x in complete if not x["same_ops"]]),
    ):
        if not seq:
            continue
        keep = [x for x in seq if "skip" not in x]
        for stage in ("free", "closed"):
            active = [x[stage] for x in keep]
            z = {
                "support": support,
                "stage": stage,
                "n": len(seq),
                "complete": len(keep),
                "rejected": sum(r.get("skip") == "rejected" for r in seq),
                "incomplete": sum(r.get("skip") == "incomplete" for r in seq),
                "complete_after": sum(r["complete_after"] for r in keep),
                "same_assignment": sum(r["same_assignment"] for r in keep),
                "same_ops": sum(r["same_ops"] for r in keep),
            }
            z.update({k: sum(r["status"] == k for r in active) for k in LABELS})
            for m in ("reference", "predicted"):
                z[m + "_excluded"] = sum(r["proof"][m]["status"] in NO for r in active)
            subset = [r for r in active if r["status"] == "conflict"]
            z["pair_explained"] = sum(bool(r["issues"]) for r in subset)
            for k in CAUSES:
                z[k + "_designs"] = sum(
                    any(e["rule"] == k for e in r["issues"]) for r in subset
                )
                z[k + "_seams"] = sum(
                    e["rule"] == k for r in subset for e in r["issues"]
                )
            z["any_pair_issue"] = sum(bool(r["issues"]) for r in active)
            table.append(z)
        for a in LABELS:
            start = [x for x in keep if x["free"]["status"] == a]
            pairs.append(
                dict(
                    support=support,
                    stage=a,
                    n=len(start),
                    **{
                        k: sum(x["closed"]["status"] == k for x in start)
                        for k in LABELS
                    },
                )
            )
    return {"scores.csv": table, "pairs.csv": pairs}


def run(draw, grade, readout, archive, out, first):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    roots = (draw, grade, readout, archive)
    meta = [read(x / "protocol.json") for x in roots]
    seals = [read(x / "all/done.json") for x in roots]
    hashes = [digest(x / "all/done.json") for x in roots]
    for root, info, s in zip(roots, meta, seals, strict=True):
        if signature(info["helpers"]) != info["helpers"] or s["source"] != digest(
            root / "protocol.json"
        ):
            raise ValueError("Stale archive")
    if (
        meta[-1]["sources"][2:] != hashes[:3]
        or meta[2]["sources"] != hashes[:2]
        or meta[1]["source"] != hashes[0]
    ):
        raise ValueError("Wrong linkage")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "sources": hashes,
            "helpers": signature(
                (
                    "seam_disagreement",
                    "shared_endpoint_bound",
                    "audit_shared_endpoint_bound",
                    "shared_lengths",
                    "seam_reach",
                    "score_stitch_program",
                    "draw_port_stream",
                )
            ),
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else read(out / "first/done.json")
    files = {}
    data = []
    for i in range(113, 121 if first else 501):
        name = f"case_{i:03d}.json"
        f = f"generated_{i:03d}.json"
        b = read(archive / f)
        if (
            digest(archive / f) != seals[-1]["files"][f]
            or b["source"] != seals[-1]["source"]
            or b["rank"] != i
        ):
            raise ValueError("Stale diagnostic")
        d, g, r = [checked(roots[j], seals[j]["files"], i) for j in range(3)]
        if g["input"] != seals[0]["files"][name] or r["design"] != g["design"]:
            raise ValueError("Unpaired rows")
        if pilot and i <= 120:
            row = checked(out, pilot["files"], i)
        else:
            row = {"rank": i, "source": stamp, "result": assess(d, g, r, b)}
            record_json(out / name, json.loads(compact(row)))
        files[name] = digest(out / name)
        data.append(row["result"])
    finish(out, "first" if first else "all", files, summarize(data))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("draw", "grade", "readout", "archive", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
