"""Partition paired differences by the predicted role and the independent original match."""

import argparse
from collections import Counter
from pathlib import Path

from compare_visible_repairs import pair
from metric_policy_factorial import restrict
from predict_stitch_program import digest, read, record_json
from score_modal_gather import split
from summarize_visual_mates import write

from sewable.gen.stitch_program import expand


def role(t, pred):
    if pair(*t[1:3]) != pair(*pred[1:3]):
        raise ValueError("Different address")
    if pred[0] == "seam_equal":
        return "equal"
    if pred[0] != "gather":
        raise ValueError("Unexpected policy")
    if t[0] != "gather":
        return "false_gather"
    return "correct" if tuple(pred[1]) == tuple(t[1]) else "reverse"


def stats(ops, truth, reference):
    pred = {pair(*t[1:3]): t for t in ops}
    if len(pred) != len(ops):
        raise ValueError("Nonunique predictions")
    if split(truth) != reference["labels"]:
        raise ValueError("Wrong reference")
    counts = Counter()
    for i, t in enumerate(truth):
        tag = role(t, pred[pair(*t[1:3])])
        for k in ("median_count", "posterior"):
            a, b = [int(i in reference["bad"][m]) for m in (k, "equal_count")]
            if (
                tag == "equal"
                and t[0] != "gather"
                and not any(u[0] == "gather" for u in ops)
                and a != b
            ):
                raise ValueError("Different fallback")
            counts[k, t[0], tag, a, b] += 1
    return counts


def summarize(groups):
    total = Counter()
    for c in groups:
        total.update(c)
    out = []
    for k, t, x in sorted({key[:3] for key in total}):
        pp, pf, fp, ff = [
            total[k, t, x, i, j] for i, j in ((0, 0), (0, 1), (1, 0), (1, 1))
        ]
        out.append(
            {
                "method": k,
                "truth": t,
                "predicted": x,
                "matched": pp + pf + fp + ff,
                "previous": pf + ff,
                "over": fp + ff,
                "fixed": pf,
                "harmed": fp,
                "net": pf - fp,
            }
        )
    return out


def run(pred, rules, base, archive, draw, solutions, grade, out, first):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    part = "first" if first else "all"
    marker = grade / part / "done.json"
    proof = read(marker)
    cfg = read(grade / "protocol.json")
    seal = read(archive / "solve/all/done.json")
    lock = read(solutions / "done.json")
    if (
        proof["source"] != digest(grade / "protocol.json")
        or cfg["source"] != digest(solutions / "protocol.json")
        or cfg["archive"] != digest(archive / "solve/all/done.json")
        or seal["source"] != digest(archive / "protocol.json")
        or read(archive / "protocol.json")["baseline"] != digest(base / "protocol.json")
        or lock["source"] != cfg["source"]
        or read(solutions / "protocol.json")["source"] != digest(draw / "done.json")
        or read(draw / "done.json")["source"] != digest(draw / "protocol.json")
        or read(draw / "protocol.json")["source"] != digest(rules / "sealed.json")
        or read(rules / "sealed.json")["source"] != digest(pred / "sealed.json")
        or read(rules / "sealed.json")["rules"] != digest(rules / "rules.json")
        or read(pred / "sealed.json")["files"]["draw.json"]
        != digest(pred / "draw.json")
    ):
        raise ValueError("Different source")
    ds = read(pred / "draw.json")
    rs = read(rules / "rules.json")
    counts = []
    for i in range(8 if first else 500):
        name = f"case_{i+1:03d}.json"
        a, b, c = base / name, archive / "solve" / name, grade / name
        s = read(c)
        d, r = ds[i], rs[i]
        if (
            digest(c) != proof["files"][name]
            or digest(b) != seal["files"][name]
            or read(b)["source"][0] != digest(a)
            or s["pred"] != lock["files"][name]
            or not d["rank"] == s["rank"] == r["rank"] == i + 1
        ):
            raise ValueError("Changed case")
        if d["status"] == "ok":
            counts.append(
                stats(
                    expand(d["geometry"], restrict(r["program"])),
                    read(a)["paths"]["trace"]["oracle"],
                    s,
                )
            )
        elif s["labels"] or not s["median_count"]["generation_rejected"]:
            raise ValueError("Wrong rejection")
        else:
            counts.append(Counter())
    out.mkdir(parents=True, exist_ok=True)
    rows = summarize(counts)
    record_json(
        out / "protocol.json",
        {
            "source": digest(marker),
            "code": digest(Path(__file__)),
            "cases": [summarize([x]) for x in counts],
        },
    )
    write(out / "summary.csv", rows)
    print("complete", len(counts), len(rows), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("pred", "rules", "base", "archive", "draw", "solutions", "grade", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
