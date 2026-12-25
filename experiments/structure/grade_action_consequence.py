"""Evaluate four action costs on identical geometric and signed transfers."""

import argparse
from collections import Counter
from pathlib import Path

from cluster_plan_rules import cluster

from experiments.structure import donor_transition as prev
from experiments.structure import predict_action_consequence as pred

base = prev.base
old = prev.old
model = prev.model
STUDY = "grade_action_consequence"
ARMS = pred.fit.ARMS
ARCHIVE = "6eaac8db2c76ded87a09a5eb2e562d1fc49c07948cd916e69dd48b3abb10acdc"
ENDPOINTS = (
    "geometry",
    "signed",
    "amounts",
    "ease",
    "plain",
    "miss",
    "reverse",
    "correct",
)


def discordances(before, fallback, graded, rest, sig, seams, tr):
    failed = before["failed"]
    if failed == "tie":
        return {}
    entries = base.prev.grade.screen.reconstruct(rest[:4], sig[5:9])
    if seams != entries["predicted"]["drawing"]["geometry"]["stitches"]:
        raise ValueError("Different drawing")
    et = graded["proof"]["equal"]["initial"]
    _, _, bad, ops = base.cross.restore(
        entries[failed], tr if failed == "predicted" else et, fallback[failed]
    )
    indices = [j for j, (x, y, _) in enumerate(seams) if base.audit.pair(x, y) in bad]
    out = {}
    for j, entry in zip(indices, before["seams"], strict=True):
        x, y, _ = seams[j]
        wanted = base.target(ops[base.audit.pair(x, y)], x, y)
        if failed == "equal":
            if not wanted:
                raise ValueError("Not a required gather")
            out[j] = wanted
        elif entry["kind"] in ("extra_ease", "extra_plain"):
            if wanted:
                raise ValueError("Not an extra gather")
            out[j] = 0
    return out


def score(commands, truth, sites, mask):
    errors = Counter()
    for j, c in enumerate(commands):
        r = base.role(c)
        if j in truth:
            kind, t = truth[j]
            error = base.error(t, r)
            if error == "false":
                error = "ease" if kind == "ease" else "plain"
            errors[error] += 1
        elif r:
            errors["unmatched_gather"] += 1
        if j in sites:
            if sites[j]:
                errors["useful"] += int(r == sites[j])
            else:
                errors["removed"] += int(not r)
    signed = prev.cross.recover(mask, commands)
    return {
        **{
            k: errors[k]
            for k in (
                "plain",
                "ease",
                "correct",
                "miss",
                "reverse",
                "unmatched_gather",
                "removed",
                "useful",
            )
        },
        "geometry": int(errors["correct"] == len(commands) > 0),
        "signed": signed["sides"],
        "amounts": signed["amounts"],
    }


def evaluate(items, sig):
    current, transfer, donor, proposal = items[:4]
    before, fallback, mask, learned, graded, *rest = items[4:]
    if (
        transfer["input"] != sig[4:]
        or donor["input"][:1] != [sig[1]]
        or donor["input"][2] != sig[3]
        or current["input"] != [sig[3], sig[7]]
        or current["decisions"]["ce"] != learned["decisions"]["ce"]
        or current["decisions"] != pred.decisions(proposal, current["scores"])
    ):
        raise ValueError("Reader lineage")
    tr = rest[-1]["proof"]["separate"]["initial"]
    raw = rest[2]
    seams = raw["drawings"][raw["owners"]["joint"]]["entries"]["separate"]["drawing"][
        "geometry"
    ]["stitches"]
    if len(seams) != len(proposal["p"]):
        raise ValueError("Plan drift")
    ops = {base.audit.pair(*op[1:3]): op for op in tr["ops"]}
    truth = {}
    for j, (x, y, _) in enumerate(seams):
        op = ops.get(base.audit.pair(x, y))
        if op:
            truth[j] = (op[0], base.target(op, x, y))
    sites = discordances(before, fallback, graded, rest, sig[4:], seams, tr)
    graded = {
        k: score(current["decisions"][k], truth, sites, mask["target"]) for k in ARMS
    }
    v = graded["ce"]
    if any(v[k] != value for k, value in donor["success"]["cc"].items()):
        raise ValueError("CE outcome drift")
    if (
        v["plain"] != donor["false"]["seam_equal"]["ce"]
        or v["ease"] != donor["false"]["ease"]["ce"]
    ):
        raise ValueError("CE false gathers")
    if (
        any(
            v[k] != transfer["totals"]["ce_" + k]
            for k in ("correct", "miss", "reverse")
        )
        or len(truth) != transfer["totals"]["matched"]
    ):
        raise ValueError("Changed matches")
    return {
        **{k: mask[k] for k in ("separated", "unseen", "novel")},
        "key": donor["key"],
        "arms": graded,
        "matched": len(truth),
        "unmatched": len(seams) - len(truth),
        "extra": sum(not t for t in sites.values()),
        "useful_n": sum(bool(t) for t in sites.values()),
    }


def gate(totals):
    a = totals["local"]
    b = totals["ce"]
    z = {
        "ease": int(
            all(a["ease"] < v["ease"] for k, v in totals.items() if k != "local")
        ),
        "ce": int(all(a[k] >= b[k] for k in ("correct", "geometry", "amounts"))),
        "signed": int(all(a["signed"] >= v["signed"] for v in totals.values())),
        "useful": int(a["useful"] >= 63),
    }
    return {**z, "advance": int(all(z.values()))}


def tables(rows):
    scores = []
    pairs = []
    fields = [(k, m) for k in ARMS if k != "local" for m in ENDPOINTS]
    for g, n in (("all", 500), ("unseen", 111), ("novel", 42), ("separated", 296)):
        seq = [r for r in rows if g == "all" or r[g]]
        if len(seq) != n:
            raise ValueError("Subgroup drift")
        for k in ARMS:
            scores.append(
                {
                    "group": g,
                    "arm": k,
                    "n": n,
                    **{
                        f: sum(r[f] for r in seq)
                        for f in ("matched", "unmatched", "extra", "useful_n")
                    },
                    **{f: sum(r["arms"][k][f] for r in seq) for f in seq[0]["arms"][k]},
                }
            )
        diff = [
            [r["arms"]["local"][m] - r["arms"][k][m] for k, m in fields] for r in seq
        ]
        clusters = cluster([r["key"] for r in seq], diff)
        for (k, m), d, c in zip(fields, zip(*diff, strict=True), clusters, strict=True):
            pairs.append(
                {
                    "group": g,
                    "control": k,
                    "metric": m,
                    "higher": sum(v > 0 for v in d),
                    "lower": sum(v < 0 for v in d),
                    "net": sum(d),
                    "plans": c["groups"],
                    "delta_ppm": c["delta_ppm"],
                    "lo": c["lo_ppm"],
                    "hi": c["hi_ppm"],
                }
            )
    total = {v["arm"]: v for v in scores if v["group"] == "all"}
    if any(
        total["ce"][k] != v
        for k, v in {
            "matched": 10158,
            "unmatched": 3834,
            "removed": 16,
            "useful": 66,
            "extra": 73,
            "useful_n": 66,
        }.items()
    ):
        raise ValueError("S233 drift")
    return {
        "consequence_scores.csv": scores,
        "consequence_pairs.csv": pairs,
        "consequence_gate.csv": [gate(total)],
    }


def run(root, archive, published):
    old.private(root)
    tag = old.read(root / base.STUDY / "protocol.json")
    source = old.read(root / pred.STUDY / "protocol.json")
    if source["code"] != old.digest(Path(pred.__file__)) or source[
        "spec"
    ] != old.digest(pred.fit.SPEC):
        raise ValueError("Predictions changed")
    archives = {
        pred.STUDY: archive,
        base.STUDY: prev.ARCHIVES[base.STUDY],
        prev.STUDY: ARCHIVE,
        base.ce.src.STUDY: base.ce.ARCHIVE,
        **tag["archives"],
    }
    arc = [(root / k, old.bind(root / k, h)) for k, h in archives.items()]
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": source["spec"],
        "archives": archives,
        "modules": [
            old.digest(Path(m.__file__))
            for m in (
                prev,
                base,
                pred,
                prev.cross,
                base.cross,
                base.audit,
                base.prev.grade.screen,
                model,
                old,
            )
        ],
        "helpers": model.signature(
            ("cluster_plan_rules", "score_stitch_program", "free_boundary_lengths")
        ),
    }
    out = root / STUDY
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", stamp)
    if old.read(out / "protocol.json") != stamp:
        raise ValueError("Protocol changed")
    rows = []
    for i in range(1, 501):
        sig = [idx[f"case_{i:03d}.json"] for _, idx in arc]
        items = [old.checked(p, idx, i) for p, idx in arc]
        rows.append({"rank": i, "input": sig, **evaluate(items, sig)})
        if i == 8:
            model.save(out, "first", rows, published)
        if i % 100 == 0:
            print(i, flush=True)
    model.save(out, "all", rows, published, tables(rows))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("archive")
    cli.add_argument("--published", action="store_true")
    run(**vars(cli.parse_args()))
