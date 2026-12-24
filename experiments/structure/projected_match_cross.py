"""Cross final drawings under frozen matched T2 transfers on S207 discordances."""

import argparse
from pathlib import Path

from experiments.structure import projected_fallback as prev
from sewable.check.seamline import seam_line_residual

audit = prev.audit
old = prev.old
model = prev.model
SPEC = Path("docs/projected-match-cross.md")
STUDY = "projected_match_cross"
SOURCE = "41534b338fcd1da877f2ef9022f789d30a3214e6d9890f7df3145b7023801449"
CATEGORIES = (
    "extra_plain",
    "extra_ease",
    "omitted",
    "reversed",
    "amount",
    "ease_flat",
    "agree",
)


def classify(rule, wanted):
    kind = wanted[0]
    if rule[0] == "seam_equal":
        return {"seam_equal": "agree", "ease": "ease_flat", "gather": "omitted"}[kind]
    if rule[0] != "gather":
        raise ValueError("Unexpected construction command")
    if kind != "gather":
        return {"ease": "extra_ease", "seam_equal": "extra_plain"}[kind]
    if tuple(rule[1]) != tuple(wanted[1]):
        return "reversed"
    return "amount" if abs(rule[3] - wanted[3]) > 1e-6 else "agree"


def self_ok(q, op):
    return int(
        seam_line_residual(
            op[0],
            q.edge(tuple(op[1])).length(),
            q.edge(tuple(op[2])).length(),
            op[3] if len(op) > 3 else None,
        )
        <= 3.0
    )


def restore(item, tr, summary):
    geom = item["drawing"]["geometry"]
    p = audit.parse_output(audit.compact(geom), "geometry")[0]
    g, matched = audit.recover(p, tr)
    q = audit.restore(p, **item["solution"]["step"])
    _, valid, seen = audit.recheck(q, g)
    bad = seen - valid
    wanted = {audit.pair(*op[1:3]): op for op in tr["ops"]}
    if (
        len(seen) != len(p.stitches)
        or set(wanted) != matched
        or len(bad & matched) != summary["matched_bad"]
        or len(bad - matched) != summary["fallback_bad"]
        or bool(bad) == bool(summary["t2"])
    ):
        raise ValueError("Changed T2 failures")
    return q, g, bad & matched, wanted


def crossing(graded, entries, typed, summary, failed):
    other = "equal" if failed == "predicted" else "predicted"
    t = typed["proof"]["separate"]["initial"]
    if "owner" in graded["proof"]["equal"]:
        raise ValueError("Discordant identical policies")
    traces = {"predicted": t, "equal": graded["proof"]["equal"]["initial"]}
    a, b = entries[failed], entries[other]
    seams = a["drawing"]["geometry"]["stitches"]
    if seams != b["drawing"]["geometry"]["stitches"]:
        raise ValueError("Different generated addresses")
    q, g, bad, ops = restore(a, traces[failed], summary[failed])
    r, _, _, _ = restore(b, traces[other], summary[other])
    if not bad:
        return []
    _, valid, seen = audit.recheck(r, g)
    if len(seen) != len(seams) or not bad <= seen:
        raise ValueError("Lost request")
    results = []
    for (x, y, _), code, u, v in zip(
        seams,
        a["rules"],
        traces[failed]["correspondence"],
        traces[other]["correspondence"],
        strict=True,
    ):
        key = audit.pair(x, y)
        if key not in bad:
            continue
        if code:
            if code[0] != "gather":
                raise ValueError("Unknown operation")
            donor = code[1]
            command = ["gather", (x, y)[donor], (x, y)[1 - donor], code[2]]
        else:
            command = ["seam_equal", x, y]
        different = int(u["gt"] != v.get("gt"))
        requires = int(key not in valid)
        if requires and not different:
            raise ValueError("Inconsistent assignment dependence")
        results.append(
            {
                "kind": classify(command, ops[key]),
                "changed": different,
                "needs": requires,
                "unmatched": int(v["source"] == "unmatched"),
                "self_ok": self_ok(q, command),
            }
        )
    if len(results) != len(bad):
        raise ValueError("Lost failure")
    return results


def summarize(seq, group, failed):
    active = [r["seams"] for r in seq if r["failed"] == failed]
    affected = [l for l in active if l]
    n = len(affected)
    counts = [sum(v["needs"] for v in s) for s in affected]
    row = {
        "group": group,
        "failed": failed,
        "losses": len(active),
        "affected": n,
        "none": counts.count(0),
        "some": sum(0 < k < len(s) for k, s in zip(counts, affected, strict=True)),
        "all": sum(k == len(s) for k, s in zip(counts, affected, strict=True)),
        "all_self": sum(all(v["self_ok"] for v in s) for s in affected),
    }
    seams = []
    for kind in ("total", *CATEGORIES):
        data = [v for l in affected for v in l if kind == "total" or v["kind"] == kind]
        seams.append(
            {
                "group": group,
                "failed": failed,
                "kind": kind,
                "n": len(data),
                **{
                    k: sum(v[k] for v in data)
                    for k in ("changed", "needs", "unmatched", "self_ok")
                },
                "needs_unmatched": sum(v["needs"] * v["unmatched"] for v in data),
                "needs_self": sum(v["needs"] * v["self_ok"] for v in data),
            }
        )
    return row, seams


def tables(rows):
    cases = []
    seams = []
    for group, seq in (("all", rows), ("same", [r for r in rows if r["same"]])):
        for arm in prev.ARMS:
            counts, detail = summarize(seq, group, arm)
            cases.append(counts)
            seams.extend(detail)
    if [(v["losses"], v["affected"]) for v in cases] != [
        (81, 42),
        (33, 33),
        (37, 14),
        (33, 33),
    ] or [r["n"] for r in seams if r["kind"] == "total"] != [116, 66, 41, 66]:
        raise ValueError("Prior decomposition drift")
    q = cases[0]
    first = int(q["some"] + q["all"] > 21)
    second = int(q["all_self"] > 21)
    decision = {
        "transfer": first,
        "command": second,
        "priority": "transfer" if first else "operation" if second else "execution",
    }
    return {
        "projected_cross_cases.csv": cases,
        "projected_cross_seams.csv": seams,
        "projected_cross_gate.csv": [decision],
    }


def run(root, published):
    old.private(root)
    parent = root / prev.STUDY
    idx = old.bind(parent, SOURCE)
    tag = old.read(parent / "protocol.json")
    if tag["code"] != old.digest(Path(prev.__file__)):
        raise ValueError("Original replay changed")
    arc = [(root / k, old.bind(root / k, v)) for k, v in tag["archives"].items()]
    out = root / STUDY
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": old.digest(SPEC),
        "parent": SOURCE,
        "helpers": [
            old.digest(Path(m.__file__))
            for m in (old, prev, model, audit, prev.grade.screen)
        ],
        "modules": model.signature(("score_stitch_program", "free_boundary_lengths")),
    }
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", stamp)
    if old.read(out / "protocol.json") != stamp:
        raise ValueError("Replay drift")
    rows = []
    reviewed = 0
    for i in range(1, 501):
        key = f"case_{i:03d}.json"
        z = old.checked(parent, idx, i)
        sig = [a[key] for _, a in arc]
        if sig != z["input"]:
            raise ValueError("Changed dependencies")
        failed = "tie"
        seams = []
        if z["predicted"]["t2"] != z["equal"]["t2"]:
            failed = "equal" if z["predicted"]["t2"] else "predicted"
            graded, *rest = [old.checked(p, a, i) for p, a in arc]
            entries = prev.grade.screen.reconstruct(rest[:4], sig[1:5])
            seams = crossing(graded, entries, rest[-1], z, failed)
            reviewed += 1
            if reviewed % 20 == 0:
                print("discordances", reviewed, flush=True)
        rows.append(
            {
                "rank": i,
                "input": idx[key],
                "same": z["same"],
                "failed": failed,
                "seams": seams,
            }
        )
        if i == 8:
            model.save(out, "first", rows, published)
    model.save(out, "all", rows, published, tables(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
