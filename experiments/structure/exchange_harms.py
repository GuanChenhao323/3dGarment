"""Resolve fixed-address harms and repairs into reader and motion events."""

import argparse
from collections import defaultdict
from pathlib import Path

from predict_stitch_program import digest, read, record_json

from experiments.structure import grade_exchange_primary as prior

base = prior.base
model = prior.front
proj = model.proj
m = prior.m
pair = model.src.pair
SPEC = Path("docs/exchange-harms.md")
STUDY = "exchange_harms"
ARCHIVES = {
    model.STUDY: "e4f5e47c4ff9724cab158ee98d4da0b3aa2999b651344070c55ff1d8f957de13",
    prior.STUDY: "6502565800705983ccf5beb2ca58e82984e65689d46b1f53fbec39b6b2b3218b",
    prior.previous.STUDY: prior.SCORES,
    m.prev.STUDY: prior.g.CHECK,
}
ARMS = ("emitted", "procedure")
GROUPS = ("emitted", "procedure", "both")


def status(raw, a, b):
    changed = [x != raw for x in (a, b)]
    if not any(changed):
        return None
    return ("harm" if raw else "repair"), (
        "both" if all(changed) else ARMS[changed.index(True)]
    )


def signature(o):
    if o[0] == "seam_equal":
        return (o[0], *pair(*o[1:3]))
    return (o[0], tuple(o[1]), tuple(o[2]), o[3])


def correspondence(post, method):
    obj = post[method]
    if "owner" in obj:
        obj = post[obj["owner"]]
    return obj["correspondence"]


def rematch(k, choice, history, score, connected, partial):
    if not choice["changed"]:
        return correspondence(history["post"], k)
    if not choice["keep"]:
        return history["initial"]
    if k == "procedure":
        return correspondence(score["proof"], k)
    if choice["choice"]["source"] == "mixed":
        return correspondence(connected["proof"], k)
    if choice["choice"]["source"] != "minimum":
        raise ValueError("Missing correction")
    proof = partial["proof"]
    return correspondence(proof.get("minimum") or proof["component"], k)


def incident(p, ops):
    idx = defaultdict(set)
    scopes = []
    for j, o in enumerate(ops):
        scope = {(n, int(i)) for r in o[1:3] for n, i in proj.vertices(p, r)}
        scopes.append(scope)
        for v in scope:
            idx[v].add(j)
    return idx, scopes


def motion(j, scope, idx, moved, raw_bad):
    changed = scope & moved
    if not changed:
        raise ValueError("Transition without endpoint motion")
    neighbors = set().union(*(idx[k] for k in changed)) - {j}
    if j not in raw_bad and not all((idx[k] - {j}) & raw_bad for k in changed):
        raise ValueError("Unexpected active vertex")
    return int(bool(neighbors)), int(bool(neighbors & raw_bad))


def stable(a, b):
    if a["stitch"] != b["stitch"]:
        raise ValueError("Reordered pairs")
    return int(a["gt"] == b["gt"])


def analyze(text, item, history, ref, data):
    choices, scores, connected, partial = data
    if choices["methods"] is None:
        if (
            "invalid" not in item
            or scores["scores"]
            or connected["program"]
            or partial["program"]
        ):
            raise ValueError("Rejection changed")
        return None
    p = base.parse_output(text, "program")[0]
    gt, graph = base.reference(ref)
    links = history["proof"]["program"]
    before = links["initial"]
    refs = m.recover(p, gt, m.rule.expected(gt, graph), before)
    values = [m.evaluate(p, refs)]
    shapes = [p]
    after = []
    moves = []
    ops = []
    for k in ARMS:
        q, cmd = base.reconstruct(p, item["variants"], k)
        v = choices["methods"][k]
        z = proj.restore(p, q, {tuple(i) for i in v["keep"]})
        if bool(proj.travel(q, z)) != bool(v["changed"]):
            raise ValueError("Wrong coordinates")
        ops.append(cmd)
        shapes.append(z)
        moves.append(set(proj.travel(p, z)))
        after.append(
            rematch(
                k, v, links, scores["scores"], connected["program"], partial["program"]
            )
        )
        values.append(m.evaluate(z, refs))
        total = m.totals([m.changes(values[0][key], values[-1][key]) for key in refs])
        score = dict(zip(prior.g.FIELDS, scores["scores"][k], strict=True))
        if any(
            abs(total[l] - score[l]) > 1e-6
            for l in ("fixed", "broken", "saved", "repair", "harm")
        ):
            raise ValueError("Different transitions")
    index = {pair(s.a, s.b): j for j, s in enumerate(p.stitches)}
    if not all([pair(*o[1:3]) for o in seq] == sorted(index) for seq in ops):
        raise ValueError("Operands changed")
    idx, scopes = incident(p, ops[0])
    violations = [
        [set((proj.errors(z, seq) > 3).nonzero()[0].tolist()) for seq in ops]
        for z in shapes
    ]
    events = []
    for j, key in enumerate(sorted(index)):
        if key not in refs:
            continue
        passed = [x[key][0] <= 3 for x in values]
        event = status(*passed)
        if not event:
            continue
        mode, group = event
        r = refs[key]
        n = index[key]
        x = {
            "outcome": mode,
            "group": group,
            "id": j,
            "same": int(signature(ops[0][j]) == signature(ops[1][j])),
            "reference": r[0],
            "complete": int(len(refs) == len(p.stitches) == len(gt.stitches)),
        }
        for a, k in enumerate(ARMS):
            op = ops[a][j]
            shared, adjacent = (
                motion(j, scopes[j], idx, moves[a], violations[0][a])
                if passed[a + 1] != passed[0]
                else (0, 0)
            )
            x[k] = {
                "class": m.category(op, r),
                "kind": op[0],
                "shared": shared,
                "neighbor": adjacent,
                "stable": stable(before[n], after[a][n]),
                "raw": int(j not in violations[0][a]),
                "own": int(j not in violations[a + 1][a]),
                "other": int(j not in violations[2 - a][a]),
            }
        events.append(x)
    return {"matched": len(refs), "events": events}


def breakdown(entries, k):
    other = "procedure" if k == "emitted" else "emitted"
    out = defaultdict(int)
    for _, e in entries:
        a, b = e[k], e[other]
        out["same"] += e["same"]
        out["complete"] += e["complete"]
        for name in ("stable", "shared", "neighbor", "raw", "own"):
            out[name] += a[name]
        out["stable_both"] += a["stable"] * b["stable"]
        out["both_type"] += int(a["class"] == b["class"] == "type")
        out["primary_ok"] += int(a["class"] == "correct")
        out["aux_ok"] += int(b["class"] == "correct")
        out["alert"] += int(b["raw"] and not b["other"])
        out["valid_alert"] += int(
            b["raw"] and not b["other"] and b["class"] == "correct"
        )
    return {
        k: out[k]
        for k in (
            "same",
            "complete",
            "stable",
            "stable_both",
            "shared",
            "neighbor",
            "raw",
            "own",
            "both_type",
            "primary_ok",
            "aux_ok",
            "alert",
            "valid_alert",
        )
    }


def priority(s):
    for k in ("valid_alert", "both_type", "raw"):
        if 2 * s[k] > s["n"]:
            return k
    return "disagreement"


def tables(rows):
    if [r["rank"] for r in rows] != list(range(1, 501)) or sum(
        r["audit"] is None for r in rows
    ) != 32:
        raise ValueError("Population mismatch")
    if sum(r["audit"]["matched"] for r in rows if r["audit"]) != 7632:
        raise ValueError("Missing pairs")
    all_ = [(r["rank"], e) for r in rows if r["audit"] for e in r["audit"]["events"]]
    scores = []
    types = []
    gate = []
    for mode in ("harm", "repair"):
        counts = {}
        for group in GROUPS:
            sub = [
                (i, e) for i, e in all_ if e["outcome"] == mode and e["group"] == group
            ]
            counts[group] = len(sub)
            for k in ARMS if group == "both" else (group,):
                row = {
                    "outcome": mode,
                    "group": group,
                    "reader": k,
                    "n": len(sub),
                    "designs": len({i for i, _ in sub}),
                    **breakdown(sub, k),
                }
                scores.append(row)
                if group == "emitted" and mode == "harm":
                    gate.append({"n": row["n"], "priority": priority(row)})
            cells = defaultdict(list)
            for i, e in sub:
                cells[
                    e["reference"],
                    e["emitted"]["kind"],
                    e["procedure"]["kind"],
                    e["emitted"]["class"],
                    e["procedure"]["class"],
                ].append(i)
            for (ref, a, b, x, y), ids in sorted(cells.items()):
                types.append(
                    {
                        "outcome": mode,
                        "group": group,
                        "reference": ref,
                        "emitted": a,
                        "procedure": b,
                        "model_error": x,
                        "lookup_error": y,
                        "n": len(ids),
                        "designs": len(set(ids)),
                    }
                )
        if [counts[k] + counts["both"] for k in ARMS] != (
            [45, 30] if mode == "harm" else [311, 285]
        ):
            raise ValueError("Failed aggregation")
    return {
        "exchange_events.csv": scores,
        "exchange_event_types.csv": types,
        "exchange_priority.csv": gate,
    }


def run(val, adr, refs, root, published):
    base.private(root)
    arc = [(root / k, model.src.bind(root / k, h)) for k, h in ARCHIVES.items()]
    hashes, get, _, cases, texts, truth = base.load_sources(val, adr, refs)
    if read(root / prior.STUDY / "protocol.json")["sources"] != hashes:
        raise ValueError("Different inputs")
    stamp = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "archives": ARCHIVES,
        "refs": digest(refs),
        "sources": hashes,
        "dependencies": [
            digest(Path(y.__file__)) for y in (model, prior, proj, base, m, m.rule)
        ],
    }
    out = root / STUDY
    if not published:
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", stamp)
    if read(out / "protocol.json") != stamp:
        raise ValueError("Different protocol")
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            key = f"case_{i:03d}.json"
            sig = [idx[key] for _, idx in arc]
            data = [base.archive(p, idx, i) for p, idx in arc]
            a, b, c, _ = data
            draw, history, _ = get(i)
            ref = truth[i - 1]
            if (
                b["input"][:2] != [sig[0], sig[2]]
                or c["input"][0] != a["input"][0]
                or any(
                    cases[i - 1][k] != ref[k]
                    for k in ("design_id", "garment_id", "images")
                )
            ):
                raise ValueError("Different input")
            audit = analyze(
                texts["program"][i - 1], draw["drawings"]["program"], history, ref, data
            )
            rows.append({"rank": i, "input": sig, "audit": audit})
            if i % 50 == 0:
                print(i, flush=True)
        model.writer.save(
            out, part, rows, published, tables(rows) if n == 500 else None
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("val", "adr", "refs", "root"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--published", action="store_true")
    run(**vars(cli.parse_args()))
