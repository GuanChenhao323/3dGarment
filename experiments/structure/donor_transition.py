"""Separate changes in gather exposure from changes in conditional direction."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from experiments.structure import grade_paired_roles as grade
from experiments.structure import role_transfer as base

old = base.old
model = base.model
cross = base.masks
STUDY = "donor_transition"
SPEC = Path("docs/donor-transition.md")
ARCHIVES = {
    base.STUDY: "4f2f030fcb171d6be36432af0d91acb5e59a6494d5d9e232fb9c83d6a7d6daa5",
    grade.STUDY: "1186a566fc60be9034cbd98f3ca4fb9f667c6efac9481b69a3b8e62d311013f1",
    base.ce.src.STUDY: base.ce.ARCHIVE,
    base.ce.STUDY: base.ARCHIVES[base.ce.STUDY],
    cross.STUDY: base.ARCHIVES[cross.STUDY],
}
ARMS = ("original", "ce")
READERS = ("oo", "oc", "co", "cc")
STATES = ("miss", "correct", "reverse")


def prefer(scores):
    if len(scores) != 3 or not all(np.isfinite(v) for v in scores):
        raise ValueError("Invalid role values")
    return 1 + int(scores[2] > scores[1])


def command(side, median):
    src = base.ce.src
    r = 1 / (1 - src.LOW - median[side - 1] * (src.HIGH - src.LOW) / (src.K - 1))
    return ["gather", side - 1, min(3.0, max(1.1, r))]


def predict(proposal, learned):
    heads = proposal["p"], learned["scores"]["ce"]
    n = len(proposal["median"])
    readers = {k: [] for k in READERS}
    donors = []
    for j in range(n):
        scores = [h[j] for h in heads]
        site = [max(range(3), key=lambda i: z[i]) != 0 for z in scores]
        sides = [prefer(z) for z in scores]
        donors.append((sides, [int(z[1] == z[2]) for z in scores]))
        for i, a in enumerate("oc"):
            for l, b in enumerate("oc"):
                readers[a + b].append(
                    command(sides[l], proposal["median"][j]) if site[i] else 0
                )
    if any(
        readers[k] != learned["decisions"][policy]
        for k, policy in zip(("oo", "cc"), ARMS, strict=True)
    ):
        raise ValueError("Changed decisions")
    return readers, donors


def direction(t, roles, donors, indices):
    totals = Counter()
    pairs = Counter()
    for j in indices:
        truth = t[j]
        if not truth:
            continue
        a, b = (base.error(truth, roles[k][j]) for k in ("oo", "cc"))
        pairs[a + "_" + b] += 1
        prefs, ties = donors[j]
        hits = [int(d == truth) for d in prefs]
        totals.update(
            {
                "n": 1,
                "original": hits[0],
                "ce": hits[1],
                "gain": int(hits[1] > hits[0]),
                "loss": int(hits[1] < hits[0]),
                "tie_o": ties[0],
                "tie_c": ties[1],
            }
        )
    return {
        **{a + "_" + b: pairs[a + "_" + b] for a in STATES for b in STATES},
        **{
            k: totals[k]
            for k in ("n", "original", "ce", "gain", "loss", "tie_o", "tie_c")
        },
    }


def nongathers(roles, kinds, name):
    out = Counter()
    for j, k in kinds.items():
        if k != name:
            continue
        before = bool(roles["oo"][j])
        after = bool(roles["cc"][j])
        out.update(
            {
                "n": 1,
                "original": int(before),
                "ce": int(after),
                "fixed": int(before and not after),
                "added": int(after and not before),
            }
        )
    return {k: out[k] for k in ("n", "original", "ce", "fixed", "added")}


def evaluate(items, sig):
    audit, prior, proposal, learned, mask, draw, typed = items
    if (
        audit["input"][2:4] != [sig[4], sig[3]]
        or audit["input"][7] != sig[5]
        or audit["input"][-1] != sig[6]
        or prior["input"][3:] != sig[2:5]
        or prior["input"][1] != sig[5]
        or learned["input"] != sig[2]
        or mask["input"][1:3] != [sig[2], sig[5]]
    ):
        raise ValueError("Wrong plan")
    item = draw["drawings"][draw["owners"]["joint"]]["entries"]["separate"]
    commands, donors = predict(proposal, learned)
    seams = item["drawing"]["geometry"]["stitches"]
    if commands["oo"] != item["rules"] or len(seams) != len(donors):
        raise ValueError("Wrong requests")
    roles = {k: [base.role(x) for x in v] for k, v in commands.items()}
    trace = typed["proof"]["separate"]["initial"]
    ops = {base.audit.pair(*o[1:3]): o for o in trace["ops"]}
    kinds = {}
    t = {}
    for j, ((x, y, _), link) in enumerate(
        zip(seams, trace["correspondence"], strict=True)
    ):
        op = ops.get(base.audit.pair(x, y))
        if bool(op) != (link["source"] == "gt_match"):
            raise ValueError("Missing reference")
        if op:
            t[j] = base.target(op, x, y)
            kinds[j] = op[0]
    totals = audit["totals"]
    if len(t) != totals["matched"] or len(donors) - len(t) != totals["unmatched"]:
        raise ValueError("Coverage changed")
    signed = {j: d + 1 for j, d, _, _ in mask["target"] or []}
    flows = {
        "geometry": direction(t, roles, donors, t),
        "signed": direction(signed, roles, donors, signed),
    }
    false = {k: nongathers(roles, kinds, k) for k in ("seam_equal", "ease")}
    success = {}
    for k in READERS:
        errors = Counter(base.error(r, roles[k][j]) for j, r in t.items())
        full = int(errors["correct"] == len(donors) > 0)
        score = cross.recover(mask["target"], commands[k])
        success[k] = {
            "geometry": full,
            "signed": score["sides"],
            "amounts": score["amounts"],
        }
        if k in ("oo", "cc"):
            p = "original" if k == "oo" else "ce"
            if (
                any(totals[p + "_" + e] != errors[e] for e in base.ERRORS)
                or totals[p + "_full"] != full
                or prior["scores"][p] != score
                or sum(v[p] for v in false.values()) != errors["false"]
            ):
                raise ValueError("Endpoint mismatch")
    return {
        "order": prior["order"],
        "incompatible": int(not prior["order"]),
        "unseen": prior["unseen"],
        "novel": prior["novel"],
        "key": prior["key"],
        "flows": flows,
        "success": success,
        "false": false,
        "unmatched": totals["unmatched"],
    }


def bootstrap(rows, key):
    by = defaultdict(lambda: [0, 0])
    for r in rows:
        s = r["flows"][key]
        v = by[r["key"]]
        v[0] += s["ce"] - s["original"]
        v[1] += s["n"]
    z = np.array(list(by.values()), dtype=float)
    counts = np.random.default_rng(1212).multinomial(
        len(z), np.full(len(z), 1 / len(z)), size=10000
    )
    sample = counts @ z
    if np.any(sample[:, 1] <= 0):
        raise ValueError("Empty reference bootstrap")
    lo, hi = np.quantile(sample[:, 0] / sample[:, 1], [0.025, 0.975])
    return {
        "map": key,
        "plans": len(z),
        "ppm": round(1e6 * z[:, 0].sum() / z[:, 1].sum()),
        "lo": round(1e6 * lo),
        "hi": round(1e6 * hi),
    }


def gate(t, d, intervals):
    m = t["miss_reverse"] - t["reverse_miss"]
    c = t["correct_reverse"] - t["reverse_correct"]
    if m + c != 17 or t["n"] != 1262:
        raise ValueError("S233 drift")
    switch = int(
        all(d["co"][k] >= d["cc"][k] + 5 for k in ("geometry", "signed"))
        and d["co"]["amounts"] >= d["cc"]["amounts"]
    )
    return {
        "miss_net": m,
        "correct_net": c,
        "expansion": int(2 * m > 17),
        "worse": int(all(r["hi"] < 0 for r in intervals)),
        "switch": switch,
    }


def tables(rows):
    flows = []
    false = []
    result = []
    stats = [bootstrap(rows, k) for k in ("geometry", "signed")]
    for g, n in (
        ("all", 500),
        ("order", 301),
        ("incompatible", 199),
        ("unseen", 111),
        ("novel", 42),
    ):
        seq = [r for r in rows if g == "all" or r[g]]
        if len(seq) != n:
            raise ValueError("Different population")

        def totals(key, sub, seq=seq):
            return {f: sum(r[key][sub][f] for r in seq) for f in seq[0][key][sub]}

        for k in ("geometry", "signed"):
            flows.append({"group": g, "map": k, "designs": n, **totals("flows", k)})
        for k in ("seam_equal", "ease"):
            false.append({"group": g, "kind": k, **totals("false", k)})
        for k in READERS:
            result.append(
                {
                    "group": g,
                    "reader": k,
                    "n": n,
                    "unmatched": sum(r["unmatched"] for r in seq),
                    **totals("success", k),
                }
            )
    return {
        "donor_transition_flows.csv": flows,
        "donor_transition_false.csv": false,
        "donor_transition_scores.csv": result,
        "donor_transition_intervals.csv": stats,
        "donor_transition_gate.csv": [
            gate(
                flows[0], {r["reader"]: r for r in result if r["group"] == "all"}, stats
            )
        ],
    }


def run(root, published):
    old.private(root)
    tag = old.read(root / base.STUDY / "protocol.json")
    if tag["code"] != old.digest(Path(base.__file__)):
        raise ValueError("Grade changed")
    archives = {
        **ARCHIVES,
        **{k: tag["archives"][k] for k in ("draw", "typed_construction_grade")},
    }
    arc = [(root / k, old.bind(root / k, h)) for k, h in archives.items()]
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": old.digest(SPEC),
        "archives": archives,
        "modules": [
            old.digest(Path(m.__file__))
            for m in (base, cross, grade, base.ce, base.ce.src, model, old, base.audit)
        ],
    }
    out = root / STUDY
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", stamp)
    if old.read(out / "protocol.json") != stamp:
        raise ValueError("Input mismatch")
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
    cli.add_argument("--published", action="store_true")
    run(**vars(cli.parse_args()))
