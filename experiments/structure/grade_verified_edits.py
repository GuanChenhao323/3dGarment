"""Score locked edits on complete signed parents, retaining the frozen edge map."""

import argparse
from collections import Counter
from pathlib import Path

import grade_locked_edges as check
import locked_edge_response as edit
import numpy as np
from compare_visible_repairs import pair
from score_rule_recovery import agreement, expected
from score_stitch_program import reference
from solve_local_seam_graph import residual, vertices
from summarize_visual_mates import interval

from experiments.structure import audit_novel_counts as old
from experiments.structure import draw_novel_counts as model
from experiments.structure import draw_verified_edits as src
from sewable.gen.stitch_program import compact

SPEC = src.SPEC
STUDY = "grade_verified_edits"
ARCHIVES = {
    src.STUDY: "e09881a440dc71018c4c927ff538aedc041e1ddef86920e9581b6c7109974fec",
    **src.ARCHIVES,
    "typed_construction_grade": model.BASE,
}
READERS = (*src.READERS, "reference")
ERRORS = ("correct", "type", "side", "amount")
ARMS = ("keep", "soft")


def classify(a):
    for test, miss in zip(("kind", "side", "three"), ERRORS[1:], strict=True):
        if not a.get(test):
            return miss
    return "correct"


def recover(truth, stitches, links, ops):
    result = {}
    for i, (s, t, o) in enumerate(zip(stitches, links, ops, strict=True)):
        a, b = s[:2]
        ga, gb = t["gt"]
        kind, donor, value, length = truth[pair(ga, gb)]
        if (
            t["stitch"] != i
            or t["source"] != "gt_match"
            or kind != t["type"]
            or donor not in (tuple(ga), tuple(gb))
        ):
            raise ValueError("Unverified target")
        if tuple(gb) == donor:
            a, b = b, a
        key = pair(a, b)
        if key in result or key != pair(*o[1:3]):
            raise ValueError("Wrong edge pair")
        error = classify(agreement(kind, value, length, o, tuple(a)))
        op = [kind, a, b] + ([] if kind == "seam_equal" else [value])
        result[key] = (op, error)
    if len(result) != len(truth):
        raise ValueError("Incomplete transfer")
    return result


def assess(p, key, j, z, oracle, fixed, memo):
    a, b = key if j < 2 else key[::-1]
    d = edit.STEP[j % 2]
    ctrl = edit.edit(p, fixed, a, b, d, {"reference": oracle[key]})
    if z["status"] != ctrl["status"] or any(
        z.get("results", {}).get(k) != ctrl.get("results", {}).get(k)
        for k in ("hold", "equal", "ratio")
    ):
        raise ValueError("Different edit")
    if z["status"] != "hit":
        return {
            k: {**dict.fromkeys(check.FIELDS, 0), "blocked": 1} for k in READERS
        }, None
    base = z["results"]
    if set(base) != set(src.READERS):
        raise ValueError("Missing reader")
    held = base["hold"]["moves"]
    extra = ctrl["results"]["reference"]
    seen = {}
    result = {}
    for k, r in {**base, "reference": extra}.items():
        if r["status"] == "degenerate":
            result[k] = {**dict.fromkeys(check.FIELDS, 0), "blocked": 1}
            continue
        moves = r["moves"]
        if [m for m in moves if tuple(m[:2]) in vertices(p, a)] != held:
            raise ValueError("Pin moved")
        code = compact(moves)
        if code not in seen:
            q = check.restore(p, a, b, d, moves, fixed)
            seen[code] = (
                q.edge(b).length(),
                check.measure(q, key, oracle, set(oracle), memo),
            )
        length, score = seen[code]
        if r["status"] == "hit" and abs(length - r["target"]) > 0.001:
            raise ValueError("Wrong response")
        result[k] = {"blocked": 0, "limited": int(r["status"] != "hit"), **score}
    return result, extra


def evaluate(items, sig, ref):
    draw, grades, new, _, _, control = items
    if draw["input"] != sig[1:5] or grades["input"][3] != sig[5]:
        raise ValueError("Inputs changed")
    arm, info = src.parent(items[1:5], sig[1:5])
    if draw["arm"] != arm or (info is None) != (not draw["trials"]):
        raise ValueError("Wrong population")
    if arm == "skip":
        return {"arm": arm, "trials": []}
    obj, p, bare, attached = info
    owner = new["owners"][arm]
    proof = control["proof"]["separate"] if owner == "keep" else grades["proof"][owner]
    links = proof["initial"]["correspondence"]
    truth = expected(*reference(ref))
    data = recover(truth, obj["stitches"], links, attached)
    oracle = {k: v[0] for k, v in data.items()}
    memo = {}
    if check.cut_failure(p, memo) or any(residual(p, o) > 3 for o in oracle.values()):
        raise ValueError("Independent parent failed")
    fixed = edit.freeze(p)
    rows = []
    for t, u, v in zip(draw["trials"], bare, attached, strict=True):
        key = pair(*t["pair"])
        if (
            t["ops"] != {"bare": u, "attached": v}
            or key != pair(*v[1:3])
            or len(t["edits"]) != 4
        ):
            raise ValueError("Response address changed")
        op, error = data[key]
        tests = [
            assess(p, key, j, z, oracle, fixed, memo) for j, z in enumerate(t["edits"])
        ]
        rows.append(
            {
                "pair": key,
                "error": error,
                "truth": op[0],
                "pred": v[0],
                "self_fail": int(residual(p, v) > 3),
                "tests": [x for x, _ in tests],
                "diagnostic": [x for _, x in tests],
            }
        )
    z = grades["scores"][arm]
    rule = int(all(t["error"] == "correct" for t in rows))
    own = int(not any(t["self_fail"] for t in rows))
    if (rule, own, rule * own) != (z["full_rule"], z["self_pass"], z["signed_joint"]):
        raise ValueError("Changed endpoint")
    return {"arm": arm, "rule": rule, "own": own, "trials": rows}


def subsets(t):
    yield "all"
    yield t["error"]
    if t["error"] != "correct":
        yield "wrong"
        yield t["error"] + "_" + t["truth"] + "_to_" + t["pred"]


def summary(sub, arm, label):
    trials = [z for row in sub for z in row]
    head = {"arm": arm, "subset": label, "designs": len(sub), "edits": len(trials)}
    scores = []
    x = np.array(
        [[np.mean([z[k]["success"] for z in row]) for k in READERS] for row in sub]
    )
    diffs = x - x[:, [READERS.index("attached")]]
    ci = interval(diffs) if arm == "keep" and len(sub) >= 10 else None
    for j, k in enumerate(READERS):
        score = {f: sum(z[k][f] for z in trials) for f in check.FIELDS}
        gains = sum(z[k]["success"] > z["attached"]["success"] for z in trials)
        losses = sum(z[k]["success"] < z["attached"]["success"] for z in trials)
        scores.append(
            {
                **head,
                "reader": k,
                **score,
                "gains": gains,
                "losses": losses,
                "mean_ppm": round(x[:, j].mean() * 1e6),
                "delta_ppm": round(diffs[:, j].mean() * 1e6),
                "lo": ci[j, 1] if ci is not None else "na",
                "hi": ci[j, 2] if ci is not None else "na",
            }
        )
    return scores


def tables(rows):
    ledger = []
    conf = []
    scores = []
    for arm in ARMS:
        sub = [r for r in rows if r["arm"] == arm]
        c = Counter((r["rule"], r["own"]) for r in sub)
        ledger.append(
            {
                "arm": arm,
                "inputs": len(rows),
                "verified": len(sub),
                "joint": c[1, 1],
                "rule_only_fail": c[0, 1],
                "own_only_fail": c[1, 0],
                "both_fail": c[0, 0],
                **{
                    k: sum(any(t["error"] == k for t in r["trials"]) for r in sub)
                    for k in ERRORS[1:]
                },
            }
        )
        cells = Counter()
        sets = {}
        for r in sub:
            for t in r["trials"]:
                cells[t["truth"], t["pred"], t["error"], t["self_fail"]] += 1
                for name in subsets(t):
                    sets.setdefault(name, {}).setdefault(r["rank"], []).extend(
                        t["tests"]
                    )
        for (g, p, e, b), n in sorted(cells.items()):
            conf.append(
                {
                    "arm": arm,
                    "truth": g,
                    "pred": p,
                    "error": e,
                    "self_fail": b,
                    "stitches": n,
                }
            )
        for label, data in sorted(sets.items()):
            scores.extend(summary(list(data.values()), arm, label))
    return {
        "verified_edit_errors.csv": conf,
        "verified_edit_parents.csv": ledger,
        "verified_edit_responses.csv": scores,
    }


def run(root, paired, refs, published):
    old.private(root)
    cohort = old.cohort(paired, refs)
    arc = [(root / k, old.bind(root / k, h)) for k, h in ARCHIVES.items()]
    out = root / STUDY
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": old.digest(SPEC),
        "archives": ARCHIVES,
        "paired": old.digest(paired / "paired.json"),
        "refs": old.digest(refs),
        "check": old.digest(Path(check.__file__)),
        "draw": old.digest(Path(src.__file__)),
        "editor": old.digest(Path(edit.__file__)),
    }
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", stamp)
    if old.read(out / "protocol.json") != stamp:
        raise ValueError("Stale protocol")
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            sig = [f[f"case_{i:03d}.json"] for _, f in arc]
            items = [old.checked(path, f, i) for path, f in arc]
            z = evaluate(items, sig, cohort[i - 1])
            rows.append({"rank": i, "input": sig, **z})
            if i % 25 == 0:
                print(i, flush=True)
        model.save(out, part, rows, published, tables(rows) if n == 500 else None)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "paired", "refs"):
        p.add_argument(name, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
