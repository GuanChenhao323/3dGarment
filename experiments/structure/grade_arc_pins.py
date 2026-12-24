"""Audit sweep-preserving retries, with the original pinned edits kept unchanged."""

import argparse
from pathlib import Path

import grade_locked_edges as check
import locked_edge_response as edit
from compare_visible_repairs import pair
from score_rule_recovery import expected
from score_stitch_program import reference
from solve_local_seam_graph import vertices

from experiments.structure import audit_novel_counts as old
from experiments.structure import draw_arc_pins as src
from experiments.structure import draw_novel_counts as model
from experiments.structure import draw_verified_edits as base
from experiments.structure import grade_verified_edits as prior
from sewable.gen.stitch_program import compact
from sewable.solver.solve import _degenerate_edges

SPEC = src.SPEC
STUDY = "grade_arc_pins"
ARCHIVES = {
    src.STUDY: "0f2a1eb2cc12f096110c7665ba7644ba80a6056fe145ad1f1129b7e923310643",
    prior.STUDY: "2f8d0ae736668cac8e6298e06681c7523b77e47a99ecf827d018c2fa02f423fb",
    **prior.ARCHIVES,
}
READERS = prior.READERS


def restore(p, a, b, d, moves):
    q = p.copy()
    allowed = set(vertices(p, a) + vertices(p, b))
    for name, i, v in moves:
        if (name, i) not in allowed:
            raise ValueError("Illegal endpoint")
        allowed.remove((name, i))
        q.panels[name].vertices[i] = v
    for name in {a[0], b[0]}:
        q.panels[name].sync_edges()
        if not src.scale_arcs(p, q, name):
            raise ValueError("Invalid arc")
    if (
        edit.delta(p, q, set(vertices(p, a) + vertices(p, b))) != moves
        or _degenerate_edges(q, edit.MIN, p)
        or abs(q.edge(a).length() - p.edge(a).length() - d) > 0.001
    ):
        raise ValueError("Invalid pin")
    return q


def assess(p, key, j, z, oracle, memo):
    a, b = key if j < 2 else key[::-1]
    d = edit.STEP[j % 2]
    ctrl = src.retry(p, a, b, d, {"reference": oracle[key]})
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
    if set(base) != set(READERS[:-1]):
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
            q = restore(p, a, b, d, moves)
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
    release, first, draw, grades, new, _, _, control = items
    if (
        release["input"] != sig[2:-1]
        or first["input"] != sig[2:]
        or release["arm"] != first["arm"]
    ):
        raise ValueError("Changed ancestry")
    arm = first["arm"]
    retries = release["retries"]
    found = [
        (i, j)
        for i, t in enumerate(draw["trials"])
        for j, z in enumerate(t["edits"])
        if z["status"] == "fixed"
    ]
    if found != [(x["i"], x["j"]) for x in retries]:
        raise ValueError("Lost retry")
    rows = first["trials"]
    if retries:
        which, (obj, p, _, attached) = base.parent(items[3:-1], sig[3:-1])
        if which != arm:
            raise ValueError("Wrong parent")
        owner = new["owners"][arm]
        proof = (
            control["proof"]["separate"] if owner == "keep" else grades["proof"][owner]
        )
        data = prior.recover(
            expected(*reference(ref)),
            obj["stitches"],
            proof["initial"]["correspondence"],
            attached,
        )
        oracle = {k: v[0] for k, v in data.items()}
        memo = {}
        for x in retries:
            t = rows[x["i"]]
            key = pair(*t["pair"])
            j = x["j"]
            if not all(v["blocked"] for v in t["tests"][j].values()):
                raise ValueError("Replacing original response")
            t["tests"][j], t["diagnostic"][j] = assess(
                p, key, j, x["response"], oracle, memo
            )
    return {
        "arm": arm,
        "trials": rows,
        "retry": [[x["i"], x["j"], x["edge"]] for x in retries],
    }


def tables(rows):
    scores = []
    for arm in prior.ARMS:
        groups = {}
        for r in rows:
            if r["arm"] != arm:
                continue
            for i, j, k in r["retry"]:
                t = r["trials"][i]
                for name in (
                    "retry",
                    "retry_" + k,
                    "retry_" + ("correct" if t["error"] == "correct" else "wrong"),
                ):
                    groups.setdefault(name, {}).setdefault(r["rank"], []).append(
                        t["tests"][j]
                    )
            for t in r["trials"]:
                for name in prior.subsets(t):
                    groups.setdefault(name, {}).setdefault(r["rank"], []).extend(
                        t["tests"]
                    )
        for label, data in sorted(groups.items()):
            scores.extend(prior.summary(list(data.values()), arm, label))
    return {"arc_pin_responses.csv": scores}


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
        "prior": old.digest(Path(prior.__file__)),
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
