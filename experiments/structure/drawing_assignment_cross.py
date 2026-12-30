"""Hold target assignments fixed while changing the generated panel coordinates."""

import argparse
from pathlib import Path

from free_boundary_lengths import restore
from predict_stitch_program import digest, read
from score_stitch_program import parse_output
from seam_fragments import signature

from experiments.structure import gather_motion_screen as screen
from experiments.structure import joint_initial_cut as past
from sewable.gen.stitch_program import compact, expand

store = past.store
audit = screen.prev.audit
STUDY = "drawing_assignment_cross"
SPEC = Path("docs/drawing-assignment-cross.md")
ARCHIVES = {
    **past.PRED,
    past.prior.STUDY: past.SCORES,
    screen.STUDY: "6b7e4b415132c247af44544b2855431d4e35bbbbea5bd5d2300904cead43c9b9",
    screen.prev.history.old.STUDY: screen.prev.history.ARCHIVES[
        screen.prev.history.old.STUDY
    ],
}
ARMS = ("free", "a", "m")
GROUPS = {
    "all": 500,
    "unseen": 111,
    "novel": 42,
    "gather": 68,
    "changed": 23,
    "miss": 18,
}


def restore_pair(entry, key):
    obj = entry["drawing"]["geometry"]
    p = parse_output(compact(obj), "geometry")[0]
    sol = entry["solutions"][key]
    if sol["status"] != "ok":
        raise ValueError("Unaccounted projection failure")
    q = restore(p, **sol["step"])
    if audit.displacement(p, q) > 10.00001:
        raise ValueError("Projection budget drift")
    return p, q


def cell(p, assigned, own, cut):
    tr, complete, correct = assigned
    hits = sum(audit.residual(p, op) <= 3 for op in tr["ops"])
    direct = int(complete and hits == len(tr["ops"]))
    return {
        "matched": len(tr["ops"]),
        "complete": complete,
        "correct": correct,
        "hits": hits,
        "directed": direct,
        "own": own,
        "cut": cut,
        "fixed": int(correct and direct and own and not cut),
    }


def evaluate(items, sig, ref):
    draw, free, old, motion, base = items
    if any(old["input"][k] != sig[k] for k in past.PRED) or any(
        v["input"][past.RAW] != sig[past.RAW] for v in (draw, motion, base)
    ):
        raise ValueError("Paired sources differ")
    a = draw["entries"]["a"]
    m = a if draw["same"] else draw["entries"]["m"]
    obj = free["drawing"]["geometry"]
    codes = free["rules"]["aligned"]
    initial = base["proof"].get("initial")
    if initial is None:
        initial = audit.initial(free["drawing"], *audit.reference(ref), None)[1]
    receipts = {
        "free": initial,
        "a": old["proof"]["a"]["initial"],
        "m": old["proof"]["a" if draw["same"] else "m"]["initial"],
    }
    commands = expand(obj, codes)
    truth = audit.expected(*audit.reference(ref))
    anchors = {}
    for k, tr in receipts.items():
        s = audit.score(truth, obj["stitches"], commands, tr["correspondence"])["all"]
        if s["match"] != len(tr["ops"]):
            raise ValueError("Mismatch in transferred commands")
        anchors[k] = tr, s["complete"], s["full_rule"]
    result = {k: old[k] for k in ("group", "unseen", "novel")}
    result.update(
        changed=motion["changed"],
        gather=motion["gather"],
        miss=int(motion["changed"] and not motion["joint"]),
    )
    scores = {}
    original = {}
    for k, entry, key, source in (
        ("free", free, "aligned", "free"),
        ("a", a, "a", "aa"),
        ("m", m, "a", "ma"),
    ):
        if (
            entry["drawing"]["geometry"]["stitches"] != obj["stitches"]
            or entry["rules"][key] != codes
        ):
            raise ValueError("Command or address drift")
        prior = old["scores"][source]
        original[k] = {f: prior["final"][f] for f in ("joint", "verified")}
        scores[k] = {}
        for stage, p in zip(("raw", "final"), restore_pair(entry, key), strict=True):
            own = int(
                bool(commands) and all(audit.residual(p, op) <= 3 for op in commands)
            )
            if stage == "raw" and k == "free":
                cut = int(bool(audit.failures(p)))
            else:
                cut = prior[stage]["t1_fail"]
            sub = {v: cell(p, anchors[v], own, cut) for v in ARMS}
            z = sub[k]
            if stage in prior:
                h = prior[stage] if k != "free" else base["scores"]["joint_aligned"]
                if (
                    z["matched"] != h["matched"]
                    or z["complete"] != h["complete"]
                    or z["correct"] != h["full_rule"]
                    or z["hits"] != h["matched"] - h["over"]
                    or z["directed"] != h["directed"]
                    or z["own"] != h["self_pass"]
                    or z["fixed"] < h["joint"]
                ):
                    raise ValueError("Diagonal failure")
            scores[k][stage] = sub
    result.update(scores=scores, original=original)
    return result


def options(matrix, k):
    current = matrix[k]["fixed"]
    return {
        **{"add_" + v: int(matrix[v]["fixed"] and not current) for v in ARMS},
        "add_union": int(not current and any(t["fixed"] for t in matrix.values())),
    }


def tables(rows):
    summary = []
    contrasts = []
    for g, n in GROUPS.items():
        sub = [r for r in rows if g == "all" or r[g]]
        if len(sub) != n:
            raise ValueError("Cohort drift")
        for stage in ("raw", "final"):
            for k in ARMS:
                vectors = [r["scores"][k][stage] for r in sub]
                for v in ARMS:
                    summary.append(
                        {
                            "group": g,
                            "drawing": k,
                            "stage": stage,
                            "assignment": v,
                            "n": n,
                            **{f: sum(t[v][f] for t in vectors) for f in vectors[0][v]},
                        }
                    )
                if stage == "final":
                    delta = [options(t, k) for t in vectors]
                    contrasts.append(
                        {
                            "group": g,
                            "drawing": k,
                            "n": n,
                            **{
                                name: sum(r["original"][k][name] for r in sub)
                                for name in ("verified", "joint")
                            },
                            "fixed": sum(t[k]["fixed"] for t in vectors),
                            **{f: sum(t[f] for t in delta) for f in delta[0]},
                        }
                    )
    return {"drawing_cross.csv": summary, "drawing_cross_limits.csv": contrasts}


def run(root, paired, refs, full, published):
    meta = read(root / past.prior.STUDY / "protocol.json")
    if (
        meta["paired"] != digest(paired / "paired.json")
        or meta["refs"] != digest(refs)
        or meta["code"] != digest(Path(past.prior.__file__))
    ):
        raise ValueError("Source drift")
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "paired": meta["paired"],
        "refs": meta["refs"],
        "archives": ARCHIVES,
        "modules": [digest(Path(v.__file__)) for v in (past, store, audit, screen)],
        "helpers": signature(
            (
                "score_stitch_vertex",
                "score_rule_recovery",
                "free_boundary_lengths",
                "score_stitch_program",
                "solve_local_seam_graph",
                "guard_cut_geometry",
            )
        ),
    }
    if full:
        store.old.base.check(root / STUDY, "first")
    pop = store.old.cohort(paired, refs)
    store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: evaluate(items, sig, pop[i - 1]),
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
