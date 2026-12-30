"""Apply the archived cut rule to early and late correction without final grades."""

import argparse
from pathlib import Path

from guard_cut_geometry import failures
from predict_stitch_program import digest, read
from score_stitch_program import parse_output
from seam_fragments import signature

from experiments.structure import grade_early_gather as grade
from sewable.gen.stitch_program import compact

past = grade.cross.past
store = grade.store
SPEC = Path("docs/early-gather-cut.md")
STUDY = "early_gather_cut"
GRADED = "grade_early_gather_cut"
PRED = {
    grade.draw.STUDY: "9230d1e1105949bd3914cd23b168cf3ca9325724efa7a10b3dec0d42bd4af155",
    **past.PRED,
    past.CHOICE: "0e23a8b8d3e8ac4cfd4ab30d708cf974f55141fabfad833b20ec4687612d5a8f",
    grade.draw.MENU: grade.draw.ARCHIVES[grade.draw.MENU],
}
SCORES = "330d5cc213d0676fb41b93475506031785371985c86ec63a81ae20e809f223e5"
ARMS = ("ac", "cc")


def cut(d):
    if d["status"] != "ok":
        return 1
    return int(bool(failures(parse_output(compact(d["geometry"]), "geometry")[0])))


def choose(i, items, sig):
    row, old, free, orig, menu = items
    if (
        any(row["input"][k] != sig[k] or orig["input"][k] != sig[k] for k in past.PRED)
        or row["input"][grade.draw.MENU] != sig[grade.draw.MENU]
    ):
        raise ValueError("Different drawings")
    a = old["entries"]["a"]["drawing"]
    c = row["c"]["drawing"] if row["changed"] else a
    source = free["drawing"]
    if row["changed"]:
        center = menu["projection"]["rules"]["center"]
        if row["a"]["drawing"] != a or any(
            row[k]["rules"]["c"] != center for k in ("a", "c")
        ):
            raise ValueError("Changed list")
    elif old["entries"]["a"]["rules"]["a"] != free["rules"]["aligned"]:
        raise ValueError("Unchanged list drift")
    if any(d["geometry"]["stitches"] != source["geometry"]["stitches"] for d in (a, c)):
        raise ValueError("Changed partners")
    bad = cut(a)
    if bad != int(orig["selected"]["ga"] == "free"):
        raise ValueError("A fallback drift")
    early = cut(c) if row["changed"] else bad
    return {
        "changed": row["changed"],
        "fallback": {"ac": bad, "cc": early},
        "free_cut": cut(source) if bad or early else 0,
    }


def score(i, items, sig):
    pick, prior = items
    if (
        pick["input"][grade.draw.STUDY] != prior["input"][grade.draw.STUDY]
        or pick["changed"] != prior["changed"]
    ):
        raise ValueError("Different predictions")
    base = prior["scores"]
    scores = {}
    errors = {}
    for k in ARMS:
        swap = pick["fallback"][k]
        if prior["changed"] and swap != prior["raw"][k]["t1_fail"]:
            raise ValueError("Raw cut differs")
        scores[k] = base["fc"] if swap else base[k]
        if prior["changed"] and not base[k]["joint"]:
            raw = prior["raw"][k]
            proof = prior["proof"][k[0]]
            final = proof["solutions"][proof[k + "_final"]]
            errors[k] = {
                "bad_before_rematch": int(bool(final["over"])),
                "bad_after_rematch": int(bool(final["rematch"]["bad"])),
                "reassigned": int(
                    proof["initial"]["correspondence"]
                    != final["rematch"]["correspondence"]
                ),
                "before": swap,
                "after": base[k]["t1_fail"],
                "fixed": base[k]["fixed"],
                "complete": base[k]["complete"],
                "rule": base[k]["full_rule"],
                "own": base[k]["self_pass"],
                "t2": base[k]["t2"],
                "initial_directed": raw["directed"],
            }
    return {
        **{k: prior[k] for k in ("miss", "changed", "unseen", "novel")},
        "fallback": pick["fallback"],
        "free_cut": pick["free_cut"],
        "scores": scores,
        "original": {k: base[k] for k in ARMS},
        "errors": errors,
    }


def tables(rows):
    out = []
    err = []
    for g, n in grade.GROUPS.items():
        sub = [r for r in rows if g == "all" or r[g]]
        if len(sub) != n:
            raise ValueError("Wrong group")
        for k in ARMS:
            stats = {
                f: sum(r["scores"][k][f] for r in sub) for f in sub[0]["scores"][k]
            }
            flips = [
                r["scores"][k]["t1_fail"] - r["original"][k]["t1_fail"] for r in sub
            ]
            out.append(
                {
                    "group": g,
                    "arm": k,
                    "n": n,
                    "switched": sum(r["fallback"][k] for r in sub),
                    "both_bad": sum(r["fallback"][k] * r["free_cut"] for r in sub),
                    "new_cut": flips.count(1),
                    "saved_cut": flips.count(-1),
                    **stats,
                }
            )
    for k in ARMS:
        q = [r["errors"][k] for r in rows if k in r["errors"]]
        err.append({"arm": k, "n": len(q), **{f: sum(v[f] for v in q) for f in q[0]}})
    late, early = out[2:4]
    gate = {k: int(early[k] - late[k] >= 5) for k in ("joint", "fixed")}
    gate["cut"] = int(early["t1_fail"] <= late["t1_fail"])
    gate["edit"] = int(all(gate.values()))
    return {
        "early_cut_scores.csv": out,
        "early_cut_failures.csv": err,
        "early_cut_gate.csv": [gate],
    }


def run(root, receipt, full, published):
    name = GRADED if receipt else STUDY
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "archives": PRED,
        "modules": [digest(Path(v.__file__)) for v in (grade, past, store)],
        "helpers": signature(("guard_cut_geometry", "score_stitch_program")),
    }
    if full:
        store.old.base.check(root / name, "first")
    if not receipt:
        store.stage(root, name, tag, full, published, choose)
        return
    if read(root / STUDY / "protocol.json") != tag:
        raise ValueError("Selection changed")
    tag["archives"] = {STUDY: receipt, grade.STUDY: SCORES}
    store.stage(root, name, tag, full, published, score, tables)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--receipt")
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
