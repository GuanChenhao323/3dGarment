"""Count all capacity-preserving alternatives at exactly the supplied roots."""

import argparse
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

from predict_stitch_program import digest, read

from experiments.structure import grade_gather_stars as prev

store = prev.store
STUDY = "gather_link_specificity"
SPEC = Path("docs/gather-link-specificity.md")
ARCHIVES = {
    **prev.ARCHIVES,
    prev.STUDY: "a3a56ee25dc75215eefb54b2c869de664a4049835ea35717698acaf3ca3af52b",
}
MODES = ("free", "adjacent")


def count(capacity, choices):
    state = {tuple(capacity): 1}
    if sum(capacity) != len(choices):
        raise ValueError("Wrong degree")
    for opts in choices:
        nxt = defaultdict(int)
        for left, n in state.items():
            for j in opts:
                if left[j]:
                    nxt[left[:j] + (left[j] - 1,) + left[j + 1 :]] += n
        state = nxt
    return state.get((0,) * len(capacity), 0)


def dist(probabilities):
    v = [Fraction(1)]
    for p in probabilities:
        v = [(1 - p) * a + p * b for a, b in zip(v + [0], [0] + v, strict=True)]
    if sum(v) != 1:
        raise ValueError("Mass drift")
    return v


def test_design(source, trial, grade):
    rows = {r["independent"]: r for r in source["seams"] if r["variable"]}
    groups = trial["graphs"]["learned"]
    z = prev.transfer(rows, groups, "equal")
    z["ok"] *= int(not source["ease"] and not source["fixed"])
    if z != grade["assisted"]["equal"] or z["invalid"]:
        raise ValueError("Unexpected trace")
    roots = [g for g in groups if g["children"]]
    values = [prev.clip(rows[g["ids"][0]]["r"]) for g in roots]
    capacities = [len(g["children"]) for g in roots]

    def hit(ids, p):
        return all(
            abs(p - rows[i]["r"]) * rows[i]["y"] / rows[i]["r"] <= 3 for i in ids
        )

    fixed = (
        not source["ease"]
        and not source["fixed"]
        and all(hit(g["ids"], g["p"]) for g in groups if not g["children"])
        and all(hit(g["ids"], x) for g, x in zip(roots, values, strict=True))
    )
    result = {
        "linked": int(bool(roots)),
        "observed": z["ok"],
        "fixed": z["fixed"],
        "harmed": z["harmed"],
    }
    for mode in MODES:
        options = []
        success = []
        observed = fixed
        for j, g in enumerate(roots):
            for child in g["children"]:
                a = set(child["pair"])
                valid = [
                    i
                    for i, r in enumerate(roots)
                    if mode == "free"
                    or a.isdisjoint(r["pair"]) == a.isdisjoint(g["pair"])
                ]
                good = [i for i in valid if hit(child["ids"], values[i])]
                observed = observed and j in good
                options.append(valid)
                success.append(good)
        all_count = count(capacities, options)
        passing = count(capacities, success) if fixed else 0
        if not (
            int(observed) == z["ok"]
            and int(observed) <= passing <= all_count - int(not observed)
        ):
            raise ValueError("Missing observed assignment")
        result[mode] = [all_count, passing]
    return result


def assess(items, sig):
    source, trial, grade = items[-3:]
    if grade["input"] != {k: sig[k] for k in prev.ARCHIVES}:
        raise ValueError("Wrong cases")
    if not source["directed"]:
        return {"directed": 0}
    return {"directed": 1, **test_design(source, trial, grade)}


def tables(rows):
    out = []
    pmf = []
    seq = [r for r in rows if r["directed"]]
    if len(seq) != 152:
        raise ValueError("Cohort")
    obs = sum(r["observed"] for r in seq)
    for k in MODES:
        sizes, wins = zip(*(r[k] for r in seq), strict=True)
        p = [Fraction(i, n) for n, i in zip(sizes, wins, strict=True)]
        v = dist(p)
        tail = sum(v[obs:])
        mean = sum(p)
        for i, q in enumerate(v):
            if q:
                pmf.append(
                    {"mode": k, "passes": i, "num": q.numerator, "den": q.denominator}
                )
        out.append(
            {
                "mode": k,
                "n": len(rows),
                "directed": len(seq),
                **{m: sum(r[m] for r in seq) for m in ("linked", "fixed", "harmed")},
                "alternatives": sum(n > 1 for n in sizes),
                "sensitive": sum(0 < x < 1 for x in p),
                "always": p.count(1),
                "never": p.count(0),
                "observed": obs,
                "mean_num": mean.numerator,
                "mean_den": mean.denominator,
                "tail_num": tail.numerator,
                "tail_den": tail.denominator,
                "eligible": int(sum(0 < x < 1 for x in p) >= 5 and obs - mean >= 2),
            }
        )
    return {"gather_link_specificity.csv": out, "gather_link_distribution.csv": pmf}


def run(root, full, published):
    cfg = read(root / prev.STUDY / "protocol.json")
    if cfg["code"] != digest(Path(prev.__file__)) or cfg["archives"] != prev.ARCHIVES:
        raise ValueError("Parent drift")
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "archives": ARCHIVES,
        "paired": cfg["paired"],
        "refs": cfg["refs"],
        "modules": [digest(Path(mod.__file__)) for mod in (prev, store)],
    }
    if full:
        store.old.base.check(root / STUDY, "first")
    store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: assess(items, sig),
        tables,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    for k in ("full", "published"):
        cli.add_argument("--" + k, action="store_true")
    run(**vars(cli.parse_args()))
