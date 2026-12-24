"""Reuse original projections and solve only missing closure interventions."""

import argparse
from pathlib import Path

from experiments.structure import blind_radius as radius
from experiments.structure import closure_localization as prior
from sewable.gen.stitch_program import compact

old = prior.old
model = prior.model
STUDY = "project_localized_closure"
SPEC = Path("docs/projected-localization.md")
ARCHIVES = {
    "image_closure/drawings": prior.ARCHIVES["image_closure/drawings"],
    "draw": radius.ARCHIVES["draw"],
    "neutral_joint": radius.ARCHIVES["neutral_joint"],
}
ARMS = ("predicted", "equal", "shift", "late", "late_equal")


def policies(codes):
    zeros = [0] * len(codes)
    return dict(
        zip(ARMS, (codes, zeros, codes[1:] + codes[:1], codes, zeros), strict=True)
    )


def entry(d, rules, solution):
    return {"drawing": d, "rules": rules, "solution": solution}


def controls(items, sig):
    initial, draw, neutral = items
    if neutral["input"]["draw"] != sig[1] or neutral["input"]["plans"] != draw["input"]:
        raise ValueError("Wrong neutral input")
    x = draw["drawings"][draw["owners"]["joint"]]
    saved = dict(x["entries"])
    d = initial["drawings"]
    if (
        d["free"] != x["free"]["drawing"]
        or d["predicted"] != saved["separate"]["drawing"]
    ):
        raise ValueError("Changed initial shape")
    r = policies(saved["separate"]["rules"])
    for k, src in (("late", "separate"), ("late_equal", "equal")):
        if neutral["rules"][src] != r[k]:
            raise ValueError("Changed late request")
        saved[k] = entry(d["free"], r[k], neutral["solutions"][src])
    if "equal" in x["owners"] and saved[x["owners"]["equal"]]["drawing"] != d["equal"]:
        raise ValueError("Changed equal control")
    inputs = {k: (d[k] if k in d else d["free"], r[k]) for k in ARMS}
    return inputs, saved


def solve(d, codes):
    if d["status"] != "ok":
        return {"status": "generation_rejected"}
    return radius.solve(d, {"independent": codes})["independent"]


def fill(inputs, saved, pilot=False, receipt=None):
    # Compare full drawings and ordered commands. Matching only lengths would
    # incorrectly reuse solutions across different vertex layouts.
    cache = {}
    owners = {}
    for name, v in saved.items():
        key = compact([v["drawing"], v["rules"]])
        if key in cache and cache[key][1] != v["solution"]:
            raise ValueError("Inconsistent duplicates")
        cache.setdefault(key, ("archive_" + name, v["solution"]))
    entries = {}
    new = {}
    checked = set()
    for k, (d, r) in inputs.items():
        key = compact([d, r])
        if key not in cache:
            sol = solve(d, r) if receipt is None else receipt["new"][k]
            new[k] = sol
            cache[key] = (k, sol)
        elif pilot and key not in checked and cache[key][0].startswith("archive_"):
            if solve(d, r) != cache[key][1]:
                raise ValueError("Pilot projection drift")
            checked.add(key)
        owners[k], sol = cache[key]
        entries[k] = entry(d, r, sol)
    note = {"owners": owners, "new": new}
    if receipt is not None and any(receipt[k] != v for k, v in note.items()):
        raise ValueError("Changed provenance")
    return entries, note


def run(root, published):
    old.private(root)
    arc = [(root / k, old.bind(root / k, h)) for k, h in ARCHIVES.items()]
    out = root / STUDY
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": old.digest(SPEC),
        "archives": ARCHIVES,
        "modules": [old.digest(Path(m.__file__)) for m in (model, radius)],
        "helpers": model.signature(
            (
                "predict_receiver",
                "free_pair_readout",
                "run_free_boundary",
                "free_boundary_lengths",
                "shared_lengths",
            )
        ),
    }
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", stamp)
    if old.read(out / "protocol.json") != stamp:
        raise ValueError("Stale protocol")
    first = []
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            sig = [f[f"case_{i:03d}.json"] for _, f in arc]
            inputs, saved = controls([old.checked(p, f, i) for p, f in arc], sig)
            stored = old.read(out / f"case_{i:03d}.json") if published else None
            if i <= len(first) and not published:
                stored = first[i - 1]
            _, note = fill(inputs, saved, part == "first" and not published, stored)
            rows.append({"rank": i, "input": sig, **note})
            if i % 50 == 0:
                print(i, flush=True)
        model.save(out, part, rows, published)
        print("new", sum(len(r["new"]) for r in rows), flush=True)
        first = rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--published", action="store_true")
    run(**vars(cli.parse_args()))
