"""Project a training lookup and constant amounts on the original neutral drafts."""

import argparse
from pathlib import Path

from action_lookup import predict
from draw_structural_closure import fixed
from predict_receiver import solve
from project_action_lookup import training

from experiments.structure import audit_novel_counts as old
from experiments.structure import blind_radius as base
from experiments.structure import draw_novel_counts as model
from experiments.structure.predict_ease_veto import attach

SPEC = Path("docs/neutral-lookup.md")
STUDY = "neutral_lookup"
ARCHIVES = {"plans": model.ARCHIVES["plans"], **base.ARCHIVES}
ARMS = ("late", "equal10", "local", "fixed")


def commands(late, local, interval):
    rules = {
        "late": late,
        "equal10": [0] * len(late),
        "local": local,
        "fixed": fixed(late),
    }
    decl = {k: (v if k == "equal10" else attach(v, interval)) for k, v in rules.items()}
    seen = {}
    owners = {k: seen.setdefault(model.compact(rules[k]), k) for k in ARMS}
    return rules, decl, owners


def generate(bank, items, sig, pilot):
    a, b, n, dec = items
    if (
        b["input"] != sig[0]
        or n["input"]["plans"] != sig[0]
        or n["input"]["draw"] != sig[1]
        or dec["input"][:2] != sig[:2]
    ):
        raise ValueError("Wrong parents")
    t = a["plans"]["joint"]["actions"]
    d = b["drawings"][b["owners"]["joint"]]["free"]["drawing"]
    _, stitches, lookup, count, hits = predict(t, bank)
    if (
        model.compact(stitches) != model.compact(d["geometry"]["stitches"])
        or dec["base"] != n["rules"]["separate"]
    ):
        raise ValueError("Changed stream")
    rules, decl, owners = commands(dec["base"], lookup["local"], dec["interval"])
    solutions = {"late": n["solutions"]["separate"], "equal10": n["solutions"]["equal"]}
    if pilot:
        for k, prior in solutions.items():
            if solve(d, {"independent": rules[k]})["independent"] != prior:
                raise ValueError("Changed pilot solve")
    for k in ("local", "fixed"):
        if owners[k] == k:
            solutions[k] = solve(d, {"independent": rules[k]})["independent"]
    return {
        "rules": rules,
        "decl": decl,
        "owners": owners,
        "solutions": solutions,
        "count": count,
        "hits": hits,
    }


def run(data, root, published, full):
    old.private(root)
    arc = [(root / k, old.bind(root / k, h)) for k, h in ARCHIVES.items()]
    paired = old.read(root / "plans/protocol.json")["paired"]
    bank = training(data, paired)
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": old.digest(SPEC),
        "archives": ARCHIVES,
        "data": old.digest(data / "protocol.json"),
        "paired": paired,
        "helpers": model.signature(
            (
                "action_lookup",
                "draw_structural_closure",
                "predict_receiver",
                "project_action_lookup",
                "free_boundary_lengths",
            )
        ),
    }
    out = root / STUDY
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", stamp)
    if old.read(out / "protocol.json") != stamp:
        raise ValueError("Protocol drift")
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            sig = [idx[f"case_{i:03d}.json"] for _, idx in arc]
            items = [old.checked(p, idx, i) for p, idx in arc]
            rows.append({"rank": i, "input": sig, **generate(bank, items, sig, i <= 8)})
            if i % 25 == 0:
                print(i, flush=True)
        model.save(out, part, rows, published)
        print(
            "additional solves", sum(len(r["solutions"]) - 2 for r in rows), flush=True
        )
        if not published and not full:
            break


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "root"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--published", action="store_true")
    cli.add_argument("--full", action="store_true")
    run(**vars(cli.parse_args()))
