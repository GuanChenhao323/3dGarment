"""Reclose and solve equal-budget soft gather vetoes without evaluation inputs."""

import argparse
from pathlib import Path

import torch

from experiments.structure import audit_novel_counts as old
from experiments.structure import draw_ease_veto as src
from experiments.structure import draw_novel_counts as model
from experiments.structure import rank_gather_risk as ranking

SPEC = Path("docs/soft-veto.md")
STUDY = "draw_soft_veto"
FEATURES = "a8ed158ec7afadb13f896ec9bd455037c5ddedaa0d402510672e56010fe1ef14"
ARCHIVES = src.ARCHIVES
ARMS = ("keep", "soft", "weak", "within")
# Positional interface to S129 and S130. Only the supplied lists determine changes.
NAMES = dict(zip(src.src.ARMS, ARMS, strict=True))


def removals(i, dec, orders):
    options = [j for j, c in enumerate(dec["base"]) if c]
    soft, weak = [
        [j for j in options if (i, j) in orders[k + "_10"]]
        for k in ("interval", "weak")
    ]
    within = sorted(options, key=lambda j: (dec["probs"][j][1 + dec["base"][j][1]], j))[
        : len(soft)
    ]
    return {"keep": [], "soft": soft, "weak": weak, "within": sorted(within)}


def adapter(dec, remove):
    return {**dec, "remove": {k: remove[v] for k, v in NAMES.items()}}


def unique(remove):
    seen = {}
    return {k: seen.setdefault(tuple(remove[k]), k) for k in ARMS}


def tables(rows):
    if [r["rank"] for r in rows] != list(range(1, 501)):
        raise ValueError("Wrong population")
    out = []
    for arm in ARMS:
        sets = [set(r["remove"][arm]) for r in rows]
        soft = [set(r["remove"]["soft"]) for r in rows]
        if sum(map(len, sets)) != (0 if arm == "keep" else 247) or (
            arm == "within"
            and any(len(x) != len(y) for x, y in zip(sets, soft, strict=True))
        ):
            raise ValueError("Unmatched removal budget")
        out.append(
            {
                "arm": arm,
                "n": len(rows),
                "changes": sum(bool(x) for x in sets),
                "removed": sum(map(len, sets)),
                "shared_soft": sum(len(x & y) for x, y in zip(sets, soft, strict=True)),
                "new_solves": sum(arm in r["entries"] for r in rows),
            }
        )
    return {"soft_veto_selection.csv": out}


@torch.no_grad()
def run(
    features,
    data,
    serial,
    plain,
    relations,
    fit,
    prior,
    trained,
    root,
    paired,
    published,
):
    old.private(root)
    arc = [(root / k, old.bind(root / k, h)) for k, h in ARCHIVES.items()]
    path = root / ranking.STUDY
    ff = old.bind(path / "features", FEATURES)
    xs = [old.checked(path / "features", ff, i) for i in range(1, 501)]
    orders = ranking.rankings(xs)
    if old.read(path / "order.json") != {
        k: [list(t) for t in sorted(v)] for k, v in orders.items()
    }:
        raise ValueError("Changed selection")
    weights = [
        old.digest(p / "done.json") for p in (plain, relations, fit, prior, trained)
    ]
    if weights != old.read(root / src.src.STUDY / "protocol.json")["weights"]:
        raise ValueError("Changed fit")
    ctx = model.context(
        features, data, serial, plain, relations, fit, prior, trained, paired
    )
    out = root / STUDY
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": old.digest(SPEC),
        "archives": ARCHIVES,
        "weights": weights,
        "paired": old.digest(paired / "paired.json"),
        "features": FEATURES,
        "order": old.digest(path / "order.json"),
        "draw": old.digest(Path(src.__file__)),
        "risk": old.digest(Path(ranking.__file__)),
    }
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", stamp)
    if old.read(out / "protocol.json") != stamp:
        raise ValueError("Stale protocol")
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            dec, a, b = [old.checked(p, idx, i) for p, idx in arc]
            sig = [idx[f"case_{i:03d}.json"] for _, idx in arc]
            if (
                dec["input"][:2] != sig[1:]
                or xs[i - 1]["input"] != sig[::2]
                or xs[i - 1]["signals"] != ranking.signals(dec, b)
            ):
                raise ValueError("Wrong features")
            item = b["drawings"][b["owners"]["joint"]]
            remove = removals(i, dec, orders)
            z = src.draw(
                ctx,
                i,
                a["plans"]["joint"]["actions"],
                item,
                adapter(dec, remove),
                i <= 8,
            )
            owners = {NAMES[k]: NAMES[v] for k, v in z["owners"].items()}
            if owners != unique(remove):
                raise ValueError("Wrong deduplication")
            rows.append(
                {
                    "rank": i,
                    "input": sig,
                    "remove": remove,
                    "owners": owners,
                    "entries": {NAMES[k]: v for k, v in z["entries"].items()},
                }
            )
            if i % 50 == 0:
                print(i, flush=True)
        model.save(out, part, rows, published, tables(rows) if n == 500 else None)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in (
        "features",
        "data",
        "serial",
        "plain",
        "relations",
        "fit",
        "prior",
        "trained",
        "root",
        "paired",
    ):
        p.add_argument(name, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
