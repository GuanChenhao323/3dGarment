"""Learn sparse directed log-ratio links from training programs only."""

import argparse
from collections import defaultdict
from itertools import permutations
from pathlib import Path

import numpy as np
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature

from experiments.structure import receiver_vector_budget as base

SPEC = Path("docs/gather-star-links.md")
STUDY = "fit_gather_stars"
MODES = ("learned", "shift")
LO, HI = np.log([1.1, 3.0])


def fit(x, y, w):
    n = len(x)
    if n < 12 or x.std() < 0.01:
        return None
    z = x - x.mean()
    xx = z @ z
    a = float(z @ (y - y.mean()) / xx)
    if not 0.25 <= abs(a) <= 4:
        return None
    b = float(y.mean() - a * x.mean())
    leverage = 1 / n + z * z / xx
    if np.any(leverage >= 1 - 1e-10):
        return None
    held = y - (y - a * x - b) / (1 - leverage)
    hits = int(np.sum(abs(np.expm1(held.clip(LO, HI) - y)) * w <= 3))
    if 20 * hits < 19 * n:
        return None
    return [a, b, n, hits]


def build(data, paired, n):
    with np.load(data / "shapes.npz", allow_pickle=False) as z:
        tokens = z["steps"][:, 0]
        offsets = z["offsets"]
    labels = np.load(data / "program.npy", allow_pickle=False)
    pool = defaultdict(list)
    total = variable = sites = multi = 0
    for (a, b), item in zip(
        base.pairwise(offsets[: n + 1]),
        base.islice(base.records(paired / "program.train.jsonl"), n),
        strict=True,
    ):
        obj = base.json.loads(base.target_of(item))
        h = base.encode(obj)
        if item["split"] != "train" or base.compile_actions(h) != tokens[a:b].tolist():
            raise ValueError("Wrong row")
        row = defaultdict(list)
        for key, codes, logs, L in base.lengths(obj, h, labels[a:b]):
            total += len(codes)
            for (_, _, f), c, r, w in zip(h[key], codes, logs, L, strict=True):
                if c < 5:
                    continue
                donor = (c - 5) ^ (f // 2)
                row[(key[donor], key[1 - donor])].append((r, w))
                variable += 1
        training = {}
        for key, group in row.items():
            if len({p for p, w in group}) != 1:
                raise ValueError("Different training ratios at one directed pair")
            training[key] = max(group)
            multi += int(len(group) > 1)
        sites += len(row)
        for i, j in permutations(sorted(row), 2):
            pool[i, j].append((training[i][0], *training[j]))
    if n == 10000 and total != 301662:
        raise ValueError("Incomplete training")
    result = {k: [] for k in MODES}
    for (i, j), rows in sorted(pool.items()):
        if len(rows) < 12:
            continue
        x, y, w = np.asarray(rows).T
        for mode in MODES:
            z = fit(x if mode == "learned" else np.roll(x, len(x) // 2), y, w)
            if z is not None:
                result[mode].append([i, j, *z])
    return {
        "designs": n,
        "total": total,
        "variable": variable,
        "sites": sites,
        "multi": multi,
        "eligible": sum(len(x) >= 12 for x in pool.values()),
        "links": result,
    }


def run(root, paired, data, full, published):
    base.store.old.private(root)
    cfg = read(root / base.STUDY / "protocol.json")
    if (
        digest(data / "protocol.json") != cfg["data"]
        or base.config(paired) != cfg["training"]
        or digest(Path(base.__file__)) != cfg["code"]
        or any(
            digest(data / x) != read(data / "protocol.json")["files"][x]
            for x in ("shapes.npz", "program.npy")
        )
    ):
        raise ValueError("Changed training")
    out = root / STUDY
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "data": cfg["data"],
        "paired": cfg["paired"],
        "base": cfg["code"],
        "helpers": signature(
            (
                "probe_mate_length",
                "boundary_bundles",
                "train_typed_links",
                "prepare_anonymous",
                "fit_stitch_address_table",
            )
        ),
    }
    if not published:
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", tag)
    if tag != read(out / "protocol.json"):
        raise ValueError("Training drift")
    if full and read(out / "pilot.json")["designs"] != 128:
        raise ValueError("Missing pilot")
    result = {
        "protocol": digest(out / "protocol.json"),
        **build(data, paired, 10000 if full else 128),
    }
    file = out / ("all.json" if full else "pilot.json")
    if not published:
        record_json(file, result)
    if read(file) != base.json.loads(base.json.dumps(result)):
        raise ValueError("Fit drift")
    print(
        {k: v for k, v in result.items() if k != "links"},
        {k: len(v) for k, v in result["links"].items()},
        digest(file),
        flush=True,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "data"):
        cli.add_argument(k, type=Path)
    for k in ("full", "published"):
        cli.add_argument("--" + k, action="store_true")
    run(**vars(cli.parse_args()))
