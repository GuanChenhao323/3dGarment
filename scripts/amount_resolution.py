"""Training-only nested amount catalogs and reference-assisted recovery limits."""

import argparse
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from boundary_bundles import train_rows
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from decode_boundary_bundles import Decoder
from draw_port_stream import checked
from execute_program_capacity import CAP
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read
from program_capacity import SOURCES, labels
from read_bundle_roles import emit, named_keys
from score_coupled_images import cohort
from score_rule_recovery import agreement, expected, pair, score
from score_stitch_program import reference
from seam_fragments import signature
from train_typed_links import label_row

from sewable.gen.stitch_program import expand

DEPTHS = ("d0", "d1", "d2", "d3", "d4", "observed")
SCRIPTS = {
    **SOURCES,
    "topology": "grade_conditional_links",
    "program_capacity": "program_capacity",
    "program_ceiling": "execute_program_capacity",
}


def catalog(c, logs):
    # Empirical quantiles are left inverses of the training CDF.
    logs = np.sort(logs)
    role = c - 2 if c > 4 else c

    def convert(t):
        return emit((role, float(t)), 0)

    if c == 0:
        return [[0] for _ in DEPTHS]
    median = convert(np.median(logs))
    values = {median[2]}
    result = []
    for j in range(5):
        if j:
            m = 2 ** (j + 1)
            values.update(
                convert(logs[(q * len(logs) - 1) // m])[2] for q in range(1, m, 2)
            )
        result.append([[*median[:2], v] for v in sorted(values)])
    values.update(convert(t)[2] for t in logs)
    result.append([[*median[:2], v] for v in sorted(values)])
    return result


def inventory(data, paired, cfg, fit):
    keys, vocab, y, offsets = train_rows(data, paired, cfg, 10000)
    dec = Decoder(keys, vocab)
    if (
        json.loads(json.dumps([keys, vocab])) != [fit["keys"], fit["vocab"]]
        or digest(data / "program.npy")
        != read(data / "protocol.json")["files"]["program.npy"]
    ):
        raise ValueError("Dictionary mismatch")
    with np.load(data / "shapes.npz", allow_pickle=False) as s:
        seq = s["steps"][:, 0]
    lab = np.load(data / "program.npy", allow_pickle=False)
    idx = {k: i for i, k in enumerate(keys)}
    amounts = defaultdict(lambda: defaultdict(list))
    for (a, b), row in zip(itertools.pairwise(offsets), y.numpy(), strict=True):
        values = [v[j] for v, j in zip(vocab, row - dec.offsets[:-1], strict=True)]
        for k, t, r in label_row(keys, values, seq[a:b], lab[a:b]):
            amounts[row[idx[k]]][t].append(r)
    bank = fit["bank"]
    result = {}
    for h, entries in enumerate(bank):
        if set(amounts[h]) != {tuple(e[0]) for e in entries}:
            raise ValueError("Different vectors")
        result[h] = []
        for types, logs, count in entries:
            r = np.array(amounts[h][tuple(types)])
            if len(r) != count or np.median(r, axis=0).tolist() != logs:
                raise ValueError("Median changed")
            result[h].append(
                [catalog(c, column) for c, column in zip(types, r.T, strict=True)]
            )
    return dec, result


def nearest(values, v):
    if values[0] == 0:
        return 0
    return min(values, key=lambda x: abs(x[2] - (v or 0)))


def check_option(row, indices, positions, obj, truth, links):
    # For a given reference, the tolerance loss is monotone in absolute amount error.
    result = []
    for j, t in zip(indices, positions, strict=True):
        a, b, _ = obj["stitches"][j]
        ga, gb = links[j]["gt"]
        kind, donor, value, length = truth[pair(ga, gb)]
        direction = tuple(a if tuple(ga) == donor else b)
        candidates = []
        for level in row[t]:
            item = nearest(level, value)
            op = (
                ["seam_equal", a, b]
                if item == 0
                else [item[0], b if item[1] else a, a if item[1] else b, item[2]]
            )
            candidates.append(
                item
                if agreement(kind, value, length, op, direction).get("three")
                else None
            )
        result.append(candidates)
    return list(zip(*result, strict=True))


def analyze(items, sig, dec, bank, book, ref, i):
    _, d, old, _, prior, free, _topology, _cap, ceiling = items
    if not all(sig[k] == v for k, v in ceiling["input"].items()):
        raise ValueError("Wrong ceiling")
    s = ceiling["stats"]
    row = {
        "rank": i,
        "input": sig,
        "declared": s["declared"],
        "blocked": s["declared"] * (1 - s["bundle_three"]),
        "complete": s["complete"],
        "typed_side": s["typed_side"],
        "bundle_side": s["bundle_side"],
        "wins": {"typed": [0] * 6, "free": [0] * 6},
    }
    if not s["complete"]:
        return row
    obj = free["drawings"][free["owners"]["joint"]]["free"]["drawing"]["geometry"]
    stitches = obj["stitches"]
    links = prior["proof"]["initial"]["correspondence"]
    truth = expected(*reference(ref))
    plan = d["plans"]["joint"]
    groups = labels(dec, plan, bank, stitches)
    selected = {
        k: v[j] for k, v, j in zip(dec.keys, dec.vocab, plan["picks"], strict=True) if j
    }
    tags = named_keys(
        {k: v for k, v in selected.items() if len(k) == 1},
        {k: v for k, v in selected.items() if len(k) == 2},
        stitches,
    )
    ranks = [
        next(r for r, (x, y, _) in enumerate(bundle) if (x, y) == (a, b))
        for _, _, bundle, a, b in tags
    ]
    variants = {k: [[None] * len(stitches) for _ in DEPTHS] for k in row["wins"]}
    for h, ix, opts in groups:
        frozen = [old["rules"]["typed"][j] for j in ix]
        if opts.count(frozen) != 1:
            raise ValueError("Ambiguous emitted type")
        for opt, entry in zip(opts, book[h], strict=True):
            positions = [ranks[j] for j in ix]
            if [entry[t][0][0] for t in positions] != opt:
                raise ValueError("Changed vector order")
            samples = check_option(entry, ix, positions, obj, truth, links)
            for z, sample in enumerate(samples):
                if None in sample:
                    continue
                for k, lines in variants.items():
                    if k == "free" or opt == frozen:
                        for j, code in zip(ix, sample, strict=True):
                            lines[z][j] = code
    row["witnesses"] = {}
    for k, lines in variants.items():
        w = []
        for j, codes in enumerate(lines):
            if None in codes:
                continue
            if not score(truth, stitches, expand(obj, codes), links)["all"][
                "full_rule"
            ]:
                raise ValueError("Failed witness")
            row["wins"][k][j] = 1
            w.append([j, codes])
        row["witnesses"][k] = w
        a = row["wins"][k]
        if (
            a != sorted(a)
            or a[0] != s["typed" if k == "typed" else "bundle_three"]
            or a[-1] > row["typed_side" if k == "typed" else "bundle_side"]
        ):
            raise ValueError("Different bound")
    if np.any(np.array(row["wins"]["typed"]) > row["wins"]["free"]):
        raise ValueError("Supervision inversion")
    return row


def tables(rows):
    out = []
    for k in ("typed", "free"):
        for i, j in enumerate(DEPTHS):
            total = sum(r["wins"][k][i] for r in rows)
            available = sum(r["wins"][k][i] * r["declared"] for r in rows)
            rescued = sum(r["wins"][k][i] * r["blocked"] for r in rows)
            out.append(
                {
                    "types": k,
                    "resolution": j,
                    "n": len(rows),
                    "full_rule": total,
                    "declared": sum(r["declared"] for r in rows),
                    "on_declared": available,
                    "blocked": sum(r["blocked"] for r in rows),
                    "restored": rescued,
                }
            )
    return {"amount_resolution.csv": out}


def run(data, root, paired, refs, first, published):
    private(root)
    src = {k: inputs(root / k, "all", s) for k, s in SCRIPTS.items()}
    hashes = {k: digest(root / k / "all/done.json") for k in SCRIPTS}
    base = src["program_ceiling"][0]
    m = src["neutral_grade"][0]
    fit = root / "typed_fit/all/done.json"
    if not (
        hashes["program_ceiling"]
        == "d24ef817f2d4a1db6730d9bccdf1c10cfdf2b1cb419126293ee613ea19e3ef2c"
        and hashes["program_capacity"] == CAP
        and src["typed_draw"][0]["fit"] == digest(fit)
        and all(base["sources"][k] == hashes[k] for k in base["sources"] if k in hashes)
        and m["refs"] == digest(refs)
        and m["paired"] == digest(paired / "paired.json")
    ):
        raise ValueError("Changed controls")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "data": digest(data / "protocol.json"),
        "helpers": {
            **base["helpers"],
            **signature((*SCRIPTS.values(), "boundary_bundles", "train_typed_links")),
        },
        "sources": hashes,
        "plan": digest(Path("docs/amount-resolution.md")),
    }
    out = root / "amount_resolution"
    if published:
        prev, idx = inputs(out, "all", Path(__file__).stem)
        t = tables([checked(out, idx, i) for i in range(1, 501)])
        if prev != stamp or any(
            render(v) != (out / "all" / k).read_bytes()
            or render(v) != (Path("reports") / k).read_bytes()
            for k, v in t.items()
        ):
            raise ValueError("Changed tables")
        print("Verified amount resolution")
        return
    bank = read(fit)
    dec, book = inventory(data, paired, m, bank)
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        sig = {k: f[f"case_{i:03d}.json"] for k, (_, f) in src.items()}
        items = [checked(root / k, f, i) for k, (_, f) in src.items()]
        rows.append(analyze(items, sig, dec, bank["bank"], book, truth[i - 1], i))
    t = tables(rows)
    seal(out, stamp, rows, first, t)
    print(render(t["amount_resolution.csv"]).decode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
