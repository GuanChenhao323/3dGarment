"""Build nested joint numerical menus from training observations alone."""

import argparse
from pathlib import Path

import numpy as np
import torch
from audit_bundle_counts import vocabulary
from boundary_bundles import train_rows
from decode_boundary_bundles import Decoder
from dictionary_support import Samples
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from train_amount_selector import collect
from train_panel_rebalance import ORIGINAL

PLAN = Path("docs/compact-command-bank.md")
POLICIES = ("cover", "popular")
WIDTHS = (1, 2, 4, 8)


def select(samples, lengths, block=128):
    # Axis 0 is the candidate. Axis 1 is the training observation being covered.
    x = samples.values
    ids = np.sort(np.unique(x, axis=0, return_index=True)[1])
    if ids[0] != 0 or lengths.shape != x[1:].shape:
        raise ValueError("Missing first choice")
    n = len(lengths)
    hits = np.ones((len(ids), n), dtype=bool)
    for j, c in enumerate(samples.types):
        if not c:
            continue
        t = x[1:, j]
        for start in range(0, len(ids), block):
            idx = slice(start, start + block)
            e = abs(x[ids[idx], j, None] - t) * lengths[:, j] / (t + int(c < 3))
            hits[idx] &= e <= 3.0
    totals = hits.sum(axis=1)
    result = {}
    for policy in POLICIES:
        selected = [0]
        used = hits[0].copy()
        while len(selected) < min(8, len(ids)):
            gain = hits[:, ~used].sum(axis=1) if policy == "cover" else totals
            winner = max(
                (j for j in range(1, len(ids)) if j not in selected),
                key=lambda j: (gain[j], totals[j], -j),
            )
            selected.append(winner)
            used |= hits[winner]
        result[policy] = {
            "indices": [samples.source(ids[j]) for j in selected],
            "logs": samples.logs[ids[selected]].tolist(),
            "hits": [int(hits[selected[:w]].any(axis=0).sum()) for w in WIDTHS],
        }
    return result


def run(data, paired, root, replay):
    private(root)
    torch.set_num_threads(1)
    spec = root / "typed_fit"
    fit = spec / "all/done.json"
    if digest(fit) != ORIGINAL:
        raise ValueError("Wrong dictionary")
    m = read(fit)
    if digest(spec / "protocol.json") != m["source"]:
        raise ValueError("Changed settings")
    cfg = read(spec / "protocol.json")["original"]
    if (
        digest(data / "protocol.json") != cfg["data"]
        or digest(data / "program.npy")
        != read(data / "protocol.json")["files"]["program.npy"]
    ):
        raise ValueError("Wrong declarations")
    keys, vocab, y, offsets = train_rows(data, paired, cfg, 10000)
    if (keys, vocab) != vocabulary(m):
        raise ValueError("Changed bank")
    dec = Decoder(keys, vocab)
    with np.load(data / "shapes.npz", allow_pickle=False) as a:
        cases = collect(
            keys,
            vocab,
            y.numpy(),
            offsets,
            a["steps"],
            a["values"],
            np.load(data / "program.npy", allow_pickle=False),
        )
    rows = []
    piloted = 0
    for col, entries in enumerate(m["bank"]):
        for h, entry in enumerate(entries):
            types, mid, n = entry
            if any(types):
                logs = np.zeros((n, len(types)))
                sizes = np.zeros_like(logs)
                ix = None
                for j, c in enumerate(types):
                    if not c:
                        continue
                    ids, t, r = zip(*cases.pop((col, tuple(types), j)), strict=True)
                    if ix is not None and ix != ids:
                        raise ValueError("Crossed occurrences")
                    ix = ids
                    logs[:, j] = t
                    sizes[:, j] = r
                sample = Samples(entry, list(zip(ix, logs, strict=True)))
                res = select(sample, sizes)
                if piloted < 16 and n >= 2:
                    if res != select(sample, sizes, block=5):
                        raise ValueError("Chunk-dependent")
                    piloted += 1
                    if piloted == 16:
                        print("pilot", piloted, flush=True)
            else:
                if any(mid):
                    raise ValueError("Equality with amount")
                res = {
                    k: {"indices": [-1], "logs": [mid], "hits": [n] * 4}
                    for k in POLICIES
                }
            rows.append({"col": col, "class": h, "n": n, **res})
    if (
        piloted != 16
        or cases
        or len(rows) != 3207
        or sum(r["n"] for r in rows) != 181942
    ):
        raise ValueError("Incomplete fit")
    out = root / "compact_commands.json"
    result = {
        "rows": rows,
        "plan": digest(PLAN),
        "fit": ORIGINAL,
        "code": digest(Path(__file__)),
        "helpers": signature(
            (
                "train_amount_selector",
                "train_typed_links",
                "boundary_bundles",
                "dictionary_support",
                "train_reachable_vertex",
                "read_bundle_roles",
                "audit_bundle_counts",
            )
        ),
    }
    if replay:
        if read(out) != result:
            raise ValueError("Menu drift")
    else:
        record_json(out, result)
    print(len(rows), len(dec.keys), digest(out))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "paired", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--replay", action="store_true")
    run(**vars(p.parse_args()))
