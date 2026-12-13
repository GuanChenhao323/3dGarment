"""Leave out one topology and role group at a time, and split the gather mode."""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from direct_gather_mode import finish
from permute_same_program import block, checked, inputs, records, target_of
from predict_stitch_program import digest, record_json


def run(paired, probe, source, out):
    _, files = inputs(probe, "all", "probe_receiver_context")
    groups = defaultdict(list)
    for i, v in enumerate(records(paired / "program.val.jsonl"), 1):
        key, facts = block(json.loads(target_of(v)), checked(probe, files, i))
        if facts:
            groups[key].append(facts)
    rows = []
    for mode in ("all", "other", "modal"):
        diffs = []
        rng = np.random.default_rng(1212)
        null = np.zeros((10000, 2))
        base = np.zeros(2)
        avg = np.zeros(2)
        for items in groups.values():
            if len(items) < 2:
                continue
            vals = np.asarray(items)
            n = len(vals)
            modal = (1 / vals[:, :, 2]).round(5) == 1.1
            keep = (
                modal
                if mode == "modal"
                else ~modal
                if mode == "other"
                else np.ones_like(modal)
            )
            gap = vals[:, None, :, 0] * np.abs(
                vals[:, None, :, 2] - vals[None, :, :, 3]
            )
            m = np.stack(
                (
                    ((gap <= 3) & keep[:, None, :]).sum(2),
                    (gap * keep[:, None, :]).sum(2),
                ),
                -1,
            )
            i = np.arange(n)
            aligned = m[i, i].sum(0)
            expected = m.sum((0, 1)) / n
            null += m[i, rng.random((10000, n)).argsort(1)].sum(1)
            base += aligned
            avg += expected
            if keep.sum() > 0:
                diffs.append(
                    [
                        int(keep.sum()),
                        aligned[0] - expected[0],
                        expected[1] - aligned[1],
                    ]
                )
        d = np.array(diffs)
        p = (1 + (np.abs(null - avg) >= np.abs(base - avg) - 1e-9).sum(0)) / 10001
        print(mode, len(d), d.sum(0), base, avg, p)
        if len(d) < 2:
            continue
        loo = d.sum(0) - d
        delta = loo[:, 2] / loo[:, 0]
        row = {
            "support": "val",
            "method": mode,
            "n": 500,
            "blocks": len(d),
            "seams": int(d[:, 0].sum()),
            "hits": int(base[0]),
            "null_hits_milli": round(1000 * avg[0]),
            "p_hit_ppm": round(1e6 * p[0]),
            "error_um": round(1000 * base[1] / d[:, 0].sum()),
            "null_error_um": round(1000 * avg[1] / d[:, 0].sum()),
            "p_error_ppm": round(1e6 * p[1]),
            "min_hit_gain_milli": round(1000 * loo[:, 1].min()),
            "max_hit_gain_milli": round(1000 * loo[:, 1].max()),
            "min_gain_um": round(1000 * delta.min()),
            "max_gain_um": round(1000 * delta.max()),
        }
        if mode == "all" and (
            row["seams"] != 228 or row["hits"] != 90 or row["null_hits_milli"] != 78364
        ):
            raise ValueError("Replay failed")
        rows.append(row)
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "probe": digest(probe / "all/done.json"),
            "source": digest(source / "all/done.json"),
            "code": digest(Path(__file__)),
        },
    )
    finish(out, "all", {}, {"summary.csv": rows})


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
