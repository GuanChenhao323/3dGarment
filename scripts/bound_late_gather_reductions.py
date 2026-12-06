"""Compare a fixed pre-edit record with a one-bit answer after a reduction is chosen."""

import argparse
from pathlib import Path

import numpy as np
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from probe_erased_amount_bin_edges import diagnostic
from summarize_mixed_export_edits import read as table
from test_ambiguous_native_handoff import score
from test_external_sleeve_mounts import placed_boundary
from test_gather_edit_sequence import states
from test_paired_release_grading import same_panel
from test_published_single_gather_edits import atomic_table

from sewable.core.pattern import load_garmentcode

COUNT = 257
STEP = 2**-16
BASE = 1 + 3 / 64


def source(index):
    return BASE + index * STEP


def check_actions(upper):
    # Every source pair i<j admits the SAME requested cutoff for both, namely source(i).
    # At the last action its targets are plain and the target indexed by the difference.
    for cutoff_index in range(COUNT - 1):
        cutoff = source(cutoff_index)
        for i in range(COUNT):
            k = max(0, i - cutoff_index)
            expected = 1.0 + k * STEP
            last = expected + 0.05 if k else 1.0
            if states(source(i), cutoff, upper) != (source(i), expected, last):
                raise ValueError(
                    "Native action settings do not factor by source-index difference"
                )


def write_chunks(out, name, indices, evaluate):
    rows = []
    for pos in range(0, len(indices), 16):
        block = indices[pos : pos + 16]
        path = out / f"{name}_{pos:03d}.csv"
        if not path.exists():
            atomic_table(path, [evaluate(i) for i in block])
        part = table(path)
        if [int(r["index"]) for r in part] != list(block):
            raise ValueError(f"Incomplete registered block {path}")
        rows.extend(part)
    atomic_table(out / (name + ".csv"), rows)


def run(a):
    frozen, bounds, cut = diagnostic(a)
    upper = bounds[1][1]
    evaluate(
        cut,
        upper,
        "right",
        a.out,
        {
            "base_protocol": digest(a.original / "protocol.json"),
            "receipt": frozen["receipt"],
        },
    )


def evaluate(cut, upper, side, out, provenance):
    check_actions(upper)
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            **provenance,
            "count": COUNT,
            "first_source": BASE,
            "step": STEP,
            "cutoffs": "all but the largest source value; decrement equals cutoff minus one",
            "fixed_receiver": "one deterministic response per receipt, mark and chosen reduction",
            "late_receiver": "repair at grid midpoint before the reduction; query survival, then use the midpoint positive residual or plain",
        },
    )

    def panels(q):
        p = load_garmentcode(cut(q))
        return [p.panels[f"{side}_sleeve_{half}"] for half in ("f", "b")]

    plain = panels(1.0)
    reference = [placed_boundary(p) for p in plain]

    def witness(k):
        final = 1.0 + k * STEP + 0.05
        target = panels(final)
        comparable = all(same_panel(p, t) for p, t in zip(plain, target, strict=True))
        mm = None
        if comparable:
            mm = max(
                float(np.linalg.norm(placed_boundary(p) - x, axis=1).max())
                for p, x in zip(target, reference, strict=True)
            )
        cut.cache_clear()
        return {
            "index": k,
            "pairs": COUNT - k,
            "active_target": final,
            "placed_gap_mm": mm,
            "incompatible": int(mm is not None and mm > 6),
        }

    write_chunks(out, "witness", range(1, COUNT), witness)
    middle = (COUNT - 1) // 2
    # Only receiver-side information enters these representatives. No amount is recorded.
    rep = {
        "repair": source(middle),
        "reduce": 1 + middle * STEP,
        "increase": 1 + middle * STEP + 0.05,
    }

    def evaluate_stage(stage, representative):
        fixed = cut(representative)
        plain_cut = cut(1.0)

        def query(i):
            reply = None if stage == "repair" else int(i > 0)
            target = source(i) if stage == "repair" else 1 + i * STEP
            if stage == "increase" and reply:
                target += 0.05
            candidate = plain_cut if reply == 0 else fixed
            ok, flat, placed = score(candidate, cut(target))
            cut.cache_clear()
            return {
                "index": i,
                "reply": reply,
                "target": target,
                "decoded": 1.0 if reply == 0 else representative,
                "pass": int(ok and placed is not None and placed <= 3),
                "flat_mm": flat,
                "placed_mm": placed,
            }

        write_chunks(out, stage, range(COUNT), query)

    for stage, representative in rep.items():
        evaluate_stage(stage, representative)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "cohort", "variable", "original", "out"):
        p.add_argument(name, type=Path)
    run(p.parse_args())
