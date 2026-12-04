"""Separate side and amount errors by replaying matched interventions and quantized source rulers."""

import argparse
from pathlib import Path

import numpy as np
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from summarize_sleeve_material_repair import read as table
from test_mixed_missing_gathers import prepare_actions
from test_published_single_gather_edits import atomic_table
from test_unilateral_hidden_gather_amount import observed


def encode_reading(mask, ratios, bounds, bits):
    qs = []
    for bit, r, (lo, hi) in zip(mask, ratios, bounds, strict=True):
        if not lo <= 1 < hi:
            raise ValueError("Unsupported fullness range")
        if bit == "0":
            qs.append(1.0)
        else:
            reading = float(np.clip(r, 1.0, hi))
            if bits is not None:
                levels = (1 << bits) - 1
                tick = max(1, round((reading - 1.0) / (hi - 1.0) * levels))
                reading = 1.0 + tick * (hi - 1.0) / levels
            qs.append(reading)
    return tuple(qs)


def run(a):
    items = read(a.enrollment / "protocol.json")["roster"]
    replay = {int(r["rank"]): r for r in table(a.replay)}
    prior = {(int(r["rank"]), r["method"]): r for r in table(a.mixed)}
    if set(replay) != set(range(1, len(items) + 1)) or len(items) != 18:
        raise ValueError("Incomplete registered sources")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "enrollment": digest(a.enrollment / "protocol.json"),
            "mixed": digest(a.mixed),
            "replay": digest(a.replay),
            "script": digest(Path(__file__)),
            "action_library": digest(
                Path(__file__).with_name("test_mixed_missing_gathers.py")
            ),
        },
    )
    rows = []
    for n, item in enumerate(items, 1):
        dest = a.out / f"r{n:03}.csv"
        if not dest.exists():
            case = prepare_actions(a.data, item)
            baseline = replay[n]
            raw = prior[n, "drape_continuous"]
            true = item["mask"]
            chosen = baseline["selected"]
            if true != baseline["source"] or raw["mask"] != true:
                raise ValueError("Different source classification")
            q0 = tuple(float(baseline[k]) for k in ("left_q", "right_q"))
            qr = tuple(float(raw[k]) for k in ("left_q", "right_q"))
            side_only = tuple(
                v if t == "1" else 1.0 for v, t in zip(qr, true, strict=True)
            )
            if any(v <= 1 for v, t in zip(side_only, true, strict=True) if t == "1"):
                raise ValueError(
                    "No numerical proposal for an originally gathered side"
                )
            amount_only = tuple(
                q if a == b == "1" else v
                for v, q, a, b in zip(q0, case.declared, chosen, true, strict=True)
            )
            ratios, flags = observed(case.source)
            ruler_mask = "".join(str(int(t)) for t in flags)
            plans = {
                "disputed_bits": (q0, None),
                "correct_sides": (side_only, None),
                "correct_shared_amounts": (amount_only, None),
                "declared": (case.declared, None),
                "source_ruler": (
                    encode_reading(ruler_mask, ratios, case.bounds, None),
                    None,
                ),
            }
            for bits in (4, 6, 8):
                plans[f"source_ruler_{bits}bit"] = (
                    encode_reading(ruler_mask, ratios, case.bounds, bits),
                    2 + bits * ruler_mask.count("1"),
                )
            plans["declared_sides_ruler_8bit"] = (
                encode_reading(true, ratios, case.bounds, 8),
                2 + 8 * true.count("1"),
            )
            here = []
            for method, (qs, stored_bits) in plans.items():
                rp, ep = case.grade(qs)
                pred = "".join(str(int(v > 1)) for v in qs)
                old = (
                    baseline
                    if method == "disputed_bits"
                    else (prior[n, "registered"] if method == "declared" else None)
                )
                if old and (int(old["repair"]), int(old["edit"])) != (
                    rp["full"],
                    ep["full"],
                ):
                    raise ValueError("Archived action grades changed")
                if (
                    method == "declared"
                    and abs(rp["sleeve_mm"] - float(old["repair_mm"])) > 1e-6
                ):
                    raise ValueError("Registered cut changed")
                here.append(
                    {
                        "rank": n,
                        "source": true,
                        "method": method,
                        "selected": pred,
                        "source_ruler_mask": ruler_mask,
                        "side_exact": int(pred == true),
                        "record_bits": stored_bits,
                        "left_q": qs[0],
                        "right_q": qs[1],
                        "left_true": case.declared[0],
                        "right_true": case.declared[1],
                        "repair": rp["full"],
                        "edit": ep["full"],
                        "joint": rp["full"] * ep["full"],
                        "repair_mm": rp["sleeve_mm"],
                        "edit_mm": ep["sleeve_mm"],
                    }
                )
            atomic_table(dest, here)
        rows.extend(table(dest))
    atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "enrollment", "mixed", "replay", "out"):
        p.add_argument(name, type=Path)
    run(p.parse_args())
