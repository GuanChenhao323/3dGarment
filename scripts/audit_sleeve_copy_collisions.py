"""Grade the consequence of a wrong copy and the sensitivity to short panel-checksum values."""

import argparse
import hashlib
from pathlib import Path

from audit_frozen_native_side_intents import SIDES
from edit_matched_cap_intents import read
from exchange_sleeve_refinements import author_record
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from summarize_mixed_export_edits import read as table
from test_mixed_missing_gathers import prepare_actions
from test_preserve_intact_sleeve import side_bytes
from test_published_single_gather_edits import atomic_table, metric
from test_source_relative_sleeve_substitution import relative
from sewable.core.sleeve_record import unpack_sleeves


def run(a):
    plan = a.cohort / "protocol.json"
    if read(a.study / "protocol.json")["cohort"] != digest(plan):
        raise ValueError("Incompatible native study")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "cohort": digest(plan),
            "study": digest(a.study / "scores.csv"),
            "code": digest(Path(__file__)),
            "seeds": 64,
            "widths": [4, 8],
            "perturbations": "identical to the frozen intact-sleeve trial",
        },
    )
    controls = table(a.study / "scores.csv")
    rows = []
    for n, item in enumerate(read(plan)["roster"], 1):
        if item["mask"] != "11":
            continue
        path = a.out / f"r{n:03}.csv"
        if not path.exists():
            by = {(r["arm"], r["method"]): r for r in controls if int(r["rank"]) == n}
            bounds, _, full = author_record(a.data, item)
            q = unpack_sleeves(full, bounds)
            src = prepare_actions(a.data, item)
            new = []
            for arm in sorted({arm for arm, _ in by}):
                exact = by[arm, "exact_match"]
                received = list(src.declared)
                if arm != "intact":
                    side = arm.split("_")[0]
                    i = SIDES.index(side)
                    if arm.endswith("_erased"):
                        received[i] = 1.0
                    else:
                        lo, hi = bounds[i]
                        received[i] = max(
                            lo,
                            min(
                                hi,
                                q[i]
                                + (0.45 if received[i] <= q[i] else -0.45)
                                * (hi - lo)
                                / 127,
                            ),
                        )
                act = prepare_actions(a.data, item, tuple(received))
                raw = [side_bytes(act.source, s) for s in SIDES]
                inc = [side_bytes(act.incoming, s) for s in SIDES]
                changed = [i for i in range(2) if raw[i] != inc[i]]
                if len(changed) != int(exact["changed_sides"]) or len(changed) > 1:
                    raise ValueError("Not the same single-side intervention")
                rp = metric(act.incoming, act.source)
                ed = metric(
                    relative(act.incoming, act.draft(q), act.draft(act.future(q))),
                    act.target,
                )
                keep = int(rp["full"] and ed["full"])
                gold = int(exact["joint"])
                for seed in range(-1, 64):
                    prefix = b"" if seed == -1 else b"sewable-tag-v1" + bytes([seed])
                    for bits in (4, 8):
                        alias = any(
                            hashlib.sha256(prefix + raw[j]).digest()[0] >> (8 - bits)
                            == hashlib.sha256(prefix + inc[j]).digest()[0] >> (8 - bits)
                            for j in changed
                        )
                        passed = keep if alias else gold
                        if (
                            seed == -1
                            and bits == 4
                            and (
                                passed != int(by[arm, "four_bit_tag"]["joint"])
                                or int(alias)
                                != int(by[arm, "four_bit_tag"]["changed_copied"])
                            )
                        ):
                            raise ValueError(
                                "Failed to reproduce archived tag decision and native endpoint"
                            )
                        new.append(
                            {
                                "rank": n,
                                "arm": arm,
                                "bits_per_side": bits,
                                "seed": seed,
                                "changed": len(changed),
                                "false_copy": int(alias),
                                "keep_receipt_joint": keep,
                                "exact_joint": gold,
                                "joint": passed,
                            }
                        )
            atomic_table(path, new)
        rows.extend(table(path))
    atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "cohort", "study", "out"):
        p.add_argument(name, type=Path)
    run(p.parse_args())
