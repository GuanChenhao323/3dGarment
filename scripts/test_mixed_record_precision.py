"""Ablate the flag source and use the spare bilateral packet bits on frozen receipts."""

import argparse
from pathlib import Path
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from sewable.core.sleeve_record import pack_sleeves, unpack_sleeves
from summarize_sleeve_material_repair import read as table
from test_mixed_missing_gathers import prepare_actions
from test_published_single_gather_edits import atomic_table
from test_unilateral_hidden_gather_amount import observed


def bilateral(ratios, bounds):
    ticks = [
        max(1, round(127 * (min(hi, max(1, r)) - 1) / (hi - 1)))
        for r, (_, hi) in zip(ratios, bounds, strict=True)
    ]
    packet = ((3 << 14) | (ticks[0] << 7) | ticks[1]).to_bytes(2, "big")
    word = int.from_bytes(packet, "big")
    return tuple(
        1 + ((word >> shift) & 127) * (hi - 1) / 127
        for shift, (_, hi) in zip((7, 0), bounds, strict=True)
    )


def run(a):
    plan = a.cohort / "protocol.json"
    q = a.queries / "scores.csv"
    if digest(plan) != read(a.queries / "protocol.json")["cohort"]:
        raise ValueError("Different source-query cohort")
    old = {(int(r["rank"]), r["arm"]): r for r in table(q) if r["method"] == "always"}
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        dict(
            cohort=digest(plan),
            queries=digest(q),
            implementation=digest(Path(__file__)),
            bilateral_width=7,
        ),
    )
    output = []
    for n, item in enumerate(read(plan)["roster"], 1):
        p = a.out / f"r{n:03}.csv"
        if not p.exists():
            rows = []
            for arm, received in (("plain", (1.0, 1.0)), ("both_1.50", (1.5, 1.5))):
                act = prepare_actions(a.data, item, received)
                amounts, flags = observed(act.source, fine=True)
                measured = "".join(str(int(f)) for f in flags)
                for kind, mask, ratios in (
                    ("measured", measured, amounts),
                    ("declared_flags", item["mask"], amounts),
                    ("declared_parameters", item["mask"], act.declared),
                ):
                    packet = pack_sleeves(mask, ratios, act.bounds)
                    for width in (6, 7):
                        pair = (
                            bilateral(ratios, act.bounds)
                            if width == 7 and mask == "11"
                            else unpack_sleeves(packet, act.bounds)
                        )
                        fix, edit = act.grade(pair)
                        if kind == "measured" and width == 6:
                            ref = old[n, arm]
                            if (
                                any(
                                    int(ref[k]) != v
                                    for k, v in (
                                        ("bytes", len(packet)),
                                        ("repair", fix["full"]),
                                        ("edit", edit["full"]),
                                    )
                                )
                                or abs(float(ref["edit_mm"]) - edit["sleeve_mm"]) > 1e-7
                            ):
                                raise ValueError(
                                    "Frozen source record failed to reproduce"
                                )
                        rows.append(
                            dict(
                                rank=n,
                                arm=arm,
                                method=f"{kind}_{width}",
                                source_mask=item["mask"],
                                selected=mask,
                                exact=int(mask == item["mask"]),
                                bytes=len(packet),
                                repair=fix["full"],
                                edit=edit["full"],
                                joint=fix["full"] * edit["full"],
                                repair_mm=fix["sleeve_mm"],
                                edit_mm=edit["sleeve_mm"],
                                cap_mm=edit["cap_mm"],
                                left_q=pair[0],
                                right_q=pair[1],
                            )
                        )
            atomic_table(p, rows)
        output.extend(table(p))
    atomic_table(a.out / "scores.csv", output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "cohort", "queries", "out"):
        p.add_argument(name, type=Path)
    run(p.parse_args())
