"""Choose which sleeve to preserve using one comparison with the original fullness."""

import argparse
import json
from functools import cache, partial
from pathlib import Path
from tempfile import TemporaryDirectory

from check_unilateral_source_collisions import replace_side, without_placements
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import native_spec
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from probe_program_cap_ambiguity import canonical
from register_paired_sleeve_bodies import load_yaml
from repair_mirrored_sleeve_sides import mirror, select_side
from semantic_sleeve_edit import emphasize
from summarize_complete_published_frozen import read as csvrows
from test_one_sided_sleeve_intent import side_evidence
from test_paired_release_grading import score
from test_published_plain_length_collisions import targets
from test_published_sleeves_frozen_v2 import roster
from test_shared_sleeve_reach_families import save
from transfer_archived_sleeve_cells import ratio

from sewable.core.pattern import load_garmentcode

PAIRS = {
    "below": (1.04, 1.08),
    "across": (1.05, 1.15),
    "above": (1.12, 1.16),
    "triangle_ac": (1.04, 1.16),
    "triangle_bc": (1.08, 1.16),
}
POLICIES = (
    "received",
    "conditional_class",
    "class_order",
    "fixed_bit",
    "adaptive_bit",
    "known_ratio",
    "measured_adaptive",
    "measured_1bit",
    "measured_2bit",
    "measured_4bit",
)


def decisions(evidence, source_q, measured):
    classes, ratios, whole = evidence
    low, high = sorted(ratios, key=ratios.get)
    separated = ratios[high] - ratios[low] > 1e-8
    split = classes[low] != classes[high]
    src_flag = source_q > 1
    flag = src_flag if split else whole
    yield "received", "average", whole, 0, None
    yield "conditional_class", select_side(classes, flag), flag, int(split), None
    choice = (high if src_flag else low) if separated else "average"
    yield "class_order", choice, src_flag, 1, None
    fixed_split = ratios[low] <= 1.10 < ratios[high]
    chosen = (high if source_q > 1.10 else low) if fixed_split else "average"
    yield "fixed_bit", chosen, classes.get(chosen, whole), 1, None
    threshold = (ratios[low] + ratios[high]) / 2
    chosen = (high if source_q > threshold else low) if separated else "average"
    yield "adaptive_bit", chosen, classes.get(chosen, whole), int(separated), None
    yield "known_ratio", chosen, src_flag, None, source_q
    for width in (0, 1, 2, 4):
        reference = measured
        if width:
            count = 1 << width
            cell = min(count - 1, max(0, int((measured - 1) * count / 0.2)))
            reference = 1 + (cell + 0.5) * 0.2 / count
        side = (high if reference > threshold else low) if separated else "average"
        method = f"measured_{width}bit" if width else "measured_adaptive"
        yield method, side, classes.get(side, whole), width or int(separated), None


def execute(obs, original, later, q, arm, folder):
    evidence = side_evidence(obs)
    cache = {}
    for method, choice, flag, bits, amount in decisions(
        evidence, q, ratio(canonical(original))
    ):
        key = (choice, flag, amount)
        if key not in cache:
            repaired = mirror(obs, choice)
            edited = repaired
            if flag and repaired is not None:
                cut, out = folder / "cut.json", folder / "edit.json"
                cut.write_text(json.dumps(repaired))
                emphasize(cut, arm, out, flag, authored_q=amount)
                edited = read(out)
                out.unlink()
            cache[key] = score(repaired, original), score(edited, later)
        a, b = cache[key]
        yield {
            "method": method,
            "chosen": choice,
            "selected": int(flag),
            "source_bits": bits,
            "left_ratio": evidence[1]["left"],
            "right_ratio": evidence[1]["right"],
            "repair": a["full"],
            "edit": b["full"],
            "joint": a["full"] * b["full"],
            "repair_sleeve_mm": a["sleeve_mm"],
            "edit_sleeve_mm": b["sleeve_mm"],
        }


def run(a):
    protocol = read(a.frozen / "protocol.json")
    if protocol["source"] != digest(a.study / "registration.json"):
        raise ValueError("Source roster changed")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "roster": protocol["source"],
            "pairs": {k: list(v) for k, v in PAIRS.items()},
            "code": digest(Path(__file__)),
            "mirror": digest(
                Path(__file__).with_name("repair_mirrored_sleeve_sides.py")
            ),
            "methods": list(POLICIES),
            "edit_increment": 0.05,
            "cap": 1.2,
            "fixed_threshold": 1.1,
        },
    )
    allrows = []
    for n, h, c, intervention in roster(a):
        if a.only and a.only != f"{n}_{h}":
            continue
        dest = a.out / f"{n:02}_{h}.csv"
        if not dest.exists():
            f = a.dataset.joinpath(*c["gid"].split("__"))
            cfg = f / (f.name + "_design_params.yaml")
            if digest(cfg) != c["design"]:
                raise ValueError("Source design changed")
            design = load_yaml(cfg)["design"]
            low, high = design["sleeve"]["connect_ruffle"]["range"]
            if design["left"]["enable_asym"]["v"] or low > 1 or high < 1.2:
                raise ValueError("Unsupported native sleeve family")
            arm = (
                10
                * load_yaml(f / (f.name + "_body_measurements.yaml"))["body"][
                    "arm_length"
                ]
            )
            native = cache(partial(native_spec, c["gid"], f))
            rows = []
            with TemporaryDirectory(dir=a.out) as td:
                folder = Path(td)
                for pair, (lo, hi) in {
                    "mixed": (1.0, c["truth"] if h == "gather" else intervention),
                    **PAIRS,
                }.items():
                    amounts = [lo, hi]
                    originals = [native(q) for q in amounts]
                    futures = [
                        native(min(1.2, round(q + 0.05, 12))) if q > 1 else native(1.0)
                        for q in amounts
                    ]
                    bounds = [
                        targets(*docs).get("rigid_common_lower_mm")
                        for docs in (originals, futures)
                    ]
                    for side, other in (("left", "right"), ("right", "left")):
                        inc = [
                            replace_side(originals[0], originals[1], side),
                            replace_side(originals[1], originals[0], other),
                        ]
                        ok = all(x is not None for x in inc)
                        flats = (
                            [without_placements(x) for x in inc] if ok else [None, None]
                        )
                        equal = ok and flats[0] == flats[1]
                        for i, q in enumerate(amounts):
                            if ok:
                                acts = execute(
                                    flats[0] if equal else flats[i],
                                    load_garmentcode(originals[i]),
                                    load_garmentcode(futures[i]),
                                    q,
                                    arm,
                                    folder,
                                )
                            else:
                                acts = [
                                    {"method": m, "repair": 0, "edit": 0, "joint": 0}
                                    for m in POLICIES
                                ]
                            for r in acts:
                                rows.append(
                                    dict(
                                        rank=n,
                                        enrollment=h,
                                        pair=pair,
                                        fuller_side=side,
                                        origin=("low", "high")[i],
                                        source_q=q,
                                        available=int(ok),
                                        same_flat=int(equal),
                                        repair_rigid_lower_mm=bounds[0],
                                        edit_rigid_lower_mm=bounds[1],
                                        **r,
                                    )
                                )
                temp = folder / "case.csv"
                save(temp, rows)
                temp.replace(dest)
        allrows.extend(csvrows(dest))
    if not a.only:
        with TemporaryDirectory(dir=a.out) as td:
            temp = Path(td) / "all.csv"
            save(temp, allrows)
            temp.replace(a.out / "all.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dataset", "study", "frozen", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--only")
    run(p.parse_args())
