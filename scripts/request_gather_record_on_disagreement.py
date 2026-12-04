"""Ask for a compact source record if the two drape estimators imply incompatible edits."""

import argparse
from copy import deepcopy
from functools import cache
from pathlib import Path

from audit_frozen_native_side_intents import SIDES, samples
from check_unilateral_source_collisions import replace_side
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import draft_design
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from replay_archived_sleeve_packet import decode, encode
from summarize_sleeve_material_repair import read as table
from test_published_single_gather_edits import atomic_table, metric
from test_source_relative_sleeve_substitution import relative
from test_unilateral_hidden_gather_amount import observed


def assess(a, rank, gid, design_hash, estimates):
    folder = a.data.joinpath(*gid.split("__"))
    cfg = folder / (folder.name + "_design_params.yaml")
    if digest(cfg) != design_hash:
        raise ValueError("Source design differs from enrollment")
    original = read(folder / (folder.name + "_specification.json"))
    design = load_yaml(cfg)["design"]
    leaves = [s["sleeve"]["connect_ruffle"] for s in (design["left"], design)]
    bounds = [v["range"] for v in leaves]
    declared = tuple(v["v"] for v in leaves)
    for leaf in leaves:
        leaf["v"] = 1.0
    idx = [q > 1 for q in declared].index(True)
    plain = (1.0, 1.0)

    @cache
    def draft(qs):
        d = deepcopy(design)
        for section, q in zip((d["left"], d), qs, strict=True):
            section["sleeve"]["connect_ruffle"]["v"] = q
        return draft_design(gid, folder, d)

    def increase(qs, i):
        return tuple(
            min(bounds[i][1], v + 0.05) if j == i else v for j, v in enumerate(qs)
        )

    neutral = relative(original, draft(declared), draft(plain))
    inc = replace_side(original, neutral, SIDES[idx]) if neutral is not None else None
    target = relative(original, draft(declared), draft(increase(declared, idx)))
    if a.cohort == "development" and inc != read(
        a.registry / f"r{rank:03}_{SIDES[idx]}.json"
    ):
        raise ValueError("Reconstructed deletion does not equal the frozen receipt")

    def execute(side, q):
        if not side or inc is None:
            return (None, None)
        i = SIDES.index(side)
        qs = tuple(float(q) if j == i else 1.0 for j in range(2))
        fixed = relative(inc, draft(plain), draft(qs))
        edited = (
            relative(fixed, draft(qs), draft(increase(qs, i)))
            if fixed is not None
            else None
        )
        return fixed, edited

    policies = {}
    correct = {}
    sides = {}
    for name in ("draped_panels", "draped_panels_ratio"):
        old = estimates.get((rank, name), {})
        side = old.get("selected", "")
        cuts = execute(side, old.get("q"))
        scores = [
            metric(doc, ref) for doc, ref in zip(cuts, (original, target), strict=True)
        ]
        for step, g in zip(("repair", "edit"), scores, strict=True):
            if old and (
                int(old[step]) != g["full"]
                or (
                    old[step + "_mm"]
                    and abs(float(old[step + "_mm"]) - g["sleeve_mm"]) > 1e-6
                )
            ):
                raise ValueError("Absolute or ratio replay changed")
        policies[name] = cuts
        correct[name] = int(all(g["full"] for g in scores))
        sides[name] = side

    absolute, paired = policies.values()
    gaps = []
    for x, y in zip(absolute, paired, strict=True):
        if x is None or y is None:
            gaps.append(None)
        else:
            values = [metric(x, y)["sleeve_mm"], metric(y, x)["sleeve_mm"]]
            gaps.append(max(values) if all(v is not None for v in values) else None)
    ask = (
        not sides["draped_panels"]
        or sides["draped_panels"] != sides["draped_panels_ratio"]
        or any(v is None or v > 3 for v in gaps)
    )
    ratios, flags = observed(original)
    word = encode("".join(str(int(v)) for v in flags), ratios, bounds, 8)
    archived = 0
    if word is not None:
        mask, q = decode(word, bounds, 8)
        cuts = execute(SIDES[mask.index("1")], q)
        archived = int(
            all(
                metric(doc, ref)["full"]
                for doc, ref in zip(cuts, (original, target), strict=True)
            )
        )
    return {
        "rank": rank,
        "request": int(ask),
        "repair_gap_mm": gaps[0],
        "edit_gap_mm": gaps[1],
        "absolute_joint": correct["draped_panels"],
        "ratio_joint": correct["draped_panels_ratio"],
        "archive_returned": int(word is not None),
        "archive_joint": archived,
        "conditional_joint": archived if ask else correct["draped_panels"],
    }


def run(a):
    reg = read(a.registry / "protocol.json")
    if a.cohort == "development":
        _, source = samples(a.clean)
        ids = list(source)
        cases = sorted(
            (c["rank"], ids[c["rank"] - 1], c["design_digest"])
            for c in reg["cases"].values()
            if c["side"] == "left"
        )
    else:
        cases = [(i, r["gid"], r["design"]) for i, r in enumerate(reg["roster"], 1)]
        coverage = table(a.scores.parent / "coverage.csv")
        if [int(r["rank"]) for r in coverage] != [i for i, _, _ in cases]:
            raise ValueError("Incomplete independent cohort")
    rows = table(a.scores)
    estimates = {(int(r["rank"]), r["method"]): r for r in rows}
    if len(estimates) != len(rows):
        raise ValueError("Repeated area estimate")
    if a.cohort == "development" and any(
        (i, "draped_panels_ratio") not in estimates for i, _, _ in cases
    ):
        raise ValueError("Incomplete development cohort")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "registry": digest(a.registry / "protocol.json"),
            "estimates": digest(a.scores),
            "script": digest(Path(__file__)),
            "tolerance_mm": 3,
        },
    )
    final = []
    for rank, gid, h in cases:
        dest = a.out / f"r{rank:03}.csv"
        if not dest.exists():
            atomic_table(dest, [assess(a, rank, gid, h, estimates)])
        final.extend(table(dest))
    atomic_table(a.out / "scores.csv", final)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", choices=("development", "independent"))
    for name in ("data", "registry", "scores", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--clean", type=Path)
    run(parser.parse_args())
