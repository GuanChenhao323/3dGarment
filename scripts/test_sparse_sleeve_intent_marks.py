"""Test pre-damage sleeve intent marks when a receipt may already be correct."""

import argparse
from copy import deepcopy
from functools import cache
from itertools import combinations
from pathlib import Path

import scipy
from bound_ambiguous_native_histories import placed_separation
from derive_native_length_plateau import SLEEVE_SOURCE, sleeves
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import draft_design
from infer_received_sleeve_length import fit_length
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from probe_personalized_length_collision import canonical, observed_doc
from register_paired_sleeve_bodies import load_yaml
from screen_unselected_sleeve_collisions import ROSTER
from summarize_mixed_export_edits import read as table
from test_ambiguous_native_handoff import score
from test_personalized_ambiguous_edits import settings
from test_published_single_gather_edits import atomic_table

MASKS = ("plain", "left", "right", "both")


def decode(mark, receipt, scheme):
    if scheme == "receipt":
        return receipt
    if scheme == "symmetric" and mark == 0:
        # When a unilateral receipt could have been either symmetric original,
        # freeze the tie to plain. A sender cannot see the future damage.
        return "both" if receipt == "both" else "plain"
    return MASKS[mark]


def targets(cfg, mask, value, edit):
    if edit and mask == "both":
        design = settings(cfg, mask, value)
        for branch in (design["left"], design):
            slot = branch["sleeve"]["connect_ruffle"]
            slot["v"] = min(slot["range"][1], slot["v"] + 0.05)
        return design
    return settings(cfg, ("edit_" if edit else "") + mask, value)


def evaluate(data, item, rank, earlier):
    gid = item["gid"]
    folder = data.joinpath(*gid.split("__"))
    design = folder / (folder.name + "_design_params.yaml")
    body = folder / (folder.name + "_body_measurements.yaml")
    if digest(design) != item["design"]:
        raise ValueError("Enrolled design changed")
    cfg = load_yaml(design)["design"]

    @cache
    def cut(mask, value, edit=False):
        return draft_design(gid, folder, targets(cfg, mask, value, edit))

    @cache
    def grades(selected, fitted, truth, value):
        return [
            score(cut(selected, fitted, e), cut(truth, value, e)) for e in (False, True)
        ]

    pairs, commands = [], []
    for half in range(2):
        sample = [
            r
            for r in earlier
            if int(r["rank"]) == rank
            and int(r["half"]) == half
            and r["method"] == "fit"
        ]
        if len(sample) != 4 or {(r["receipt"], r["side"]) for r in sample} != {
            (r, s) for r in ("both", "plain") for s in ("left", "right")
        }:
            raise ValueError("Incomplete prior fit")
        (value,) = {float(r["private"]) for r in sample}
        for a, b in combinations(MASKS, 2):
            gaps = [
                placed_separation(cut(a, value, e), cut(b, value, e))
                for e in (False, True)
            ]
            pairs.append(
                {
                    "rank": rank,
                    "half": half,
                    "a": a,
                    "b": b,
                    "repair_mm": gaps[0],
                    "edit_mm": gaps[1],
                    "topology": int(None in gaps),
                    "incompatible": int(any(g is None or g > 6 for g in gaps)),
                }
            )
        for rx, receipt in enumerate(MASKS):
            received_cfg = targets(cfg, receipt, value, False)
            source_indices = [s for s in range(4) if (s ^ rx).bit_count() <= 1]
            replay_source = next(s for s in source_indices if s != rx)
            for source in source_indices:
                intervened = deepcopy(targets(cfg, MASKS[source], value, False))
                changed = source ^ rx
                if changed:
                    new_branch = received_cfg["left"] if changed == 1 else received_cfg
                    branch = intervened["left"] if changed == 1 else intervened
                    branch["sleeve"]["connect_ruffle"]["v"] = new_branch["sleeve"][
                        "connect_ruffle"
                    ]["v"]
                if intervened != received_cfg:
                    raise ValueError("Mask intervention altered another design setting")
                if source == replay_source:
                    replay = draft_design(gid, folder, intervened)
                    if canonical(observed_doc(replay, True)) != canonical(
                        observed_doc(cut(receipt, value), True)
                    ):
                        raise ValueError(
                            "One-side corruption did not reproduce the common receipt"
                        )
            if receipt in ("both", "plain"):
                (result,) = {r["inferred"] for r in sample if r["receipt"] == receipt}
                fitted = float(result) if result else None
            else:
                fitted, _ = fit_length(
                    cut(receipt, value), settings(cfg, receipt, None), body, gid
                )
            for source, truth in enumerate(MASKS):
                changes = (source ^ rx).bit_count()
                if changes > 1:
                    continue
                for scheme in ("receipt", "symmetric", "mask"):
                    mark = (
                        0
                        if scheme == "receipt"
                        or (scheme == "symmetric" and truth in ("both", "plain"))
                        else source
                    )
                    selected = decode(mark, receipt, scheme)
                    stages = []
                    if fitted is not None:
                        stages = grades(selected, fitted, truth, value)
                    commands.append(
                        {
                            "rank": rank,
                            "half": half,
                            "receipt": receipt,
                            "truth": truth,
                            "changed": changes,
                            "method": scheme,
                            "mark": mark,
                            "selected": selected,
                            "replay_source": MASKS[replay_source],
                            "fitted": fitted,
                            "repair_flat_mm": stages[0][1] if stages else None,
                            "repair_placed_mm": stages[0][2] if stages else None,
                            "edit_flat_mm": stages[1][1] if stages else None,
                            "edit_placed_mm": stages[1][2] if stages else None,
                            "joint": int(
                                bool(stages)
                                and all(
                                    ok and mm is not None and mm <= 3
                                    for ok, _, mm in stages
                                )
                            ),
                        }
                    )
    return pairs, commands


def run(a):
    plan = a.cohort / "protocol.json"
    frozen = read(a.prior / "protocol.json")
    if (
        digest(plan),
        frozen["cohort"],
        scipy.__version__,
        digest(Path(sleeves.__file__)),
    ) != (ROSTER, ROSTER, "1.14.1", SLEEVE_SOURCE):
        raise ValueError("Different source, edition or cohort")
    before = a.prior / "scores.csv"
    earlier = table(before)
    if len(earlier) != 128:
        raise ValueError("Incomplete precursor")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "prior": digest(before),
            "cohort": ROSTER,
            "rule": "Four source masks. All four receipts are allowed; at most one sleeve differs from the declared original. Known receipt mask, edition and body, unknown intended mask and private length. Edit all originally gathered sleeves by +0.05 capped at the source limit, leave plain sleeves intact. Reuse frozen pattern fits for symmetric receipts, apply the same fit to unilateral receipts. Compare trusting receipt, three source symbols merging symmetric sources with fixed tie to plain on unilateral receipt, and four original mask symbols. Compare native action separations at fixed true length; keep eight fixed garment-length groups separate.",
        },
    )
    all_pairs, all_commands = [], []
    for rank, item in enumerate(read(plan)["roster"], 1):
        pairs = a.out / f"pairs_{rank}.csv"
        cmds = a.out / f"commands_{rank}.csv"
        if not (pairs.exists() and cmds.exists()):
            p, c = evaluate(a.data, item, rank, earlier)
            atomic_table(pairs, p)
            atomic_table(cmds, c)
        all_pairs.extend(table(pairs))
        all_commands.extend(table(cmds))
    atomic_table(a.out / "pairs.csv", all_pairs)
    atomic_table(a.out / "scores.csv", all_commands)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "cohort", "prior", "out"):
        parser.add_argument(name, type=Path)
    run(parser.parse_args())
