"""Register a sleeve-placement test without inspecting alternative repairs or outcomes."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import yaml
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from probe_program_cap_ambiguity import canonical
from sewable.core.pattern import load_garmentcode
from transfer_sleeve_witnesses import cap_edges


def classify(dataset, gid):
    folder = dataset.joinpath(*gid.split("__"))
    sid = folder.name
    spec = folder / (sid + "_specification.json")
    cut = load_garmentcode(read(spec))
    caps = list(cap_edges(canonical(cut)).values())
    if len(caps) != 4:
        return "missing_four_interfaces", {}
    if any(cut.edge(s).kind not in ("line", "quadratic", "cubic") for s, _ in caps):
        return "unsupported_cap_curve", {}
    if any(cut.edge(t).length() <= 0 or cut.edge(s).length() <= cut.edge(t).length() + 1e-6 for s, t in caps):
        return "no_bilateral_geometric_excess", {}
    params = folder / (sid + "_design_params.yaml")
    design = yaml.safe_load(params.read_text())["design"]
    left = design["left"] if design["left"]["enable_asym"]["v"] else design
    declared = [d["sleeve"]["connect_ruffle"]["v"] for d in (left, design)]
    if min(declared) <= 1:
        return "no_declared_bilateral_gather", {}
    return "eligible", {"spec_hash": digest(spec), "design_hash": digest(params),
                        "declared_left_right": declared,
                        "ratios": [cut.edge(s).length() / cut.edge(t).length() for s, t in caps]}


def next_roster(source, path, block):
    frozen = source["source_sha256"]["freeze_v2_len/sft.val.jsonl"]
    h = hashlib.sha256()
    first, ranked = set(), []
    with path.open("rb") as stream:
        for i, raw in enumerate(stream):
            h.update(raw)
            row = json.loads(raw)
            gid, name = row["id"], row["design_id"]
            if i < 500:
                first.add(name)
            elif "__default_body__" in gid and name not in first:
                rank = hashlib.sha256(("paired-seam-repair-v1/" + name).encode()).digest()
                ranked.append((rank, gid))
    ranked.sort()
    n = len(source["ids"])
    if h.hexdigest() != frozen or [gid for _, gid in ranked[:n]] != source["ids"]:
        raise ValueError("Frozen source or previously ranked roster changed")
    return [gid for _, gid in ranked[block*n:(block+1)*n]]


def run(a):
    prior = set()
    for path in a.exclude:
        old = read(path)
        prior.update(old["exploratory"] + old["heldout"])
    source = read(a.source)
    roster = next_roster(source, a.reserve_validation, a.reserve_block) if a.reserve_validation else source["ids"]
    ids = [item.split(":")[0] for item in roster]
    if len(ids) != len(set(ids)):
        raise ValueError("Non-unique source designs")
    status, native = {}, {}
    for gid in ids:
        if gid in prior:
            status[gid] = "prior_anchor_case"
            continue
        status[gid], details = classify(a.dataset, gid)
        if status[gid] == "eligible":
            native[gid] = details
    a.out.parent.mkdir(parents=True, exist_ok=True)
    protocol = {"source": digest(a.source), "exclude_protocols": [digest(x) for x in a.exclude],
                        "prior_count": len(prior), "pool": len(ids), "counts": dict(Counter(status.values())),
                        "status": status, "cases": list(native), "native": native,
                        "primary": "both fault histories recover the native source; count missing exact pairs as failures",
                        "contrast": "guide score alone versus guide then adjacent seam then upper; round to 8 decimals",
                        "secondary": "correct individual histories on donors with both exact pairs"}
    if a.reserve_validation:
        size = len(source["ids"])
        if len(roster) != size:
            raise ValueError("Incomplete reserve block")
        protocol.update(rank_range=[a.reserve_block*size+1, (a.reserve_block+1)*size],
                        primary="both inferred repairs recover native boundary within 3 mm in maximum distance on all eligible designs",
                        contrast="exact forward replay, then guide, seam, upper versus pure guide and pure seam",
                        secondary="both repairs leave all originally matched noncap seams within 3 mm")
        if a.reserve_block == 2:
            protocol["contrast"] = "distal endpoint candidate versus unchanged guide-then-seam selector; paired gains and losses"
        if a.reserve_block == 3:
            protocol["contrast"] = "retained near-uniform cubic controls versus distal and landmark/seam baseline on all donors"
        if a.reserve_block == 4:
            protocol.update(primary="all three histories pass native plain geometry, cap and protected joins",
                            contrast="preserve an admissible gathered predecessor versus ranking it by guides and joins",
                            secondary="native length-parameter aliases before the plain edit, using multipliers 0.8, 1, 1.05")
        if a.reserve_block == 7:
            protocol.update(primary="recover native boundary, cap and guarded joins on clean and six hidden-amount faults",
                            contrast="subdivision estimator versus retaining input, fixed 20 percent and supplied amount",
                            secondary="recover the unknown factor within 0.02 across both placements and three magnitudes")
        if a.reserve_block == 8:
            protocol.update(primary="both repair and 10 percent edit within 3mm of native outlines and cap lengths, retain guarded joins, no proper sleeve crossings",
                            contrast="four primary-interface editor versus connected-opening editor; supplied plain intent and same staged 20 percent midpoint predecessor",
                            secondary="paired gains and losses and any proper sleeve boundary crossings on either operation")
        if a.reserve_block == 9:
            protocol.update(primary="continuous native outline, cap lengths, joins and simple sleeves pass after both repair and edit on a same-seed source",
                            contrast="connected-opening baseline, legal length and cuff bounds, and one rounded reference dimension when a sleeve is at the drafting floor",
                            secondary="record how often a dimension is read, whether it resolves both tasks and any paired losses")
        if a.reserve_block == 10:
            protocol.update(primary="same design succeeds on repair and edit for both midpoint and upper damage; continuous outlines, cap lengths, joins and simple sleeves",
                            contrast="geometric placement baseline, adjacent seam mismatch and subdivision fractions rank the same inverse candidates",
                            secondary="trace gains and losses from recovered predecessor to emitted patterns; one rounded plain dimension available to each policy when clamped")
        if a.reserve_block == 6:
            protocol.update(primary="all three histories recover the native plain cut, cap lengths and protected joins",
                            contrast="fraction of the opening assigned to each stitch versus flat predecessor ranking; same two exported cuts",
                            secondary="stratify by presence of a subdivided opening; count all eligible garments")
        if a.reserve_block == 5:
            protocol.update(primary="native plain outline, cap lengths and guarded joins after all three input histories",
                            contrast="connected sleeve-opening redraft versus four primary-interface edits; identical source-order selection",
                            secondary="retain the drafting minimum versus midpoint of feasible longitudinal lengths")
    record_json(a.out, protocol)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "dataset", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--exclude", required=True, nargs="+", type=Path)
    parser.add_argument("--reserve-validation", type=Path)
    parser.add_argument("--reserve-block", type=int, choices=range(1,11), default=1)
    run(parser.parse_args())
