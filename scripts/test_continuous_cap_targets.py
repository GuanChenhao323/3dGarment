"""Check whether one incoming sleeve cut supports executable intermediate gather amounts."""

import argparse
from pathlib import Path

import numpy as np
import yaml
from anchor_cap_repairs import anchored, select_span_candidate
from attribute_repair_support import valid_seams
from compare_visible_repairs import pair
from edit_matched_cap_intents import decode, read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from probe_cap_placement_evidence import native_draft, program_twins
from probe_program_cap_ambiguity import canonical
from score_repair_geometry import samples
from transfer_sleeve_witnesses import cap_edges

from sewable.gen.schema import constraints_text


def construct(raw, caps, arm, ratio, deadband_mm=3):
    if ratio == 1.2:
        return raw
    targets = {s: ratio * raw.edge(t).length() for s, t in caps}
    candidates = [
        anchored(raw, caps, True, True, span=span, target_lengths=targets, deadband_mm=deadband_mm)
        for span in ((arm, True, True), (None, False), None)
    ]
    return select_span_candidate(raw, caps, candidates)


def trial(row, dataset, deadband_mm=3):
    gid = row["id"]
    batch, body, sid = gid.split("__")
    path = dataset / batch / body / sid / (sid + "_body_measurements.yaml")
    if digest(path) != row["inputs"][1]:
        raise ValueError("Different body measurements")
    arm = 10 * yaml.safe_load(path.read_text())["body"]["arm_length"]
    _, _, gathered, _, damaged = program_twins(row, dataset)
    raw, _ = decode(damaged)
    caps = list(cap_edges(canonical(gathered)).values())
    if len(caps) != 4:
        raise ValueError("Incomplete sleeve interface")
    targets = {pair(*v) for v in caps}
    initial = samples(raw)
    rows = {}
    for ratio in (1.0, 1.05, 1.10, 1.15, 1.20):
        for task, coeff in (("repair", ratio), ("edit", ratio * 1.10)):
            source, graph = native_draft(row, dataset, coeff)
            ref, g = decode(source, constraints_text(source, graph))
            cut = construct(raw, caps, arm, coeff, deadband_mm)
            reference = samples(ref)
            xyz = samples(cut)
            stationary = np.linalg.norm(initial - reference, axis=1) <= 1e-6
            movement = np.linalg.norm(xyz - initial, axis=1)
            error = np.linalg.norm(xyz - reference, axis=1)
            before = valid_seams(raw, g)[0]
            native = valid_seams(ref, g)[0]
            after = valid_seams(cut, g)[0]
            actual = [ref.edge(s).length() for s, _ in caps]
            boundary_errors = [
                abs(cut.edge(s).length() - length)
                for (s, _), length in zip(caps, actual, strict=True)
            ]
            bad = int((movement[stationary] > 1).sum())
            collateral = len((native - targets) - after)
            rows[f"{ratio:.2f}/{task}"] = {
                "native_ratio": coeff,
                "native_lengths_mm": actual,
                "cap_errors_mm": boundary_errors,
                "native_targets_valid": targets <= native,
                "reference_seams_lost": collateral,
                "incoming_noncap_seams_lost": len((before - targets) - after),
                "stationary_moved": bad,
                "mean_boundary_mm": float(error.mean()),
                "max_boundary_mm": float(error.max()),
                "native_pass": bool(
                    max(boundary_errors) <= 3 and collateral == 0 and bad == 0
                ),
            }
    return {"id": gid, "rows": rows}


def run(a):
    ids = read(a.registration)["cases"]
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "source": digest(Path(__file__)),
            "roster": digest(a.registration),
            "cohort": digest(a.cohort / "summary.json"),
            "operator": digest(Path(__file__).with_name("anchor_cap_repairs.py")),
            "cap_operator": digest(Path(__file__).with_name("repair_cap_placement_pairs.py")),
            "deadband_mm": a.deadband_mm,
            "ratios": [1.0, 1.05, 1.10, 1.15, 1.20],
            "edit_factor": 1.10,
        },
    )
    cases = []
    for gid in ids:
        file = gid.split("__")[-1] + ".json"
        if not (a.out / file).exists():
            row = read(a.cohort / file)
            if row["id"] != gid:
                raise ValueError("Different CAD donor")
            record_json(a.out / file, trial(row, a.dataset, a.deadband_mm))
        c = read(a.out / file)
        if c["id"] != gid:
            raise ValueError("Different stored donor")
        cases.append(c["rows"])
    summary = {}
    for ratio in ("1.00", "1.05", "1.10", "1.15", "1.20"):
        pairs = [[c[ratio + "/" + t] for t in ("repair", "edit")] for c in cases]
        summary[ratio] = {
            "both_tasks": sum(all(v["native_pass"] for v in pair) for pair in pairs),
            "both_cap_lengths": sum(
                all(max(v["cap_errors_mm"]) <= 3 for v in pair) for pair in pairs
            ),
            "all_reference_caps_valid": sum(
                all(v["native_targets_valid"] for v in pair) for pair in pairs
            ),
        }
    record_json(a.out / "summary.json", {"eligible": len(cases), "by_ratio": summary})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("registration", "cohort", "dataset", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--deadband-mm", type=int, choices=(0, 3), default=3)
    run(p.parse_args())
