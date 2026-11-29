"""Apply the frozen collateral-seam criterion to an exact native repair."""

import argparse
from pathlib import Path

from attribute_repair_support import valid_seams
from compare_visible_repairs import pair
from edit_matched_cap_intents import decode, read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from probe_cap_placement_evidence import program_twins
from probe_program_cap_ambiguity import canonical
from transfer_sleeve_witnesses import cap_edges

from sewable.gen.schema import constraints_text


def audit(row, dataset):
    plain, graph, gathered, _, damaged = program_twins(row, dataset)
    raw, _ = decode(damaged)
    native, g = decode(plain, constraints_text(plain, graph))
    before = valid_seams(raw, g)[0]
    after = valid_seams(native, g)[0]
    caps = {pair(*edge) for edge in cap_edges(canonical(gathered)).values()}
    if not caps <= after or caps & before:
        raise ValueError("Invalid matched cap history")
    lost = [
        {
            "seam": k,
            "damaged_mm": [raw.edge(e).length() for e in k],
            "native_mm": [native.edge(e).length() for e in k],
        }
        for k in sorted(before - after)
    ]
    return {"id": row["id"], "lost": lost}


def run(a):
    cases = read(a.edits / "paired_tasks.json")["methods"]["placement"]["cases"]
    if read(a.decisions)["cohort"] != digest(a.cohort / "summary.json"):
        raise ValueError("Mismatched cohort")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "source": digest(Path(__file__)),
            "cohort": digest(a.cohort / "summary.json"),
            "eligible": digest(a.edits / "paired_tasks.json"),
            "decisions": digest(a.decisions),
        },
    )
    losses = {}
    for gid in cases:
        file = gid.split("__")[-1] + ".json"
        result = a.out / file
        if not result.exists():
            record_json(result, audit(read(a.cohort / file), a.dataset))
        r = read(result)
        if r["id"] != gid:
            raise ValueError("Mismatched native repair")
        if r["lost"]:
            losses[gid] = len(r["lost"])
    record_json(
        a.out / "summary.json",
        {
            "eligible": len(cases),
            "designs_with_losses": losses,
            "seams_lost": sum(losses.values()),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("cohort", "edits", "decisions", "dataset", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    run(p.parse_args())
