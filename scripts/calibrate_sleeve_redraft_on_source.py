"""Score two drafting environments using the published source body before selecting one for another body."""

import argparse
from pathlib import Path

import scipy
from diagnose_graded_stitch_segmentation import trial
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import native_spec
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from test_paired_release_grading import score
from test_shared_sleeve_reach_families import save

from sewable.core.pattern import load_garmentcode


def candidate(c, dat):
    gid = c["gid"]
    folder = dat.joinpath(*gid.split("__"))
    sid = folder.name
    spec = folder / (sid + "_specification.json")
    if (
        digest(spec) != c["spec"]
        or digest(folder / (sid + "_design_params.yaml")) != c["design"]
    ):
        raise ValueError("Registered paper changed")
    return native_spec(gid, folder, c["truth"]), spec


def run(a):
    reg = a.study / "registration.json"
    paired = a.paired / "registration.json"
    refs, targets = read(reg)["cases"], read(paired)
    if targets["parent"] != digest(reg) or len(refs) != len(targets["cases"]):
        raise ValueError("Wrong paired release")
    a.out.mkdir(exist_ok=True, parents=True)
    record_json(
        a.out / "protocol.json",
        {
            "source": digest(reg),
            "target": digest(paired),
            "code": digest(Path(__file__)),
            "scipy": scipy.__version__,
            "selector": "fewest missing sleeve-side joins on source, then minimax upper distance of sleeve panels and their stitched tracks; ties choose current",
        },
    )
    rows = []
    for n, (src, dst) in enumerate(zip(refs, targets["cases"], strict=True), 1):
        if src["ordinal"] != dst["ordinal"] or src["truth"] != dst["truth"]:
            raise ValueError("Different source and target design")
        savepoint = a.out / f"rank{n}.json"
        if not savepoint.exists():
            pred_a, path_a = candidate(src, a.dataset)
            ref_a = load_garmentcode(read(path_a))
            first = trial(load_garmentcode(pred_a), ref_a)
            selector = [
                first["join_sleeve_missing"],
                max(first["outline_sleeve_high_mm"], first["join_sleeve_high_mm"]),
            ]
            pred_b, path_b = candidate(dst, a.dataset)
            # The target release is opened for scoring after freezing the selection features.
            ref_b = load_garmentcode(read(path_b))
            s = score(pred_b, ref_b)
            row = {
                "rank": n,
                "scipy": scipy.__version__,
                "missing_source_links": selector[0],
                "source_upper_mm": selector[1],
                "source_pass": score(pred_a, ref_a)["full"],
                "target_pass": s["full"],
                "target_status": s["status"],
                "target_sleeve_mm": s["sleeve_mm"],
                "target_cap_mm": s["cap_mm"],
            }
            record_json(savepoint, row)
        rows.append(read(savepoint))
    save(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dataset", "study", "paired", "out"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
