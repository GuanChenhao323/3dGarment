"""Execute a source bit on the exact same flat receipt under its two possible histories."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from check_unilateral_source_collisions import replace_side, without_placements
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import native_spec
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from repair_mirrored_sleeve_sides import evaluate_mirrors
from summarize_complete_published_frozen import read as csvrows
from test_one_sided_sleeve_intent import side_evidence
from test_published_sleeves_frozen_v2 import roster
from test_shared_sleeve_reach_families import save

from sewable.core.pattern import load_garmentcode

POLICIES = (
    "unchanged",
    "trust_left",
    "trust_right",
    "received_ruler",
    "query_when_split",
    "source_ruler_bit",
    "declared_ratio",
)


def run(a):
    reg = read(a.frozen / "protocol.json")
    if digest(a.study / "registration.json") != reg["source"]:
        raise ValueError("Changed source roster")
    verified = {
        (int(r["rank"]), r["enrollment"], r["gathered_side"]): r
        for r in csvrows(a.collisions)
        if r["operation"] == "edit"
    }
    a.out.mkdir(exist_ok=True, parents=True)
    record_json(
        a.out / "protocol.json",
        {
            "study": reg["source"],
            "collision_scores": digest(a.collisions),
            "source": digest(Path(__file__)),
            "mirror": digest(
                Path(__file__).with_name("repair_mirrored_sleeve_sides.py")
            ),
            "policies": list(POLICIES),
        },
    )
    allrows = []
    for n, h, c, intervention in roster(a):
        dest = a.out / f"{n:02}_{h}.csv"
        if not dest.exists():
            f = a.dataset.joinpath(*c["gid"].split("__"))
            if digest(f / (f.name + "_design_params.yaml")) != c["design"]:
                raise ValueError("Changed source template")
            arm = (
                10
                * load_yaml(f / (f.name + "_body_measurements.yaml"))["body"][
                    "arm_length"
                ]
            )
            q = c["truth"] if h == "gather" else intervention
            plain = native_spec(c["gid"], f, 1.0)
            gather = native_spec(c["gid"], f, q)
            later = native_spec(c["gid"], f, min(q + 0.05, 1.2))
            rows = []
            for side, other in (("left", "right"), ("right", "left")):
                grade = verified[n, h, side]
                src_plain = replace_side(plain, gather, side)
                src_gather = replace_side(gather, plain, other)
                if grade["supported"] != "1" or src_plain is None or src_gather is None:
                    raise ValueError("Registered native pair unavailable")
                flat_plain, flat_gather = map(
                    without_placements, (src_plain, src_gather)
                )
                equal = flat_plain == flat_gather
                if equal != bool(int(grade["same_flat_native_sorted"])):
                    raise ValueError("Flat input equality changed")
                for label, cut, goal, obs, ratio in (
                    ("plain", plain, plain, flat_plain, 1.0),
                    ("gather", gather, later, flat_plain if equal else flat_gather, q),
                ):
                    actions = evaluate_mirrors(
                        obs,
                        side_evidence(obs),
                        load_garmentcode(cut),
                        load_garmentcode(goal),
                        arm,
                        label == "gather",
                        None,
                        (None, 0),
                        ratio,
                        a.out,
                        POLICIES,
                    )
                    for r in actions:
                        if r["method"] == "source_ruler_bit":
                            r["method"] = "always_declare"
                        rows.append(
                            dict(
                                rank=n,
                                enrollment=h,
                                gathered_side=side,
                                history=label,
                                same_flat=int(equal),
                                **r,
                            )
                        )
            with TemporaryDirectory(dir=a.out) as td:
                path = Path(td) / "scores.csv"
                save(path, rows)
                path.replace(dest)
        allrows.extend(csvrows(dest))
    if not (a.out / "all.csv").exists():
        save(a.out / "all.csv", allrows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dataset", "study", "frozen", "collisions", "out"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
