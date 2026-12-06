"""Repeat the accepted target in a fresh solver process at identical native settings."""

import argparse
from pathlib import Path

import numpy as np
from assemble_external_arc_edit import all_caps
from assemble_external_sleeve_mounts import centers
from assemble_measured_sleeve_transfer import target
from assemble_missed_mixed_gather import inspect_cut, prepare_settings, store
from audit_published_hem_body_contacts import native_avatar
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from test_published_single_gather_edits import atomic_table
from trace_welded_sleeve_joins import compare, curves


def run(a):
    original, base = target(a)
    row = read(a.cohort / "protocol.json")["roster"][0]
    folder = a.data.joinpath(*row["gid"].split("__"))
    if (
        digest(folder / (folder.name + "_design_params.yaml")) != row["design"]
        or original.name != folder.name + "_specification.json"
    ):
        raise ValueError("Target does not match the first transfer garment")
    rep = store(a.out, folder.name, read(original))
    if (
        rep.resolve() == original.resolve()
        or rep.parent.name != original.parent.name
        or digest(rep) != digest(original)
    ):
        raise ValueError(
            "The repeat needs a separate copy of exactly the registered target"
        )
    sim = prepare_settings(a, folder)
    if digest(a.config) != base["settings"]:
        raise ValueError("Different simulation parameters")
    record_json(
        a.out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "solver": digest(sim),
            "settings": digest(a.config),
            "base_protocol": digest(a.assembly / "protocol.json"),
            "cut": rep.parent.name,
            "specification": digest(rep),
            "rule": "Repeat the byte-identical edit target with the same seed, body, material and release settings in a fresh work directory. Score only if both native solves pass the same motion and contact checks.",
        },
    )
    _, quality = inspect_cut(rep, a, sim, native_avatar(a.body), reader=all_caps)
    atomic_table(a.out / "quality.csv", [{"method": "target_repeat", **quality}])
    if quality["valid"]:
        a0, a1 = (curves(p, a.resolution, True) for p in (original, rep))
        atomic_table(
            a.out / "settled_joins.csv",
            list(compare(a0, a1, "settled", "target_repeat")),
        )
        c0, c1 = (centers(p, a.resolution, True) for p in (original, rep))
        if set(c0) != set(c1):
            raise ValueError("Different material panels")
        atomic_table(
            a.out / "settled_centers.csv",
            [
                {"panel": p, "center_mm": float(np.linalg.norm(c1[p] - v))}
                for p, v in c0.items()
            ],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in (
        "data",
        "cohort",
        "assembly",
        "reference",
        "system",
        "body",
        "texture",
        "out",
    ):
        p.add_argument(name, type=lambda x: Path(x).resolve())
    run(p.parse_args())
