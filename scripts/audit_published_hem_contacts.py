"""Verify and localize native cold-drape self-intersections for a registered sleeve-length edit."""

import argparse
from pathlib import Path

import igl
from edit_matched_cap_intents import read
from inspect_matched_cap_drape_contacts import intersections, release_surface
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json


def audit(a):
    protocol = read(a.run / "protocol.json")
    if protocol["registry"] != digest(a.roster / "registration.json"):
        raise ValueError("Different published garment registry")
    gid = read(a.roster / "registration.json")["cases"][protocol["rank"] - 1]["gid"]
    original = a.data.joinpath(*gid.split("__"))
    result = {
        "rank": protocol["rank"],
        "protocol": digest(a.run / "protocol.json"),
        "published_original": release_surface(
            original, original / (original.name + "_sim.ply")
        ),
        "edited_drapes": {},
    }
    for name in a.methods or protocol["cuts"]:
        d = a.run / name
        (spec,) = d.glob("*_specification.json")
        if digest(spec) != protocol["cuts"][name]:
            raise ValueError("Cut hash differs")
        status = read(d / "assembly_metrics.json")
        if not status["completed"]:
            result["edited_drapes"][name] = {"completed": 0}
            continue
        sim = read(d / "0/drape.json")
        mesh = Path(sim["final_mesh"])
        if (
            not mesh.resolve().is_relative_to((d / "0").resolve())
            or digest(mesh) != read(d / "0/registered.json")["mesh"]
        ):
            raise ValueError("Unregistered drape")
        v, f = igl.read_triangle_mesh(str(mesh))
        labels = (
            mesh.with_name(mesh.stem + "_segmentation.txt").read_text().splitlines()
        )
        detail = intersections(v, f, labels)
        if detail["triangle_pairs"] != status["triangle_pairs"]:
            raise ValueError("Disagrees with original independent contact check")
        result["edited_drapes"][name] = dict(
            completed=1,
            static=sim["static"],
            frame=sim["frame"],
            self_count=sim["self_collisions"],
            body=sim["body_collisions"],
            mesh=digest(mesh),
            **detail,
        )
    record_json(a.out, result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "roster", "run", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--methods", nargs="+")
    audit(p.parse_args())
