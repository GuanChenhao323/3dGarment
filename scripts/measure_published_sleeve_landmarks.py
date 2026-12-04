"""Separate wrist placement, sleeve span and trace errors on the registered cold drapes."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from drape_adaptive_sleeve_handoff import curves
from drape_published_length_feedback import hems
from drape_transverse_sleeve_repair import read_tracks
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from measure_draped_cap_shape import fit, stations
from register_paired_sleeve_bodies import load_yaml
from score_released_routed_seams import curve_distance
from test_shared_sleeve_reach_families import save


def main(a):
    proto = read(a.run / "protocol.json")
    if (
        digest(a.config) != proto["config"]
        or digest(a.roster / "registration.json") != proto["registry"]
    ):
        raise ValueError("Changed roster or config")
    c = read(a.roster / "registration.json")["cases"][proto["rank"] - 1]
    folder = a.data.joinpath(*c["gid"].split("__"))
    sid = folder.name
    arm = (
        10 * load_yaml(folder / (sid + "_body_measurements.yaml"))["body"]["arm_length"]
    )
    ctx = SimpleNamespace(
        out=a.run, resolution=load_yaml(a.config)["sim"]["config"]["resolution_scale"]
    )
    states = {}
    for name, sha in proto["cuts"].items():
        d = a.run / name
        if not (d / "assembly_metrics.json").exists():
            continue
        p = d / (sid + "_specification.json")
        if digest(p) != sha:
            raise ValueError("Changed registered cut")
        previous = read(d / "assembly_metrics.json")
        if not previous["completed"]:
            continue
        cap, _ = curves(p, 0, ctx, None, True)
        mesh = Path(read(d / "0/drape.json")["final_mesh"])
        doc = read(p)
        with TemporaryDirectory(dir=a.run) as td:
            hem = read_tracks(doc, mesh, ctx.resolution, Path(td), hems(doc, arm))
        states[name] = (cap, hem, previous)
    ref_cap, ref_hem, _ = states["published_target"]
    keys = sorted(ref_cap)
    rows = []
    for name, (cap, hem, old) in states.items():
        rot, t = fit(
            np.vstack([stations(cap[k]) for k in keys]),
            np.vstack([stations(ref_cap[k]) for k in keys]),
        )
        local = []
        for k in keys:
            hc, cc = stations(hem[k]).mean(axis=0), stations(cap[k]).mean(axis=0)
            rh, rc = (
                stations(ref_hem[k]).mean(axis=0),
                stations(ref_cap[k]).mean(axis=0),
            )
            span = hc - cc
            ref_span = rh - rc
            local.append(
                {
                    "method": name,
                    "panel": k,
                    "valid_pair": old["valid_pair"],
                    "hem_mm": curve_distance(hem[k], ref_hem[k]),
                    "cap_mm": curve_distance(cap[k], ref_cap[k]),
                    "cap_aligned_hem_mm": curve_distance(hem[k] @ rot + t, ref_hem[k]),
                    "signed_vertical_drop_error_mm": ref_span[1] - span[1],
                    "span_distance_error_mm": abs(
                        np.linalg.norm(span) - np.linalg.norm(ref_span)
                    ),
                }
            )
        for key, oldkey in (("hem_mm", "four_hem_mm"), ("cap_mm", "four_cap_mm")):
            if not np.isclose(np.mean([r[key] for r in local]), old[oldkey], atol=1e-6):
                raise ValueError("Does not reproduce registered trace result")
        rows.extend(local)
    save(a.out, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "roster", "config", "run", "out"):
        p.add_argument(k, type=Path)
    main(p.parse_args())
