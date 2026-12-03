"""Compare actual generator-guided size edits and same-input length-only controls."""

import argparse
from collections import Counter
from pathlib import Path

from calibrate_external_sleeve_length import predict
from certify_rigid_sleeve_outlines import certify
from edit_matched_cap_intents import read
from edit_sleeve_from_generated_size import transfer_size
from localize_sleeve_damage import digest
from register_paired_sleeve_bodies import load_yaml
from score_generated_aipparel_sleeves import assess, mapped_outputs, observables
from test_external_sleeve_length_handoffs import lengthen, measurements
from test_shared_sleeve_reach_families import save

from sewable.core.pattern import load_garmentcode


def links(p):
    return Counter(tuple(sorted((s.a[0], s.b[0]))) for s in p.stitches)


def run(a):
    reg = read(a.roster / "registration.json")
    manifest = read(a.source / "input_manifest.json")
    targets = read(a.targets / "registered.json")
    assert (
        targets["registry"]
        == manifest["registry"]
        == digest(a.roster / "registration.json")
    )
    target_hash = {(r["history"], r["rank"]): r["target"] for r in targets["targets"]}
    out = read(a.generated / "pilot_outputs.json")
    params = read(a.calibration)["parameters"]
    rows = []
    for src, r in mapped_outputs(manifest, out):
        h, n, mode = src["history"], src["rank"], src["mode"]
        if r is None:
            rows.extend(
                {
                    "history": h,
                    "rank": n,
                    "mode": mode,
                    "method": m,
                    "status": "input_unavailable",
                }
                for m in (
                    ("given_target_reach",)
                    if a.given_target_reach
                    else (
                        "unchanged",
                        "aipparel",
                        "fixed_50",
                        "training_rule",
                        "generator_size",
                    )
                )
            )
            continue
        path = a.source / src["relative"]
        assert digest(path) == src["source_sha256"]
        source = read(path)
        tpath = a.targets / f"{h}{n}.json"
        assert digest(tpath) == target_hash[h, n]
        target = read(tpath)
        ref = load_garmentcode(target)
        orig = load_garmentcode(source)
        gid = reg["cases" if h == "gather" else "published_plain"][n - 1]["gid"]
        folder = a.dataset.joinpath(*gid.split("__"))
        arm = (
            10
            * load_yaml(folder / (folder.name + "_body_measurements.yaml"))["body"][
                "arm_length"
            ]
        )
        m = measurements(orig, arm)
        cap, _ = observables(orig, arm)
        paths = r["predicted_specifications"]
        assert len(paths) <= 1
        generated = None
        if paths:
            gpath = a.generated / paths[0]
            assert gpath.resolve().is_relative_to(a.generated.resolve())
            try:
                generated = read(gpath)
                load_garmentcode(generated)
            except (KeyError, TypeError, ValueError, IndexError, ZeroDivisionError):
                generated = None
        if a.given_target_reach:
            _, target_reach = observables(ref, arm)
            if not m or target_reach is None:
                raise ValueError("Expected both registered length landmarks")
            candidates = (
                ("given_target_reach", lengthen(source, arm, target_reach, "fraction")),
            )
        else:
            guided, info = (
                transfer_size(source, generated, arm)
                if generated is not None
                else (None, {"size_status": "missing_generation"})
            )
            fixed = trained = None
            if m:
                reach = m["right_sleeve_f"][0]
                fixed = lengthen(source, arm, reach + 50, "fraction")
                trained = lengthen(source, arm, predict(params, reach), "fraction")
            candidates = (
                ("unchanged", source),
                ("aipparel", generated),
                ("fixed_50", fixed),
                ("training_rule", trained),
                ("generator_size", guided),
            )
        for name, doc in candidates:
            entry = {
                "history": h,
                "rank": n,
                "mode": mode,
                "method": name,
                "source_cap_ratio": cap,
            }
            if name == "generator_size":
                entry.update(info)
            if doc is not None:
                metrics = assess(doc, target, arm)
                p = load_garmentcode(doc)
                metrics["same_panel_stitch_graph"] = int(links(p) == links(ref))
                metrics["same_source_stitch_graph"] = int(links(p) == links(orig))
                if a.rigid:
                    metrics["same_named_adjacency"] = int(
                        set(links(p)) == set(links(ref))
                    )
                    metrics.update(certify(p, ref, metrics["sleeve_diameter_lower_mm"]))
                entry.update(metrics)
            else:
                entry["status"] = "unavailable"
            rows.append(entry)
    save(a.scores, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "dataset",
        "roster",
        "source",
        "generated",
        "targets",
        "calibration",
        "scores",
    ):
        p.add_argument(k, type=Path)
    p.add_argument("--rigid", action="store_true")
    p.add_argument(
        "--given-target-reach",
        action="store_true",
        help="Diagnostic only: execute the measured target length on each registered source",
    )
    run(p.parse_args())
