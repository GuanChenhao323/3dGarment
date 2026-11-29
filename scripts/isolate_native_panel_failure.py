"""Cross the changed panels on one failed repair and measure native assembly and seam checks."""

import argparse
import copy
import hashlib
import itertools
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml
from compare_visible_repairs import pair
from evaluate_contextual_seam_lengths import selected_rows
from prepare_recovered_drapes import record_json
from probe_collapsed_seams import native_mesh
from score_repair_geometry import samples
from sewable.core.pattern import load_garmentcode


def run(a):
    from attribute_repair_support import valid_seams
    from measure_secondary_gather_edit import decode

    ids = json.loads((a.study / "roster.json").read_text())["selected"]
    if len(ids) != 1:
        raise ValueError("Expected the preselected diagnostic garment")
    gid = ids[0]
    rid = gid + ":geo2con"
    sid = gid.split("__")[-1]
    c = selected_rows(a.clean, None, {rid})[rid]
    text = c["messages"][-1]["content"][0]["text"]
    clean, graph = decode(text, c["geometry_text"])
    ref = samples(clean)
    groups = {
        pair(*k): g for k, g in json.loads((a.study / sid / "groups.json").read_text())
    }
    outcome = json.loads((a.substitution / (sid + ".json")).read_text())["selected"]
    targets = {pair(*v["pair"]): k for k, v in outcome.items()}
    name = sid + "_specification.json"
    specs = {
        k: json.loads((a.study / sid / k / name).read_text())
        for k in ("raw", "generator", "named_edges")
    }
    base = specs["raw"]
    panels = base["pattern"]["panels"]
    start = load_garmentcode(base)
    previously_valid, _ = valid_seams(start, graph)
    resolution = yaml.safe_load(a.config.read_text())["sim"]["config"][
        "resolution_scale"
    ]
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "id": gid,
            "reopened_study": str(a.study),
            "source": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "config": hashlib.sha256(a.config.read_bytes()).hexdigest(),
            "arm_cad": {
                k: hashlib.sha256(json.dumps(s, sort_keys=True).encode()).hexdigest()
                for k, s in specs.items()
            },
        },
    )
    with TemporaryDirectory(dir=a.out) as work:
        path = Path(work) / name
        for method in ("generator", "named_edges"):
            candidate = specs[method]
            other = candidate["pattern"]["panels"]
            names = sorted(k for k in panels if panels[k] != other[k])
            if not names or len(names) > 4:
                raise ValueError(
                    "Unexpected number of changed panels in diagnostic case"
                )
            for flags in itertools.product((False, True), repeat=len(names)):
                chosen = [k for k, on in zip(names, flags, strict=True) if on]
                draft = copy.deepcopy(base)
                draft["pattern"]["panels"].update({k: other[k] for k in chosen})
                if all(flags) and draft != candidate:
                    raise ValueError("The change also modifies non-panel fields")
                digest = hashlib.sha256(
                    json.dumps(draft, sort_keys=True).encode()
                ).hexdigest()
                f = a.out / (digest + ".json")
                if not f.exists():
                    path.write_text(json.dumps(draft))
                    mesh = native_mesh(path, resolution)
                    q = load_garmentcode(draft)
                    valid, whole = valid_seams(q, graph)
                    errs = np.linalg.norm(samples(q) - ref, axis=1)
                    record_json(
                        f,
                        {
                            "mesh": mesh,
                            "boundary_mm": float(errs.mean()),
                            "lost": len(previously_valid - valid),
                            "whole": whole,
                            "targets": {k: p in valid for p, k in targets.items()},
                            "recovered": {
                                g: sum(k in valid for k, v in groups.items() if v == g)
                                for g in ("newly_failed_gather", "newly_failed_equal")
                            },
                        },
                    )
                record_json(
                    a.out
                    / (method + "_" + "".join(str(int(v)) for v in flags) + ".json"),
                    {"chosen": chosen, "geometry": digest},
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("study", "substitution", "config", "clean", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    run(p.parse_args())
