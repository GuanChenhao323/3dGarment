"""Replay a relative plain-sleeve repair and separate reach, sleeve contour and cap errors."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from adaptive_sleeve_handoff import arcs, restore, width
from archived_sleeve_ratio import joins
from bound_pattern_contour_distance import edge_bounds
from edit_matched_cap_intents import read
from edit_received_sleeve_fullness import edit_file
from edit_saved_sleeve_request import repair
from estimate_cap_fullness_from_surface import native_spec
from localize_sleeve_damage import digest
from register_paired_sleeve_bodies import load_yaml
from test_external_sleeve_length_handoffs import NAMES, measurements
from test_paired_release_grading import score
from test_shared_sleeve_reach_families import save
from test_source_relative_sleeve_substitution import relative

from sewable.core.pattern import load_garmentcode


def run(a):
    study = read(a.study / "registration.json")
    c = study["published_plain"][a.rank - 1]
    folder = a.data.joinpath(*c["gid"].split("__"))
    sid = folder.name
    src = folder / (sid + "_specification.json")
    if (
        digest(src) != c["spec"]
        or digest(folder / (sid + "_design_params.yaml")) != c["design"]
    ):
        raise ValueError("Changed source or program")
    source = read(src)
    proto = read(a.frozen / "protocol.json")
    if proto["source"] != digest(a.study / "registration.json"):
        raise ValueError("Different roster")
    rec = next(
        r
        for r in proto["cases"].values()
        if (r["rank"], r["history"], r["condition"]) == (a.rank, "plain", "substituted")
    )
    path = Path(rec["receipt"])
    if digest(path) != rec["paper_digest"]:
        raise ValueError("Changed donor")
    inc = relative(source, native_spec(c["gid"], folder, None), read(path))
    if inc is None:
        raise ValueError("Unsupported sleeve correspondence")
    ref = load_garmentcode(source)
    arm = (
        10 * load_yaml(folder / (sid + "_body_measurements.yaml"))["body"]["arm_length"]
    )
    m0 = measurements(ref, arm)
    caps = {s for s, _ in joins(ref)[1].values()}
    a.out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=a.out) as td:
        w = Path(td)
        receipt = w / "incoming.json"
        receipt.write_text(json.dumps(inc))
        bits = width(arcs(ref))
        msg = "0" * bits
        active = repair(receipt, msg, arm, w / "current.json", consistent=False)
        restore(receipt, msg, arm, w / "no_floor.json", consistent=False)
        m = m0["right_sleeve_f"][0]
        edit_file(
            receipt,
            w / "source_reach.json",
            arm,
            1.0,
            absolute=True,
            program_bounds=True,
            plain_reach_mm=round(m),
            project_evidence=True,
        )
        out = []
        edges = []
        for method in ("incoming", "current", "no_floor", "source_reach"):
            doc = read(w / (method + ".json"))
            pat = load_garmentcode(doc)
            g = score(doc, ref)
            ms = measurements(pat, arm)
            out.append(
                dict(
                    rank=a.rank,
                    method=method,
                    used_floor=active["floor"],
                    reference_right_reach_mm=m,
                    received_or_repaired_reach_mm=ms["right_sleeve_f"][0]
                    if ms
                    else None,
                    **g,
                )
            )
            for name in NAMES:
                p, q = pat.panels[name], ref.panels[name]
                for i, (e, f) in enumerate(zip(p.edges, q.edges, strict=True)):
                    lo, hi = edge_bounds(e, f, 0.025, 0)
                    v = np.array([e.start - f.start, e.end - f.end])
                    edges.append(
                        {
                            "rank": a.rank,
                            "method": method,
                            "panel": name,
                            "edge": i,
                            "kind": e.kind,
                            "is_cap": int((name, i) in caps),
                            "is_hem": int(set(p.endpoints[i]) == set(ms[name][3]))
                            if ms
                            else None,
                            "length_error_mm": e.length() - f.length(),
                            "min_contour_mm": lo,
                            "max_contour_mm": hi,
                            "endpoint_x_mm": max(abs(v[:, 0])),
                            "endpoint_y_mm": max(abs(v[:, 1])),
                        }
                    )
        if a.reference:
            with a.reference.open() as f:
                rows = [
                    r
                    for r in csv.DictReader(f)
                    if (r["rank"], r["history"], r["variant"], r["stage"])
                    == (str(a.rank), "plain", "source_model", "repair")
                ]
            if len(rows) != 1 or any(
                not np.isclose(float(rows[0][k]), float(out[1][k]), atol=1e-6)
                for k in ("full", "sleeve_mm", "other_mm", "cap_mm", "lost")
            ):
                raise ValueError("Cannot reproduce archived geometry")
        save(a.out / "methods.csv", out)
        save(a.out / "edges.csv", edges)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "study", "frozen", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--rank", type=int, required=True)
    p.add_argument("--reference", type=Path)
    run(p.parse_args())
