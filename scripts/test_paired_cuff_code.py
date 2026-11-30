"""Validate one compact fullness code on both avatars against independently redrafted cuts."""

import argparse
import csv
from copy import deepcopy
from pathlib import Path

import yaml
from assets.bodies.body_params import BodyParameters
from cuff_profile_code import codebook, encode, width
from edit_repaired_cuff_fullness import redraft_spec
from test_cuff_wrist_memory import MIN_CHANGE, dimensions, roster
from test_hidden_sleeve_length import solver_hash


def measure(sid, cfg, bodies):
    def draft(z, b, c):
        design = deepcopy(cfg)
        design["sleeve"]["cuff"]["top_ruffle"]["v"] = 1 / z
        return redraft_spec(sid, bodies[b], design, c)

    profiles = [
        (dimensions(redraft_spec(sid, b, cfg, 1))[0], 10 * b["wrist"]) for b in bodies
    ]
    rmin, rmax = cfg["sleeve"]["cuff"]["top_ruffle"]["range"]
    lo, hi = (
        1 / rmax,
        min(MIN_CHANGE / rmin, *(w / l for l, w in profiles)) * (1 - 1e-8),
    )
    if hi <= lo:
        return "no_common_interval", []
    zs = (lo, (lo + hi) / 2, hi)
    targets = {}
    hashes = [set(), set()]
    for z in zs:
        for b, p in enumerate(profiles):
            for c in (1.0, 0.95, MIN_CHANGE):
                spec = draft(z, b, c)
                l, v = dimensions(spec)
                if abs(l - p[0]) > 1e-5 or abs(v - width(z, p, c)) > 1e-5:
                    raise ValueError("Unexpected native width or opening")
                if c == 1:
                    hashes[b].add(solver_hash(spec))
                    if abs(v - p[1]) > 1e-5:
                        raise ValueError("Non-plateau starting width")
                else:
                    targets[z, b, c] = v
    if any(len(h) != 1 for h in hashes):
        return "different_original_files", []
    rows = []
    for bits in (0, 1, 2, 3):
        for arm in ("joint", "inverse", "ratio", "response0", "response1"):
            cells = codebook(lo, hi, profiles, bits, arm)
            if not 1 <= len(cells) <= 1 << bits:
                raise ValueError("Invalid message alphabet")
            bound = max(
                abs(width(z, p) - width(m, p))
                for a, m, e in cells
                for z in (a, e)
                for p in profiles
            )
            decoded = {z: cells[encode(z, cells)][1] for z in zs}
            physical = {}
            if arm == "joint" and bits == 2:
                for m in set(decoded.values()):
                    for b, p in enumerate(profiles):
                        v = dimensions(draft(m, b, MIN_CHANGE))[1]
                        if abs(v - width(m, p)) > 1e-5:
                            raise ValueError("Decoded parameter failed native replay")
                        physical[m, b] = v
            for b, p in enumerate(profiles):
                errors = [
                    abs(width(m, p, c) - targets[z, b, c])
                    for z, m in decoded.items()
                    for c in (0.95, MIN_CHANGE)
                ]
                if max(errors) > bound + 1e-5:
                    raise ValueError("Native error exceeds interval certificate")
                rows.append(
                    {
                        "bits": bits,
                        "arm": arm,
                        "body": b,
                        "queries": len(errors),
                        "symbols": len(cells),
                        "within_3mm": sum(e <= 3 for e in errors),
                        "max_native_error_mm": max(errors),
                        "joint_domain_bound_mm": bound,
                        "native_decoded_090": len(physical) // 2 if physical else 0,
                    }
                )
    return "scored", rows


def run(a):
    a.out.mkdir(exist_ok=False, parents=True)
    with (
        (a.out / "cohorts.csv").open("x", newline="") as f,
        (a.out / "errors.csv").open("x", newline="") as g,
    ):
        status = csv.writer(f)
        status.writerow(["cohort", "position", "status"])
        scores = None
        for cohort in ("broad", "replication", "fresh"):
            for pos, (batch, shape, sid) in roster(a.root, cohort, a.assembly, a.fresh):
                if shape != "default_body":
                    raise ValueError("Unexpected source")
                dirs = [a.data / batch / s / sid for s in (shape, "random_body")]
                cfg = [
                    yaml.safe_load((d / (sid + "_design_params.yaml")).read_text())[
                        "design"
                    ]
                    for d in dirs
                ]
                if cfg[0] != cfg[1]:
                    raise ValueError("Different paired designs")
                bodies = [
                    BodyParameters(str(d / (sid + "_body_measurements.yaml")))
                    for d in dirs
                ]
                outcome, rows = measure(sid, cfg[0], bodies)
                status.writerow([cohort, pos, outcome])
                for r in rows:
                    v = {"cohort": cohort, "position": pos, **r}
                    if scores is None:
                        scores = csv.DictWriter(g, list(v))
                        scores.writeheader()
                    scores.writerow(v)
                f.flush()
                g.flush()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("root", "assembly", "fresh", "data", "out"):
        p.add_argument(n, type=Path)
    run(p.parse_args())
