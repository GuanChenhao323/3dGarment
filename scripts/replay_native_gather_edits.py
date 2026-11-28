"""Compare exported gather edits to interventions on original GarmentCode design parameters."""

import argparse
import copy
import hashlib
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import yaml
from assets.bodies.body_params import BodyParameters
from assets.garment_programs.meta_garment import MetaGarment
from prepare_recovered_drapes import record_json
from run_paired_drape import ROUTED_EDIT_METHODS
from scipy.optimize import brentq
from score_repair_geometry import samples

from sewable.core.pattern import load_garmentcode
from sewable.harvest.reinstantiate import _walk, harvest_design


def node(design, path):
    for k in path:
        design = design[k]
    return design


def declared(graph, short, long):
    matches = [
        c
        for c in graph.constraints
        if c.type in ("seam_equal", "ease", "gather")
        and {tuple(c.args["a"]), tuple(c.args["b"])} == {short, long}
    ]
    if (
        len(matches) != 1
        or matches[0].type != "gather"
        or matches[0].provenance != "harvested"
    ):
        return None
    c = matches[0]
    return (
        float(c.args["r"])
        if (tuple(c.args["a"]), tuple(c.args["b"])) == (long, short)
        else None
    )


def distances(a, b):
    d = np.linalg.norm(a - b, axis=1)
    return {"mae_mm": float(d.mean()), "max_mm": float(d.max())}


def topology(pattern):
    # Drafting can change the order in which independent stitches are enumerated.
    panels = {
        k: (p.endpoints, [e.kind for e in p.edges]) for k, p in pattern.panels.items()
    }
    pairs = Counter(tuple(sorted((s.a, s.b))) for s in pattern.stitches)
    return panels, pairs


def run_case(gid, study, dataset, vary, sweep=False):
    batch, body, sid = gid.split("__")
    source = dataset / batch / body / sid
    spec = source / (sid + "_specification.json")
    bp = source / (sid + "_body_measurements.yaml")
    yp = source / (sid + "_design_params.yaml")
    design = yaml.safe_load(yp.read_text())["design"]
    garment = load_garmentcode(spec)
    signature = topology(garment)

    def check_topology(p):
        if topology(p) != signature:
            raise ValueError("Panel edge indexing or stitch pairs changed")

    target = json.loads((study / sid / "reference_5" / "export.json").read_text())
    short, long = map(tuple, (target["short"], target["long"]))
    start = target["input_short_mm"]
    body_obj = BodyParameters(str(bp))

    def draft(d, b):
        return load_garmentcode(
            MetaGarment(sid, copy.deepcopy(b), copy.deepcopy(d)).assembly().spec
        )

    initial, graph = harvest_design(
        copy.deepcopy(design), bp, name=sid, fill_uncovered=False
    )
    factor = declared(graph, short, long)
    base_xy = samples(garment)
    out = {
        "id": gid,
        "target": target,
        "input_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (spec, bp, yp)
        },
        "program_factor": factor,
        "vary": vary,
        "local_sweep": sweep,
        "parameters": [],
        "screening": {},
        "solutions": [],
    }
    if topology(initial) != signature:
        out["unavailable"] = "original indexed panels or stitch pairs differ"
        return out
    out["replay"] = distances(samples(initial), base_xy)
    if (
        (not sweep and out["replay"]["max_mm"] > 1e-4)
        or factor is None
        or abs(factor - target["factor"]) > 0.001
    ):
        out["unavailable"] = "source geometry or program gather differs"
        return out
    baseline = draft(design, body_obj)
    check_topology(baseline)
    if distances(samples(baseline), samples(initial))["max_mm"] > 1e-6:
        out["unavailable"] = "instrumented and uninstrumented drafts differ"
        return out
    exported = {}
    for method in ROUTED_EDIT_METHODS:
        pair = []
        for delta in (0, 5):
            folder = study / sid / f"{method}_{delta}"
            meta = json.loads((folder / "export.json").read_text())
            if (
                any(
                    meta[k] != target[k]
                    for k in (
                        "id",
                        "stitch",
                        "short",
                        "long",
                        "factor",
                        "input_short_mm",
                    )
                )
                or meta["delta_mm"] != delta
            ):
                raise ValueError("Different exported request")
            p = load_garmentcode(folder / (sid + "_specification.json"))
            check_topology(p)
            pair.append((samples(p), meta["edit_accepted"], meta["propagated"]))
        exported[method] = pair
    status = Counter()
    program_outlines = {}

    def probe_parameter(path, value):
        if vary == "design":
            leaf = node(design, path)
            if not isinstance(leaf, dict) or leaf.get("type") != "float":
                return
            lo, hi = leaf["range"]
            if not lo <= value <= hi or hi <= lo:
                status["invalid_parameter_range"] += 1
                return
            low, high = (
                max(lo, value - 0.1 * (hi - lo)),
                min(hi, value + 0.1 * (hi - lo)),
            )
        else:
            low, high = 0.85 * value, 1.15 * value
        label = ".".join(path)
        out["parameters"].append(label)
        cache = {value: baseline}

        def changed(x):
            d = copy.deepcopy(design)
            b = copy.deepcopy(body_obj)
            if vary == "design":
                node(d, path)["v"] = float(x)
            else:
                b.params[path[0]] = float(x)
                b.eval_dependencies()
            return d, b

        def at(x):
            if x not in cache:
                candidate = draft(*changed(x))
                check_topology(candidate)
                cache[x] = candidate
            return cache[x]

        try:
            anchors = sorted({low, value, high})
            if sweep:
                anchors = sorted(
                    set(np.r_[np.linspace(low, value, 4), np.linspace(value, high, 4)])
                )
            lengths = []
            for x in anchors:
                try:
                    lengths.append(at(x).edge(short).length())
                except (
                    ArithmeticError,
                    ValueError,
                    RuntimeError,
                    KeyError,
                    IndexError,
                    AssertionError,
                    TypeError,
                ):
                    if not sweep:
                        raise
                    lengths.append(np.nan)

            def root(y):
                exact = [
                    x
                    for x, v in zip(anchors, lengths, strict=True)
                    if abs(v - y) <= 1e-7
                ]
                brackets = [
                    (a, b)
                    for a, b, f, g in zip(
                        anchors[:-1],
                        anchors[1:],
                        lengths[:-1],
                        lengths[1:],
                        strict=True,
                    )
                    if (f - y) * (g - y) < 0 and min(abs(f - y), abs(g - y)) > 1e-7
                ]
                if len(brackets) + len(exact) != 1:
                    return None
                if exact:
                    return exact[0]
                return brentq(
                    lambda x: at(x).edge(short).length() - y, *brackets[0], xtol=1e-10
                )

            x0 = (
                value
                if sweep and abs(at(value).edge(short).length() - start) <= 0.1
                else root(start)
            )
            x5 = root(start + 5)
            if x0 is None or x5 is None:
                status["no_unique_local_bracket"] += 1
                return
            points = []
            ratios = []
            for x, amount in ((x0, start), (x5, start + 5)):
                d, b = changed(x)
                q, g = harvest_design(d, b, name=sid, fill_uncovered=False)
                check_topology(q)
                if distances(samples(q), samples(at(x)))["max_mm"] > 1e-5 or abs(
                    q.edge(short).length() - amount
                ) > (0.1 if sweep else 0.001):
                    raise ValueError("Target length replay failed")
                ratios.append(declared(g, short, long))
                points.append(q)
            stable = all(r is not None and abs(r - factor) <= 1e-5 for r in ratios)
            if not sweep and not stable:
                status["declared_factor_changed"] += 1
                return
            p0, p5 = points
            diff = p5.edge(long).length() - p0.edge(long).length()
            u, v = samples(p0), samples(p5)
            program_outlines[label] = v
            errors = {}
            for method, ((e0, ok0, passed0), (e5, ok5, passed5)) in exported.items():
                errors[method] = {
                    "accepted_both": ok0 and ok5,
                    "propagated": passed0 and passed5,
                    "final": distances(e5, v)
                    if out["replay"]["max_mm"] <= 1e-4
                    else None,
                    "response": distances(e5 - e0, v - u),
                }
            out["solutions"].append(
                {
                    "parameter": label,
                    "value_original": value,
                    "value_0": x0,
                    "value_5": x5,
                    "long_response_mm": diff,
                    "achieved_short_mm": [q.edge(short).length() for q in points],
                    "declared_factors": ratios,
                    "preserved_program_factor": stable,
                    "original_factor_residual_mm": [
                        abs(q.edge(long).length() / factor - q.edge(short).length())
                        for q in points
                    ],
                    "response_error_on_short_line_mm": abs(diff / factor - 5),
                    "source_edit": distances(v, u),
                    "final_from_native": distances(v, base_xy),
                    "errors": errors,
                }
            )
            status["target_matched" if sweep else "exact_intervention"] += 1
        except (
            ArithmeticError,
            ValueError,
            RuntimeError,
            KeyError,
            IndexError,
            AssertionError,
            TypeError,
        ) as exc:
            status["program_or_topology_failure"] += 1
            out.setdefault("replay_errors", {})[label] = f"{type(exc).__name__}: {exc}"

    parameters = (
        _walk(design)
        if vary == "design"
        else (
            ((k,), v)
            for k, v in yaml.safe_load(bp.read_text())["body"].items()
            if not k.startswith("_") and type(v) in (int, float) and v > 0
        )
    )
    for path, value in parameters:
        probe_parameter(path, value)
    out["matched_path_separations"] = [
        {"paths": [a, b], **distances(program_outlines[a], program_outlines[b])}
        for a, b in combinations(program_outlines, 2)
    ]
    out["screening"] = dict(status)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("study", "dataset", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--limit", type=int)
    p.add_argument("--vary", choices=("design", "body"), default="design")
    p.add_argument(
        "--local-sweep",
        action="store_true",
        help="Check intermediate brackets and measure source responses even if the original factor changes",
    )
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    selection = json.loads((a.study / "selection.json").read_text())["selected"]
    ids = (a.study / "ids.txt").read_text().splitlines()
    if ids != [g.split(":")[0] for g in selection] or len(ids) != len(set(ids)):
        raise ValueError("Unexpected input roster")
    if a.limit is not None and not 1 <= a.limit <= len(ids):
        p.error("Limit outside roster")
    for gid in ids[: a.limit]:
        path = a.out / (gid.split("__")[-1] + ".json")
        if not path.exists():
            row = run_case(gid, a.study, a.dataset, a.vary, a.local_sweep)
            record_json(path, row)
            print(gid, len(row["solutions"]), row["screening"], flush=True)
        else:
            prior = json.loads(path.read_text())
            if (
                prior.get("vary", "design") != a.vary
                or prior.get("local_sweep", False) != a.local_sweep
                or prior["id"] != gid
            ):
                raise ValueError("Output contains a different intervention")
