"""Measure how per-copy waist support affects paired endpoint gaps."""

import argparse
import csv
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from complete_leg_routing import replay
from direct_gather_mode import finish
from draw_port_stream import checked
from hem_bridge_transfer import BridgeFixture, cloth_contact, waist_ids
from predict_stitch_program import digest, read, record_json
from route_inseams import Route, hems
from score_coupled_images import cohort
from score_stitch_program import reference
from seam_fragments import signature
from trace_gain_assembly import ARMS, prepare
from waist_clearance import readout, simulate
from waist_residuals import classify

from sewable.pipeline.body import load_obj_body
from sewable.pipeline.xpbd import XPBDConfig, build_constraints


def consensus(node, levels):
    _, index = np.unique(node, return_inverse=True)
    return (np.bincount(index, weights=levels) / np.bincount(index))[index]


class Shared(BridgeFixture):
    def initialize(self, cs, x):
        self.shared = consensus(cs.node[self.waist], self.level)
        return super().initialize(cs, x)

    def accept(self, x):
        x = Route.accept(self, x)
        level = self.level + min(self.steps / 200, 1.0) * (self.shared - self.level)
        x[self.waist, 1] = np.maximum(x[self.waist, 1], level)
        return x


def diagnose(x, m, body, cs, ids, static):
    check = readout(x, body, m, cs, hems(m), ids, static)
    extra = classify(m, cs, ids, x)
    if any(check[k] != extra[k] for k in ("gap_um", "remote")):
        raise ValueError("Geometry mismatch")
    contact = cloth_contact(x, m.faces, body)
    return {
        **check,
        "contact": contact,
        "strong": int(check["clean"] and not contact),
        **{k: extra[k] for k in ("bad_pairs", "bad_on_waist", "below_band")},
    }


def run(
    paired,
    refs,
    vec,
    common,
    base,
    grade,
    assembly,
    controls,
    route,
    study,
    avatar,
    transfer,
    out,
    first,
):
    meta, af = inputs(assembly, "all", "trace_gain_assembly")
    prev, rf = inputs(controls, "all", "check_gain_assembly")
    pm, _ = inputs(route, "all", "route_inseams")
    sm, sf = inputs(study, "all", "waist_clearance")
    tr, tf = inputs(transfer, "all", "hem_bridge_transfer")
    roots = (vec, common, base, grade)
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or prev["refs"] != digest(refs)
        or tr["study"] != digest(study / "all/done.json")
        or sm["route"] != digest(route / "all/done.json")
        or pm["controls"] != digest(controls / "all/done.json")
        or prev["assembly"] != digest(assembly / "all/done.json")
        or sm["avatar"] != digest(avatar)
        or meta["inputs"] != [digest(p / "all/done.json") for p in roots]
        or read(vec / "protocol.json")["paired"] != digest(paired / "paired.json")
        or any(
            digest(Path("sewable") / (k + ".py")) != v
            for k, v in meta["modules"].items()
        )
    ):
        raise ValueError("Source mismatch")
    locks = [
        inputs(p, "all", n)[1]
        for p, n in zip(
            roots,
            (
                "draw_panel_vectors",
                "project_common_start",
                "grade_panel_vectors",
                "grade_action_lookup",
            ),
            strict=True,
        )
    ]
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "transfer": digest(transfer / "all/done.json"),
            "helpers": signature(
                (
                    "hem_bridge_transfer",
                    "waist_residuals",
                    "waist_clearance",
                    "complete_leg_routing",
                    "trace_gain_assembly",
                    "route_inseams",
                )
            ),
        },
    )
    with (transfer / "all/hem_transfer.csv").open() as f:
        audit = {r["method"]: r for r in csv.DictReader(f) if r["frame"] == "239"}
    cfg = XPBDConfig.from_dict(meta["cfg"])
    i = meta["indices"][1]
    p, _ = reference(cohort(paired, refs)[i - 1])
    prep, _ = prepare(*(checked(p, h, i) for p, h in zip(roots, locks, strict=True)))
    body = load_obj_body(avatar, units="auto")
    rows = []
    files = {}
    for method in ("reference", *ARMS):
        if first and method not in ["reference", "post"]:
            continue
        ref = method == "reference"
        m = (
            replay(p, controls, "layout_2", rf)[0]
            if ref
            else replay(prep[method][0], assembly, "layout_2/" + method, af)[0]
        )
        path, hashes = (
            (study / "layout_2_mean_1.npz", sf)
            if ref
            else (transfer / (method + ".npz"), tf)
        )
        for file in (path, path.with_suffix(".json")):
            if digest(file) != hashes[file.name]:
                raise ValueError("Changed baseline")
        ids = waist_ids(m)
        cs = build_constraints(m, cfg)
        old = read(path.with_suffix(".json"))["converged"]
        with np.load(path, allow_pickle=False) as h:
            original = diagnose(h["final"], m, body, cs, ids, old)
        if any(
            int(audit[method][k]) != v
            for k, v in original.items()
            if k in audit[method]
        ):
            raise ValueError("Changed prior result")
        support = Shared(m, ids)
        support.initialize(cs, cs.x0)
        shift = round(1e6 * np.max(np.abs(support.shared - support.level)))
        if ref:
            np.testing.assert_array_equal(support.level, support.shared)
            revised = original.copy()
        else:
            path = out / (method + ".npz")
            static = simulate(path, m, body, cfg, support)
            for file in (path, path.with_suffix(".json")):
                files[file.name] = digest(file)
            with np.load(path, allow_pickle=False) as h:
                np.testing.assert_array_equal(
                    h["history"][list(h["frames"]).index(239)],
                    h["final"].astype(h["history"].dtype),
                )
                revised = diagnose(h["final"], m, body, cs, ids, static)
        for arm, value in [("individual", original), ("shared", revised)]:
            rows.append(
                {
                    "method": method,
                    "arm": arm,
                    "shift_um": shift if arm == "shared" else 0,
                    **value,
                }
            )
            print(rows[-1], flush=True)
    finish(out, "first" if first else "all", files, {"shared_waist.csv": rows})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in (
        "paired",
        "refs",
        "vec",
        "common",
        "base",
        "grade",
        "assembly",
        "controls",
        "route",
        "study",
        "avatar",
        "transfer",
        "out",
    ):
        ap.add_argument(name, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
