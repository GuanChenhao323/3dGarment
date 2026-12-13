"""Intervene on vertical support only after replaying the original zero-gravity state."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_alterations import SOURCES, prepare
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from drape_alterations import cases, snapshot
from draw_port_stream import checked
from export_alterations import recover
from predict_stitch_program import digest, read, record_json
from score_rule_recovery import materialize
from seam_fragments import signature

from sewable.gen.stitch_program import compact
from sewable.pipeline.body import procedural_body
from sewable.pipeline.mesh import mesh_pattern
from sewable.pipeline.place import place_metadata
from sewable.pipeline.xpbd import XPBDConfig, build_constraints

EXTRA = (
    "audit_alterations",
    "replay_alterations",
    "export_alterations",
    "drape_alterations",
    "score_drape_alterations",
)


class Support:
    def __init__(self, ids, substeps):
        self.ids = ids
        self.substeps = substeps
        self.count = 0
        self.chosen = None

    def initialize(self, cs, x):
        return x

    def accept(self, x):
        self.count += 1
        if self.count == 40 * self.substeps:
            y = x[self.ids, 1]
            self.chosen = self.ids[y >= y.max() - 0.020]
            self.height = x[self.chosen, 1].copy()
        elif 40 * self.substeps < self.count <= 140 * self.substeps:
            x = x.copy()
            x[self.chosen, 1] = self.height
        return x


def boundary(mesh):
    sewn = {a for x, y, _ in mesh.stitch_refs for a in (x, y)}
    return np.array(
        sorted(
            {int(i) for k, v in mesh.edge_vertices.items() if k not in sewn for i in v}
        ),
        dtype=int,
    )


def measure(q, body, cfg, old, file, slot, out, stem):
    from sewable.pipeline.xpbd_warp import simulate_warp

    mesh = mesh_pattern(q, 25.0, use_triangle=True)
    mesh.x = place_metadata(mesh, q)
    node = build_constraints(mesh, cfg).node
    with np.load(file, allow_pickle=False) as saved:
        for k, v in (
            ("faces", mesh.faces),
            ("start", mesh.x),
            ("rest", mesh.rest_2d),
            ("node", node),
            ("pairs", np.vstack(mesh.seam_pairs)),
            ("offsets", np.cumsum([0] + list(map(len, mesh.seam_pairs)))),
        ):
            np.testing.assert_array_equal(saved[k], v)
        ref = saved["closed"]
    ids = boundary(mesh)
    if not len(ids):
        raise ValueError("No unsewn boundary")
    filt = Support(ids, cfg.substeps)
    states = {}

    def capture(frame, x, info):
        if frame == 39:
            np.testing.assert_allclose(x, ref, atol=1e-4, rtol=0)
        if frame == 139:
            states["held"] = x.copy()
            np.testing.assert_allclose(
                x[filt.chosen, 1], ref[filt.chosen, 1], atol=1e-4, rtol=0
            )
        return False

    res = simulate_warp(mesh, body, cfg, callback=capture, step_filter=filt)
    if res.frames_simulated != 240 or filt.count != 240 * cfg.substeps:
        raise ValueError("Short simulation")
    states["released"] = res.final
    path = out / (stem + ".npz")
    np.savez_compressed(path, **states, chosen=filt.chosen)

    def describe(v):
        return {
            "below": int(v["top"] < 0),
            "top_um": round(v["top"] * 1000),
            "inside": int(v["inside"] > 0),
            "crossing": int(v["nonlocal_pairs"] > 0),
            "closed": int(v["gap_max"][slot] <= 3),
            "gap_um": round(v["gap_max"][slot] * 1000),
            "strain_ppm": round(v["strain"][slot] * 1e6),
        }

    stats = {"original": describe(old["states"]["final"])}
    for stage, x in states.items():
        stats[stage] = describe(snapshot(x, mesh, body, node))
    return {"stats": stats, "held_nodes": len(filt.chosen), "arrays": digest(path)}


def load(root, h, name):
    if h[name] != digest(root / name):
        raise ValueError("Changed state")
    return read(root / name)["result"]


def selected(root, h):
    found = {True: 0, False: 0}
    for i in range(1, 501):
        if f"case_{i:03d}.json" not in h:
            continue
        z = checked(root, h, i)
        b = load(root, h, z["base"])
        if b["states"]["closed"]["top"] >= 1200:
            continue
        for j, ev in enumerate(z["events"]):
            key = bool(ev["feasible"])
            if found[key] < 2:
                found[key] += 1
                yield i, j, z
                break
        if min(found.values()) == 2:
            return
    raise ValueError("Missing strata")


def report(rows):
    table = []
    for label, group in (
        ("all", rows),
        ("within", [r for r in rows if r["feasible"]]),
        ("outside", [r for r in rows if not r["feasible"]]),
    ):
        if not group:
            continue
        for phase in ("original", "held", "released"):
            z = [r["stats"][phase] for r in group]
            table.append(
                {
                    "support": label,
                    "state": phase,
                    "n": len(z),
                    **{
                        k: sum(t[k] for t in z)
                        for k in ("below", "inside", "crossing", "closed")
                    },
                    "median_gap_um": round(float(np.median([t["gap_um"] for t in z]))),
                    "median_strain_ppm": round(
                        float(np.median([t["strain_ppm"] for t in z]))
                    ),
                }
            )
    return {"closure.csv": table}


def run(roots, out, first):
    names = (*SOURCES, *EXTRA)
    mm, h = zip(
        *(inputs(p, "all", k) for p, k in zip(roots, names, strict=True)), strict=True
    )
    hashes = [digest(p / "all/done.json") for p in roots]
    root = roots[-2]
    cfg = XPBDConfig.from_yaml(
        "configs/xpbd_default.yaml",
        backend="warp",
        device="cpu",
        frame_cap=240,
        stop_at_static=False,
        time_cap_s=300.0,
    )
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or mm[-5]["inputs"] != hashes[:-5]
        or [m["source"] for m in mm[-4:-1]] != hashes[-5:-2]
        or mm[-1]["source"] != digest(root / "protocol.json")
        or read(roots[-1] / "all_rows.json")["input"] != hashes[-2]
        or digest(roots[-1] / "all_rows.json") != h[-1]["all_rows.json"]
        or compact(mm[-2]["config"]) != compact(cfg.to_dict())
        or any(
            digest(Path("sewable/pipeline") / (k + ".py")) != v
            for k, v in mm[-2]["modules"].items()
        )
    ):
        raise ValueError("Unpaired simulation")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {**mm[-2]["helpers"], **signature(names)},
            "inputs": hashes,
            "modules": mm[-2]["modules"],
            "config": mm[-2]["config"],
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = {} if first else inputs(out, "first", "probe_drape_support")[1]
    files = {}
    rows = []
    body = procedural_body()
    for i, j, z in selected(root, h[-2]):
        f = f"case_{i:03d}.json"
        name = f"support_{i:03d}"
        arrays = name + ".npz"
        ev = z["events"][j]
        if f in pilot:
            r = checked(out, pilot, i)
            if (
                r["edit"] != j
                or r["arrays"] != digest(out / arrays)
                or r["arrays"] != pilot[arrays]
            ):
                raise ValueError("Pilot changed")
        else:
            seq = [checked(d, v, i) for d, v in zip(roots[:-2], h[:-2], strict=True)]
            hh = [v[f] for v in h[:-2]]
            if (
                z["input"] != hh[-1]
                or seq[-1]["input"] != hh[-2]
                or seq[-2]["input"] != hh[-3]
                or seq[-3]["input"] != hh[:-3]
            ):
                raise ValueError("Wrong input")
            entries, _ = materialize(*seq[:7])
            _, p, rules = prepare(entries["separate"], *seq[7:-3])
            req = list(cases(seq[-2], seq[-1]))[j]
            if any(req[k] != ev[k] for k in ("stitch", "side", "feasible")):
                raise ValueError("Wrong request")
            q = recover(p, rules, req)
            old = load(root, h[-2], ev["result"])
            path = (root / ev["result"]).with_suffix(".npz")
            if not digest(path) == old["mesh"] == h[-2][path.name]:
                raise ValueError("Wrong mesh")
            r = {
                "rank": i,
                "source": stamp,
                "input": h[-2][f],
                "edit": j,
                "feasible": int(ev["feasible"]),
                **measure(q, body, cfg, old, path, ev["slot"], out, name),
            }
            record_json(out / f, json.loads(compact(r)))
        rows.append(r)
        files[f] = digest(out / f)
        files[arrays] = r["arrays"]
        print("finished", len(rows), flush=True)
        if first:
            break
    finish(out, "first" if first else "all", files, report(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("roots", type=Path, nargs=len(SOURCES) + len(EXTRA))
    ap.add_argument("out", type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
