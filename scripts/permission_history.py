"""Separate placement, weightless closure and loaded motion in frozen XPBD histories."""

import argparse
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from diagnose_assembly_stages import intersections
from draw_port_stream import checked
from free_boundary_lengths import restore
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from score_stitch_program import parse_output
from screen_panel_edits import resize
from seam_fragments import signature

from sewable.gen.stitch_program import compact
from sewable.pipeline.mesh import mesh_pattern
from sewable.pipeline.place import place_metadata
from sewable.pipeline.xpbd import XPBDConfig, build_constraints


def stage(hits):
    if hits[-1]:
        return "placement"
    if any(hits[f] for f in (0, 10, 20, 30)):
        return "closure"
    if any(v for f, v in hits.items() if f >= 40):
        return "gravity"
    return "none"


def inspect(p, path, cfg, source):
    info = read(path / "result.json")
    file = path / "trajectory.npz"
    if (
        info["source"] != source
        or info["xpbd"]["sha256"] != digest(file)
        or info["xpbd"]["frames_simulated"] != 240
    ):
        raise ValueError("Incomplete simulation")
    mesh = mesh_pattern(p, 25.0, use_triangle=True)
    mesh.x = place_metadata(mesh, p)
    nodes = build_constraints(mesh, cfg).node
    with np.load(file, allow_pickle=False) as a:
        for k, v in (
            ("start", mesh.x),
            ("rest", mesh.rest_2d),
            ("faces", mesh.faces),
            ("vertex_panel", mesh.vertex_panel),
            ("frames", [*range(0, 240, 10), 239]),
        ):
            np.testing.assert_array_equal(a[k], v)
        history = a["history"]
        final = a["final"]
        np.testing.assert_array_equal(final.astype(history.dtype), history[-1])
        if not np.isfinite(history).all():
            raise ValueError("Divergence")
        samples = {
            -1: mesh.x,
            **dict(zip(a["frames"].tolist(), history, strict=True)),
            239: final,
        }
        hits = {
            i: [int(n) for n in intersections(x, mesh, nodes)]
            for i, x in samples.items()
        }
        if hits[-1] != info["hits"]["start"] or hits[239] != info["hits"]["final"]:
            raise ValueError("Endpoint mismatch")
        return {
            "phase": stage({i: t[1] for i, t in hits.items()}),
            "hits": {str(k): v for k, v in hits.items()},
            "below": int(final[:, 1].max() < 0),
            "drop_um": round(1000 * float(mesh.x[:, 1].mean() - final[:, 1].mean())),
            "gap_um": round(1000 * info["xpbd"]["seam_alignment_mean_mm"]),
            "trajectory": digest(file),
        }


def tables(groups):
    data = []
    for name in ("parent", "edited"):
        pairs = [
            (g[0], v) for g in groups for v in (g[:1] if name == "parent" else g[1:])
        ]
        cases = [v for _, v in pairs]
        n = len(cases)
        data.append(
            {
                "group": name,
                "n": n,
                **{
                    k: sum(v["phase"] == k for v in cases)
                    for k in ("placement", "closure", "gravity", "none")
                },
                "same_phase": sum(p["phase"] == v["phase"] for p, v in pairs),
                "below": sum(v["below"] for v in cases),
                "new_below": sum(v["below"] and not p["below"] for p, v in pairs),
                "max_drop_um": max(v["drop_um"] for v in cases),
                "below_gap_le_3": sum(
                    v["below"] and v["gap_um"] <= 3000 for v in cases
                ),
                "end_same_panel": sum(v["hits"]["239"][2] > 0 for v in cases),
                "end_cross_panel": sum(
                    v["hits"]["239"][1] > v["hits"]["239"][2] for v in cases
                ),
            }
        )
    return render(data)


def run(root, first, published):
    private(root)
    base = root / "assembly_permissions_240"
    protocol = base / "protocol.json"
    cfg = read(protocol)
    transfer = root / "transfer_permissions/all.json"
    if (
        cfg["input"] != digest(transfer)
        or cfg["code"] != digest(Path("scripts/assemble_permissions.py"))
        or cfg["helpers"] != signature(cfg["helpers"])
        or any(
            digest(Path("sewable/pipeline") / (s + ".py")) != v
            for s, v in cfg["components"].items()
        )
    ):
        raise ValueError("Changed simulation")
    settings = XPBDConfig.from_dict(cfg["config"])
    if (
        settings.zero_gravity_frames != 40
        or settings.sew_ramp_frames != 40
        or cfg["mesh_mm"] != 25
    ):
        raise ValueError("Different stages")
    src = {
        k: inputs(root / k, "all", v)[1]
        for k, v in (
            ("draw", "draw_conditional_links"),
            ("panel_screen", "screen_panel_edits"),
        )
    }
    groups = []
    out = root / "permission_history"
    out.mkdir(exist_ok=True)
    for group in read(transfer)["rows"]:
        i = group["rank"]
        if any(f[f"case_{i:03d}.json"] != group["input"][k] for k, f in src.items()):
            raise ValueError("Different input")
        b = checked(root / "draw", src["draw"], i)
        edits = checked(root / "panel_screen", src["panel_screen"], i)["edits"]
        item = b["drawings"][b["owners"]["joint"]]["entries"]["separate"]
        p = restore(
            parse_output(compact(item["drawing"]["geometry"]), "geometry")[0],
            **item["solution"]["step"],
        )
        rows = []
        for step in [group["parent"], *group["edits"]]:
            j = step.get("index")
            name = "parent" if j is None else "edit_" + str(j)
            q = p.copy()
            if j is not None:
                a = edits[j]
                q = resize(p, a["panel"], a["axis"], a["sign"])
            r = inspect(q, base / str(i) / name, settings, [digest(protocol), i, name])
            rows.append({"rank": i, "name": name, **r})
        groups.append(rows)
        record_json(
            out / f"group_{i:03d}.json",
            {"code": digest(Path(__file__)), "source": digest(protocol), "rows": rows},
        )
        if first:
            break
    if not first and (len(groups), sum(map(len, groups))) != (4, 20):
        raise ValueError("Wrong denominator")
    raw = tables(groups)
    if published and raw != Path("reports/permission_history.csv").read_bytes():
        raise ValueError("Changed results")
    print(raw.decode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--first", action="store_true")
    mode.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
