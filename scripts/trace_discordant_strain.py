"""Post hoc time course of absolute edge strain before and after body-height loss."""

import argparse
from pathlib import Path
from statistics import median

import numpy as np
from audit_assembly_height import bottom
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from discordant_assembly import ARMS, prepare
from discordant_seams import SOURCE
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature

from sewable.pipeline.body import procedural_body
from sewable.pipeline.mesh import mesh_pattern

PLAN = Path("docs/discordant-strain.md")
FRAMES = [*range(0, 231, 10), 239]


def edge_trace(folder, obj, floor, expected):
    path = folder / "pattern.npz"
    if read(folder / "audit.json")["xpbd"]["sha256"] != digest(path):
        raise ValueError("Archive mismatch")
    mesh = mesh_pattern(obj, 25, use_triangle=True)
    edges = mesh.edges()

    def lengths(x):
        return np.linalg.norm(x[edges[:, 1]] - x[edges[:, 0]], axis=1)

    lens = np.maximum(lengths(mesh.rest_2d), 1e-9)
    values = []
    with np.load(path, allow_pickle=False) as data:
        np.testing.assert_array_equal(mesh.rest_2d, data["rest"])
        np.testing.assert_array_equal(mesh.faces, data["faces"])
        if data["frames"].tolist() != FRAMES:
            raise ValueError("Frame coverage")
        for t, y in zip(FRAMES, data["history"], strict=True):
            x = data["final"] if t == 239 else np.asarray(y, float)
            strain = round(
                1e6 * float(np.percentile(np.abs(lengths(x) / lens - 1), 95))
            )
            values.append([strain, int(np.max(x[:, 1]) < floor)])
    if values[-1][0] != expected["strain95_ppm"]:
        raise ValueError("Final strain drift")
    return values


def stats(delta):
    return {
        "n": len(delta),
        "lower": sum(d < 0 for d in delta),
        "equal": sum(d == 0 for d in delta),
        "higher": sum(d > 0 for d in delta),
        "median_delta_ppm": median(delta),
    }


def tables(rows):
    series = []
    windows = []
    for tag, g in (
        ("all", rows),
        ("additional", [r for r in rows if not r["previous"]]),
    ):
        for i, t in enumerate(FRAMES):
            a, b = ([r[arm][i][0] for r in g] for arm in ARMS)
            falls = [sum(r[arm][i][1] for arm in ARMS) for r in g]
            series.append(
                {
                    "cohort": tag,
                    "frame": t,
                    **stats([u - v for u, v in zip(a, b, strict=True)]),
                    "median_emitted_ppm": median(a),
                    "median_procedure_ppm": median(b),
                    "both_below": falls.count(2),
                    "one_below": falls.count(1),
                    "neither_below": falls.count(0),
                }
            )
        for start, end in ((0, 40), (60, 239)):
            delta = [
                median(
                    r["emitted"][i][0] - r["procedure"][i][0]
                    for i, t in enumerate(FRAMES)
                    if start <= t <= end
                )
                for r in g
            ]
            windows.append({"cohort": tag, "start": start, "end": end, **stats(delta)})
    return {"strain_frames.csv": series, "strain_windows.csv": windows}


def run(val, adr, refs, root, first, published):
    meta, _, prepare_pair = prepare(val, adr, refs, root)
    folder = root / "discordant_assembly"
    prior, files = inputs(folder, "all", "discordant_assembly")
    if (
        prior != meta
        or digest(folder / "all/done.json") != SOURCE
        or any(digest(folder / k) != v for k, v in files.items())
    ):
        raise ValueError("Changed study")
    data = read(folder / "outcomes.json")
    if [
        meta["cfg"][k]
        for k in ("sew_ramp_frames", "zero_gravity_frames", "gravity_ramp_frames")
    ] != [40, 40, 20]:
        raise ValueError("Different schedule")
    floor = bottom(procedural_body())
    out = root / "discordant_strain"
    out.mkdir(exist_ok=True)
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "source": SOURCE,
        "plan": digest(PLAN),
        "floor_mm": floor,
        "helpers": signature(
            ("discordant_assembly", "discordant_seams", "audit_assembly_height")
        ),
    }
    if first:
        record_json(out / "protocol.json", stamp)
    else:
        prev, files = inputs(out, "all" if published else "first", Path(__file__).stem)
        if prev != stamp or any(digest(out / k) != v for k, v in files.items()):
            raise ValueError("Prior records changed")
    rows = []
    for j, p in enumerate(data[:1] if first else data):
        i = p["rank"]
        objs = prepare_pair(i)
        row = {"rank": i, "previous": p["previous"]}
        for arm in ARMS:
            loc = (
                root / "paired8_assembly" / ("parent" if arm == "emitted" else arm)
                if p["previous"]
                else folder / f"{j:02d}_{arm}"
            )
            row[arm] = edge_trace(loc, objs[arm], floor, p[arm])
        rows.append(row)
    path = out / ("pilot.json" if first else "results.json")
    if not first and rows[:1] != read(out / "pilot.json"):
        raise ValueError("Pilot drift")
    extra = {} if first else tables(rows)
    if published:
        if read(path) != rows:
            raise ValueError("Failed replay")
    else:
        record_json(path, rows)
        finish(out, "first" if first else "all", {path.name: digest(path)}, extra)
    for k, values in extra.items():
        f = out / "all" / k
        if (
            f.read_bytes() != render(values)
            or published
            and f.read_bytes() != Path("reports", k).read_bytes()
        ):
            raise ValueError("Wrong table")
        print(k, digest(f))
    print(digest(out / ("first" if first else "all") / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "adr", "refs", "root"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    for opt in ("first", "published"):
        g.add_argument("--" + opt, action="store_true")
    run(**vars(p.parse_args()))
