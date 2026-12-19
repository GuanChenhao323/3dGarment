"""Compare two unassisted colliders with fixed placements and height criteria."""

import argparse
from pathlib import Path

import numpy as np
import yaml
from audit_assembly_openings import archived, inspect, location
from check_plan_evidence import render
from direct_gather_mode import finish
from discordant_assembly import ARMS, prepare, trial
from paired8_transfer import load_sources, reference
from predict_stitch_program import digest, read, record_json
from released_waist import BASE, proceed, retained, verify
from released_waist import tables as retention_summary
from seam_fragments import signature

from sewable.pipeline.body import load_obj_body, procedural_body

PLAN = Path("docs/neutral-assembly.md")
MESH = "f6b2bdf2881b839089a6da06c39e63993a77607939b21522ae906c0131fa54d9"
MEASURE = "aed8c58d445a732a45f8bc9e042d36f7d8c57d8df7a6ef24061f1caa08e794c6"


def neutral():
    base = Path.home() / "GarmentCode/assets/bodies"
    obj = base / "mean_all.obj"
    yml = base / "mean_all.yaml"
    if digest(obj) != MESH or digest(yml) != MEASURE:
        raise ValueError("Body drift")
    body = load_obj_body(obj, units="m")
    lower, upper = body.bounds()
    m = yaml.safe_load(yml.read_text())["body"]
    level = 10 * (m["height"] - m["head_l"] - m["waist_line"] - m["hips_line"])
    if (
        abs(lower[1]) > 0.01
        or abs(upper[1] - 10 * m["height"]) > 0.1
        or not 0 < level < upper[1]
    ):
        raise ValueError("Wrong scale or origin")
    return body, float(lower[1]), level


def tables(rows, arms, hip, floor, native):
    # Reuse the same summary schema as the attachment test for an unassisted body change.
    out = []
    mapped = [{**r, "released": r["neutral"]} for r in rows]
    for d in next(iter(retention_summary(mapped, arms, hip).values())):
        f = d["frame"]
        arm = d["arm"]
        g = [r for r in rows if r["arm"] == arm]
        if d["condition"] == "released":
            d["condition"] = "neutral"

        def sample(r, t, f=f):
            return r[t]["opening"]["states"][f] if r[t] else None

        flags = [
            (retained(sample(r, "original"), hip), retained(sample(r, "neutral"), hip))
            for r in g
            if r["neutral"]
        ]
        extra = {"gain": "", "loss": "", "native_retained": "", "native_loss": ""}
        if d["condition"] == "neutral":
            z = [sample(r, "neutral") for r in g if r["neutral"]]
            extra = {
                "gain": sum(not a and b for a, b in flags),
                "loss": sum(a and not b for a, b in flags),
                "native_retained": sum(retained(v, native) for v in z),
                "native_loss": sum(v["top"] < floor for v in z),
            }
        out.append({**d, **extra})
    return {"neutral_assembly" + ("_generated" if arms == ARMS else "") + ".csv": out}


def run(val, adr, refs, root, first, published, generated):
    meta, cfg, pair = prepare(val, adr, refs, root)
    source = archived(root)
    baseline = root / "assembly_openings"
    if verify(baseline, "audit_assembly_openings") != BASE:
        raise ValueError("Baseline drift")
    data = read(baseline / "results.json")
    predictions = read(root / "discordant_assembly/outcomes.json")
    truth = load_sources(val, adr, refs)[-1]
    body = procedural_body()
    collider, floor, native = neutral()
    hip = body.landmarks["hip_y"]
    parent = root / "neutral_assembly"
    arms = ARMS if generated else ("source",)
    out = root / "neutral_assembly_generated" if generated else parent
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "study": meta,
        "plan": digest(PLAN),
        "base": BASE,
        "mesh": MESH,
        "measure": MEASURE,
        "native_hip": native,
        "floor": floor,
        "arms": list(arms),
        "helpers": signature(
            (
                "released_waist",
                "audit_assembly_openings",
                "discordant_assembly",
                "check_gain_assembly",
                "paired8_transfer",
            )
        ),
    }
    if generated:
        stamp["source"] = verify(parent, Path(__file__).stem)
        if not proceed(
            tables(read(parent / "results.json"), ("source",), hip, floor, native)[
                "neutral_assembly.csv"
            ]
        ):
            raise ValueError("Stop at source controls")
    out.mkdir(exist_ok=True)
    if first:
        record_json(out / "protocol.json", stamp)
    else:
        verify(out, Path(__file__).stem, "all" if published else "first")
        if read(out / "protocol.json") != stamp:
            raise ValueError("Protocol drift")
    files = {}
    rows = []
    for j, v in enumerate(data[:1] if first else data):
        i = v["rank"]
        if source[j]["rank"] != i or predictions[j]["rank"] != i:
            raise ValueError("Pair drift")
        objs = pair(i) if generated else {"source": reference(truth[i - 1])[0]}
        for arm in arms:
            p = objs[arm]
            orig = location(root, j, v["previous"], arm)
            if inspect(orig, p, body, cfg) != v[arm]:
                raise ValueError("Changed openings")
            before = predictions[j][arm] if generated else source[j]["state"]
            folder = out / f"{j:02d}_{arm}"
            receipts, state = trial(folder, p, collider, cfg, published)
            files.update({folder.name + "/" + k: h for k, h in receipts.items()})
            after = None
            if state:
                with (
                    np.load(folder / "pattern.npz", allow_pickle=False) as a,
                    np.load(orig / "pattern.npz", allow_pickle=False) as b,
                ):
                    for key in ("faces", "start", "rest", "vertex_panel"):
                        np.testing.assert_array_equal(a[key], b[key])
                opening = inspect(folder, p, body, cfg)
                if opening["states"]["start"] != v[arm]["states"]["start"]:
                    raise ValueError("Changed placement")
                after = {"state": state, "opening": opening}
            rows.append(
                {
                    "rank": i,
                    "arm": arm,
                    "original": {"state": before, "opening": v[arm]},
                    "neutral": after,
                }
            )
            print(j + 1, arm, "checked" if state else "incomplete", flush=True)
    path = out / ("pilot.json" if first else "results.json")
    if not first and rows[: len(arms)] != read(out / "pilot.json"):
        raise ValueError("Pilot drift")
    extra = {} if first else tables(rows, arms, hip, floor, native)
    if published:
        if read(path) != rows:
            raise ValueError("Failed replay")
    else:
        record_json(path, rows)
        finish(
            out, "first" if first else "all", {**files, path.name: digest(path)}, extra
        )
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
    p.add_argument("--generated", action="store_true")
    g = p.add_mutually_exclusive_group()
    for opt in ("first", "published"):
        g.add_argument("--" + opt, action="store_true")
    run(**vars(p.parse_args()))
