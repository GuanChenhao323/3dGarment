"""Audit stored states before comparing target seam closure on matched edits."""

import argparse
import itertools
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from compare_vertex_transfer import inputs
from diagnose_assembly_stages import intersections
from direct_gather_mode import finish
from drape_alterations import cases
from draw_port_stream import checked
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature

from sewable.pipeline.body import procedural_body

TIMES = ("start", "closed", "final")


def audit(data, states, body):
    offsets = data["offsets"]
    rest = data["rest"]
    pairs = data["pairs"]
    if offsets[0] != 0 or offsets[-1] != len(pairs) or np.any(np.diff(offsets) < 2):
        raise ValueError("Invalid paired boundaries")
    for name in TIMES:
        xyz = data[name]
        v = states[name]
        if xyz.shape != (len(rest), 3) or not np.isfinite(xyz).all():
            raise ValueError("Invalid drape")
        lengths = np.linalg.norm(xyz[pairs[:, 0]] - xyz[pairs[:, 1]], axis=1)
        np.testing.assert_allclose(
            np.maximum.reduceat(lengths, offsets[:-1]), v["gap_max"], atol=1e-8
        )
        strain = []
        for a, b in itertools.pairwise(offsets):
            ids = pairs[a:b]

            def segments(z, ids=ids):
                return np.sqrt(((z[ids[1:]] - z[ids[:-1]]) ** 2).sum(axis=2))

            strain.append(np.percentile(abs(segments(xyz) / segments(rest) - 1), 95))
        np.testing.assert_allclose(strain, v["strain"], atol=1e-8)
        sdf = body.sdf(xyz)
        if int((sdf < 0).sum()) != v["inside"] or v["top"] != float(xyz[:, 1].max()):
            raise ValueError("Invalid body statistic")
        np.testing.assert_allclose(sdf.min(), v["min_distance"], atol=1e-8)
        mesh = SimpleNamespace(
            faces=data["faces"], vertex_panel=np.zeros(len(xyz), dtype=int)
        )
        if intersections(xyz, mesh, data["node"])[1] != v["nonlocal_pairs"]:
            raise ValueError("Invalid self-contact count")


def load_arm(root, files, stamp, name, body):
    f = root / name
    record = read(f)
    if files[name] != digest(f) or record["source"] != stamp or record["arm"] != f.stem:
        raise ValueError("Changed snapshot")
    r = record["result"]
    if "error" in r:
        return None
    path = f.with_suffix(".npz")
    if r["frames"] != 240 or files[path.name] != r["mesh"] or digest(path) != r["mesh"]:
        raise ValueError("Incomplete simulation")
    with np.load(path, allow_pickle=False) as data:
        audit(data, r["states"], body)
    return r


def extract(r, slot, stage):
    if r is None:
        return None
    v = r["states"][stage]
    gap = v["gap_max"][slot]
    return {
        "within1": int(gap <= 1),
        "within3": int(gap <= 3),
        "whole3": int(max(v["gap_max"]) <= 3),
        "inside": int(v["inside"] > 0),
        "crossing": int(v["nonlocal_pairs"] > 0),
        "below": int(v["top"] < 0),
        "static_by_end": r["static"],
        "max_um": round(gap * 1000),
        "strain_ppm": round(v["strain"][slot] * 1e6),
        "penetration_um": round(max(0, -v["min_distance"]) * 1000),
        "pairs": v["nonlocal_pairs"],
    }


def rows(root, dual, exported, part):
    meta, h = inputs(root, part, "drape_alterations")
    ex, eh = inputs(exported, "all", "export_alterations")
    _, dh = inputs(dual, "all", "replay_alterations")
    if (
        meta["source"] != digest(exported / "all/done.json")
        or ex["source"] != digest(dual / "all/done.json")
        or any(
            v != digest(Path("sewable/pipeline") / (k + ".py"))
            for k, v in meta["modules"].items()
        )
    ):
        raise ValueError("Unpaired drapes")
    body = procedural_body()
    stamp = digest(root / "protocol.json")
    for i in range(1, 501):
        f = f"case_{i:03d}.json"
        if f not in eh:
            continue
        z = checked(root, h, i)
        e = checked(exported, eh, i)
        d = checked(dual, dh, i)
        if e["input"] != dh[f] or z["input"] != eh[f]:
            raise ValueError("Wrong input")
        p = load_arm(root, h, stamp, z["base"], body)
        for r, ev in zip(cases(d, e), z["events"], strict=True):
            if (
                any(r[k] != ev[k] for k in ("stitch", "side", "feasible"))
                or ev["gap2d"] != r["gap"]
                or ev["support"] != r["accept"]["support_program"]
            ):
                raise ValueError("Wrong condition")
            q = load_arm(root, h, stamp, ev["result"], body)
            out = {"rank": i, "feasible": ev["feasible"], "support": ev["support"]}
            for t in TIMES:
                out[t] = [extract(w, ev["slot"], t) for w in (p, q)]
            yield out
        if part == "first":
            break


def report(seq):
    groups = {
        "all": seq,
        "outside": [r for r in seq if not r["feasible"]],
        "within": [r for r in seq if r["feasible"]],
        "supported": [r for r in seq if r["support"]],
    }
    table = []
    transitions = []
    for tag, part in groups.items():
        if not part:
            continue
        prefix = {
            "support": tag,
            "requests": len(part),
            "designs": len({r["rank"] for r in part}),
        }
        for t in TIMES:
            for j, arm in enumerate(("base", "edit")):
                success = [r[t][j] for r in part if r[t][j] is not None]
                row = {
                    **prefix,
                    "state": t,
                    "arm": arm,
                    "failed": len(part) - len(success),
                }
                for k in (
                    "within1",
                    "within3",
                    "whole3",
                    "inside",
                    "crossing",
                    "below",
                    "static_by_end",
                ):
                    row[k] = sum(x[k] for x in success)
                for k in ("max_um", "strain_ppm", "penetration_um", "pairs"):
                    row["median_" + k] = (
                        round(float(np.median([x[k] for x in success])))
                        if success
                        else -1
                    )
                row["closed_with_issue"] = sum(
                    x["within3"] and (x["inside"] or x["crossing"] or x["below"])
                    for x in success
                )
                row["closed_without_issue"] = row["within3"] - row["closed_with_issue"]
                table.append(row)
            matched = [r[t] for r in part if None not in r[t]]
            for k in ("within1", "within3", "whole3", "inside", "crossing", "below"):
                transitions.append(
                    {
                        **prefix,
                        "state": t,
                        "measure": k,
                        "unpaired": len(part) - len(matched),
                        **{
                            code: sum(str(a[k]) + str(b[k]) == code for a, b in matched)
                            for code in ("00", "01", "10", "11")
                        },
                    }
                )
    return {"closure.csv": table, "paired.csv": transitions}


def run(root, dual, exported, out, first):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    part = "first" if first else "all"
    seq = list(rows(root, dual, exported, part))
    if not seq or (
        not first
        and (len(seq), sum(r["feasible"] for r in seq), sum(r["support"] for r in seq))
        != (135, 101, 74)
    ):
        raise ValueError("Wrong sample")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(("drape_alterations", "export_alterations")),
            "source": digest(root / "protocol.json"),
        },
    )
    results = report(seq)
    item = out / (part + "_rows.json")
    record_json(item, {"input": digest(root / part / "done.json"), "rows": seq})
    finish(out, part, {item.name: digest(item)}, results)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "dual", "exported", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
