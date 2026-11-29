"""Follow both paper panels from the sewing line into the assembled cloth."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml
from native_stitch_indices import load_indexed_native
from panel_material_probes import OFFSETS, N, panel_probes
from prepare_recovered_drapes import record_json
from pygarment.meshgen.boxmeshgen import BoxMesh
from score_drape_cohort import paired
from trace_draped_seams import read_obj


def extract(r, config, geometry_cache):
    path = Path(r["drape"]["final_mesh"])
    sid = r["protocol"]["id"].split("__")[-1]
    directory = path.parent
    spec = directory / (sid + "_specification.json")
    digest = hashlib.sha256(spec.read_bytes()).hexdigest()
    if (
        digest != r["protocol"]["spec_sha256"]
        or config[0] != r["protocol"]["config_sha256"]
    ):
        raise ValueError("Native simulation provenance differs")
    rest, faces = read_obj(directory / (sid + "_boxmesh.obj"))
    final, last = read_obj(path)
    idx = r["export"]["stitch"]
    if not np.array_equal(faces, last) or rest.shape != final.shape:
        raise ValueError("Native simulator changed the material mesh")
    source = r["drape"].get("source_drape_path")
    key = (digest, r["drape"].get("source_spec_sha256"))
    if key not in geometry_cache:
        if source:
            from native_drape_continuation import EditedBoxMesh, signature

            source_spec = Path(source).with_name(spec.name)
            if signature(source_spec) != key[1]:
                raise ValueError("Continuation source spec differs")
            m = EditedBoxMesh(spec, config[1], source_spec)
        else:
            m = BoxMesh(str(spec), config[1])
        m.load()
        geometry_cache[key] = m
    m = geometry_cache[key]
    if not np.array_equal(m.faces, faces) or not np.allclose(
        np.asarray(m.vertices) * 10, rest, rtol=0, atol=1e-6
    ):
        raise ValueError("Rebuilt native mesh differs from simulation input")
    seam = m.stitches[idx]
    native = json.loads(spec.read_text())
    _, indexed = load_indexed_native(native)
    pair = (indexed[idx].a, indexed[idx].b)
    short = tuple(r["export"]["short"])
    if set(pair) != {short, tuple(r["export"]["long"])}:
        raise ValueError("Requested native stitch differs")
    sides = []
    for side, (name, edge) in enumerate(
        ((seam.panel_1, seam.edge_1), (seam.panel_2, seam.edge_2))
    ):
        if pair[side][0] != name or (name, edge) != (
            native["pattern"]["stitches"][idx][side]["panel"],
            native["pattern"]["stitches"][idx][side]["edge"],
        ):
            raise ValueError("Unexpected native panel or edge order")
        panel = m.panels[name]
        flat = 10 * np.array(panel.panel_vertices)
        loc = np.asarray(panel.edges[edge].vertex_range)
        if side == 0 and seam.swap:
            loc = loc[::-1]
        face = np.asarray(panel.panel_faces)
        mapping = np.full(len(flat), -1, dtype=int)
        for f in face:
            g = m._get_glob_ids(panel, f)
            if np.any((mapping[f] >= 0) & (mapping[f] != g)):
                raise ValueError("Inconsistent panel mapping")
            mapping[f] = g
        if mapping.min() < 0:
            raise ValueError("Unmapped material vertex")
        # Triangles collapsed by stitching have no simulated interior.
        fg = mapping[face]
        good = (fg[:, 0] != fg[:, 1]) & (fg[:, 1] != fg[:, 2]) & (fg[:, 0] != fg[:, 2])
        sides.append((flat, face[good], mapping, loc))
    if not np.array_equal(sides[0][2][sides[0][3]], sides[1][2][sides[1][3]]):
        raise ValueError("Seam vertices do not correspond")
    if pair[1] == short:
        sides.reverse()
    edge_xy = sides[0][0][sides[0][3]]
    lengths = np.linalg.norm(np.diff(edge_xy, axis=0), axis=1)
    if min(lengths) < 1e-8:
        raise ValueError("Zero-length boundary interval")
    ends = np.r_[0, np.cumsum(lengths)]
    positions = (np.arange(N) + 0.5) / N * ends[-1]
    seg = np.searchsorted(ends[1:], positions)
    alpha = (positions - ends[seg]) / lengths[seg]
    curves = [
        panel_probes(flat, f, final[mp], loc, seg, alpha) for flat, f, mp, loc in sides
    ]
    if not np.allclose(curves[0][0], curves[1][0], atol=1e-6, equal_nan=True):
        raise ValueError("Mismatched stitch origins")
    features = {}
    for off in OFFSETS:
        x, y = [c[off] - c[0] for c in curves]
        norms = np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1)
        cos = np.divide(
            np.sum(x * y, axis=1), norms, out=np.full(N, np.nan), where=norms > 1e-8
        )
        features[off] = {
            "short_relative_mm": x,
            "long_relative_mm": y,
            "opening_degrees": np.degrees(np.arccos(np.clip(cos, -1, 1)))[:, None],
            "across_panels_mm": np.linalg.norm(x - y, axis=1, keepdims=True),
        }
    return features


def garment(study, repeat, gid, methods, config, control=None, reference_results=None, method_results=None):
    sid = gid.split("__")[-1]
    cache, fields, quality = {}, {}, {}
    sources = [(m, m, study / "simulations") for m in ("reference", *methods)] + [
        ("repeat", "reference", repeat)
    ]
    if control:
        sources[2] = (methods[1], control[1], control[0] / "simulations")
    if reference_results is not None:
        sources[0] = ("reference", "reference", reference_results)
    if method_results:
        if not method_results.keys() <= set(methods):
            raise ValueError("Unexpected method simulation source")
        sources = [(label, method, method_results.get(label, folder)) for label, method, folder in sources]
    first = {}
    for label, method, folder in sources:
        for delta in (0, 5):
            arm = f"{method}_{delta}"
            r = json.loads((folder / sid / arm / "result.json").read_text())
            if r["protocol"]["arm"] != arm or r["protocol"]["id"] != gid:
                raise ValueError("Wrong simulation arm")
            if method == "reference":
                if label == "repeat":
                    old = first[delta]

                    def common(protocol):
                        return {
                            k: v for k, v in protocol.items() if k != "source_state"
                        }

                    if common(old["protocol"]) != common(r["protocol"]) or (
                        old.get("drape")
                        and r.get("drape")
                        and Path(old["drape"]["final_mesh"]).resolve()
                        == Path(r["drape"]["final_mesh"]).resolve()
                    ):
                        raise ValueError(
                            "Expected independent reference on identical input"
                        )
                else:
                    first[delta] = r
            quality[f"{label}_{delta}"] = {
                k: r.get("drape", {}).get(k)
                for k in ("static", "self_collisions", "body_collisions")
            }
            if r.get("failure"):
                quality[f"{label}_{delta}"]["failure"] = r["failure"]
                continue
            fields[label, delta] = extract(r, config, cache)
    out = {"id": gid, "quality": quality, "measurements": {}}
    if len(fields) != len(sources) * 2:
        return out
    for off in OFFSETS:
        section = {}
        for name in fields["reference", 0][off]:
            val = {k: p[off][name] for k, p in fields.items()}
            mask = np.logical_and.reduce(
                [np.isfinite(v).all(axis=1) for v in val.values()]
            )
            prop = {"points_of_32": int(mask.sum())}
            if mask.sum() >= N // 2:
                moves = {
                    label: val[label, 5][mask] - val[label, 0][mask]
                    for label, _, _ in sources
                }

                def rms(v):
                    return float(np.sqrt(np.mean(np.sum(v * v, axis=1))))

                prop.update(
                    repeat_rms=rms(moves["reference"] - moves["repeat"]),
                    reference_response_rms=rms(moves["repeat"]),
                    methods={},
                )
                for method in methods:
                    prop["methods"][method] = {
                        ref: rms(moves[method] - moves[ref])
                        for ref in ("reference", "repeat")
                    }
            section[name] = prop
        out["measurements"][str(off)] = section
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("study", "repeat", "config", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument(
        "--methods", nargs=2, default=["model_localized", "length_localized"]
    )
    p.add_argument("--limit", type=int)
    p.add_argument("--control-study", type=Path)
    p.add_argument("--control-method")
    a = p.parse_args()
    ids = (a.study / "ids.txt").read_text().splitlines()
    origins = [str(a.study.resolve()), str(a.repeat.resolve())]
    control = None
    if bool(a.control_study) != bool(a.control_method):
        p.error("Supply both the comparator study and comparator method")
    if a.control_study:
        if (a.control_study / "ids.txt").read_text().splitlines() != ids:
            raise ValueError("Different comparator roster")
        control = (a.control_study, a.control_method)
        origins.extend([str(a.control_study.resolve()), a.control_method])
    if len(set(ids)) != len(ids) or len(set(a.methods)) != 2:
        raise ValueError("Duplicate garment or method")
    if a.limit is not None:
        ids = ids[: a.limit]
    config = (
        hashlib.sha256(a.config.read_bytes()).hexdigest(),
        yaml.safe_load(a.config.read_text())["sim"]["config"]["resolution_scale"],
    )
    a.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for gid in ids:
        path = a.out / (gid.split("__")[-1] + ".json")
        if path.exists():
            row = json.loads(path.read_text())
            if (
                row["id"] != gid
                or row["methods"] != a.methods
                or row["config"] != config[0]
                or row["sources"] != origins
            ):
                raise ValueError("Different saved protocol")
        else:
            row = garment(a.study, a.repeat, gid, a.methods, config, control)
            row.update(
                methods=a.methods,
                config=config[0],
                sources=origins,
            )
            record_json(path, row)
        print(gid, flush=True)
        rows.append(row)
    metrics = {}
    for off in OFFSETS:
        for name in (
            "short_relative_mm",
            "long_relative_mm",
            "across_panels_mm",
            "opening_degrees",
        ):
            points = [r["measurements"].get(str(off), {}).get(name, {}) for r in rows]
            ok = [s for s in points if "methods" in s]
            values = {
                ref: paired(*[[s["methods"][m][ref] for s in ok] for m in a.methods])
                for ref in ("reference", "repeat")
            }
            if name == "opening_degrees":
                values = {
                    ref: {k.replace("_mm", "_degrees"): v for k, v in result.items()}
                    for ref, result in values.items()
                }
            metrics[f"{off}/{name}"] = {
                "coverage": [s.get("points_of_32") for s in points],
                "comparisons": values,
            }
    record_json(
        a.out / f"summary_{len(ids)}.json",
        {"garments": len(ids), "methods": a.methods, "metrics": metrics},
    )


if __name__ == "__main__":
    main()
