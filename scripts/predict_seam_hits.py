"""Second pass uses only sealed generated drawings and predicted rules."""

import argparse
from pathlib import Path

from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from count_seam_hits import extend
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_inverse_gather import prior
from predict_stitch_program import digest, read, record_json
from score_stitch_program import parse_output
from seam_fragments import signature

from sewable.gen.stitch_program import compact, expand

ARMS = ("equal", "program_fixed", "independent", "within")


def policy(base, src, m):
    if m not in ARMS:
        raise ValueError("Unregistered")
    if m == "within":
        return src["rules"][m], src["solutions"][m]
    return base["rules"][m], base["independent"]["solutions"][m]


def predict(base, src):
    d = base["independent"]["drawing"]
    result = {}
    cache = {}
    if d["status"] == "ok":
        obj = d["geometry"]
        p = parse_output(compact(obj), "geometry")[0]
    for m in ARMS:
        codes, ev = policy(base, src, m)
        if ev["status"] != "ok":
            result[m] = {"reason": "invalid", "misses": 0, "gain": 0, "event": ev}
            continue
        ops = sorted(expand(obj, codes), key=lambda t: pair(*t[1:3]))
        key = compact([ops, ev])
        if key not in cache:
            cache[key] = extend(p, ops, ev)
        result[m] = cache[key]
    return result


def run(base, pred, out, first):
    part = "first" if first else "all"
    _, bf = prior(base)
    cfg, pf = inputs(pred, part, "predict_gather_contrast")
    if (
        cfg["small"]
        or cfg["base"] != digest(base / "all/done.json")
        or not out.resolve().is_relative_to(Path.home().resolve())
    ):
        raise ValueError("Changed drawing source")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "count_seam_hits",
                    "free_boundary_lengths",
                    "shared_lengths",
                    "minimum_seam_radius",
                    "guard_cut_geometry",
                    "predict_gather_contrast",
                )
            ),
            "base": cfg["base"],
            "pred": digest(pred / "protocol.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    record_json(
        out / f"input_{part}.json",
        {"source": stamp, "input": digest(pred / part / "done.json")},
    )
    files = {}
    for i in range(1, 9 if first else 501):
        path = out / f"case_{i:03d}.json"
        src = checked(pred, pf, i)
        if src["base"] != bf[path.name]:
            raise ValueError("Wrong input")
        meta = {
            "rank": i,
            "source": stamp,
            "input": pf[path.name],
            "base": bf[path.name],
        }
        if not path.exists():
            d = checked(base, bf, i)
            if d["independent"]["drawing"]["status"] != "ok":
                results = {
                    m: {
                        "reason": "invalid",
                        "event": {"status": "generation_rejected"},
                        "misses": 0,
                        "gain": 0,
                    }
                    for m in ARMS
                }
            else:
                results = predict(d, src)
            record_json(path, {**meta, "results": results})
        r = read(path)
        if any(r[k] != v for k, v in meta.items()):
            raise ValueError("Non-blind row")
        files[path.name] = digest(path)
        if i % 100 == 0:
            print(i, flush=True)
    finish(out, part, files)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "pred", "out"):
        ap.add_argument(key, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
