"""Choose alternative points inside the original predicted sewing bands."""

import argparse
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import restore
from predict_inverse_gather import prior
from predict_stitch_program import digest, record_json
from run_free_boundary import attempt
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_local_seam_graph import residual

from sewable.gen.stitch_program import compact, expand

POLICIES = ("margin", "shorter", "longer")


def request(u, length, span, sign):
    # A similarity-scaled sewn chord can increase its L1 span by at most 20 mm.
    if not (0 < u <= 1 and sign in (-1, 1) and length >= 0 and span >= 0):
        raise ValueError("Invalid request")
    if min(span, length) < 1e-7:
        return u
    bound = length * (1 + 20 / span)
    return max(min(u + sign * 2.99 / bound, 1.0), min(u, 1 / 3))


def targets(p, ops, sign):
    result = []
    for v in ops:
        if v[0] == "seam_equal":
            result.append(v)
        elif v[0] == "gather":
            e = p.edge(tuple(v[1]))
            d = float(np.abs(e.pts[-1] - e.pts[0]).sum())
            u = request(1 / v[3], e.length(), d, sign)
            result.append([*v[:3], 1 / u])
        else:
            raise ValueError("Unexpected policy")
    return result


def predict(t, b):
    d = t["drawing"]
    old = t["solutions"]["independent"]
    out = {
        "eligible": 0,
        "fallback": {k: 0 for k in POLICIES},
        "solutions": {k: old for k in POLICIES},
    }
    if d["status"] != "ok" or old["status"] != "ok":
        return out
    obj = d["geometry"]
    p = parse_output(compact(obj), "geometry")[0]
    ops = sorted(expand(obj, b["rules"]["independent"]), key=lambda v: pair(*v[1:3]))
    q = restore(p, **old["step"])
    if not any(v[0] == "gather" for v in ops) or any(residual(q, v) > 3 for v in ops):
        return out
    out["eligible"] = 1
    for name in POLICIES:
        aux = (
            ops if name == "margin" else targets(p, ops, 1 if name == "longer" else -1)
        )
        ev = attempt(p, aux, True, name != "margin")
        if ev["status"] == "ok":
            candidate = restore(p, **ev["step"])
            if all(residual(candidate, v) <= 3 for v in ops):
                out["solutions"][name] = ev
                continue
        out["fallback"][name] = 1
    return out


def run(base, transport, out, first):
    part = "first" if first else "all"
    n = 8 if first else 500
    _, bf = prior(base)
    tm, tf = inputs(transport, part, "transport_gather_span")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or len(tf) != n
        or tm["base"] != digest(base / "all/done.json")
    ):
        raise ValueError("Wrong draw")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "free_boundary_lengths",
                    "run_free_boundary",
                    "predict_inverse_gather",
                    "transport_gather_span",
                    "repair_rectangular_panels",
                    "shared_lengths",
                    "score_stitch_program",
                    "draw_port_stream",
                    "compare_vertex_transfer",
                    "direct_gather_mode",
                )
            ),
            "base": tm["base"],
            "transport": digest(transport / "protocol.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    record_json(
        out / ("input_" + part + ".json"),
        {"source": stamp, "input": digest(transport / part / "done.json")},
    )
    files = {}
    for i in range(1, n + 1):
        b = checked(base, bf, i)
        t = checked(transport, tf, i)
        f = out / f"case_{i:03d}.json"
        if t["base"] != bf[f.name]:
            raise ValueError("Unpaired base")
        record_json(
            f, {"rank": i, "source": stamp, "input": tf[f.name], **predict(t, b)}
        )
        files[f.name] = digest(f)
        if i % 100 == 0:
            print(i, flush=True)
    finish(out, part, files)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "transport", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
