"""Mix matched 8B panel chords on predicted addresses, without reference labels."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from anonymous_pattern import name
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from drawing_context_identity import PROJ, panel_keys
from marginal_draw import seal
from paired_endpoint import DEVELOPMENT, locked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from project_stitch_addresses import answers
from score_stitch_program import ERRORS, parse_output
from seam_fragments import signature
from single_draft_projection import DRAW, GUIDED
from stitch_topology import structure

PLAN = Path("docs/panel-chord-transfer.md")
FILES = {
    "single_draft_projection": "single_draft_projection",
    "local_draft_guidance": "local_draft_guidance",
    "draw": "draw_conditional_links",
}
METHODS = ("original", "aligned", "shift", "scale")


def array(v):
    a = np.asarray(v, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] != 2 or len(a) < 3 or not np.isfinite(a).all():
        raise ValueError("Bad vertex array")
    return a


def centered(v):
    return v - v.mean(0)


def radius(v):
    return float(np.linalg.norm(centered(v)) / np.sqrt(len(v)))


def combine(v, a, b):
    if (
        v.shape != a.shape
        or v.shape != b.shape
        or min(radius(x) for x in (v, a, b)) <= 0
    ):
        raise ValueError("Incompatible panels")

    def mix(w):
        return v + 0.25 * (centered(w) - centered(v))

    r = {
        "original": v,
        "aligned": mix(a),
        "shift": mix(b),
        "scale": v + 0.25 * (radius(a) / radius(v) - 1) * centered(v),
    }
    if any(
        not np.allclose(x.mean(0), v.mean(0), rtol=0, atol=1e-7) for x in r.values()
    ):
        raise ValueError("Changed centroid")
    return {k: x.tolist() for k, x in r.items()}


def rotate(groups):
    sources = {}
    for group in groups.values():
        ranks = [i for i, k in group]
        if ranks != sorted(set(ranks)):
            raise ValueError("Repeated source rank")
        if len(group) > 1:
            for (i, k), (j, m) in zip(group, group[1:] + group[:1], strict=True):
                if i == j or k != m:
                    raise ValueError("Bad control")
                sources[i, k] = j
    return sources


def draft(text):
    try:
        parse_output(text, "program")
    except ERRORS:
        return None
    obj = json.loads(text)
    return panel_keys(structure(obj)), {
        p["name"]: array(p["verts"]) for p in obj["panels"]
    }


def pool(texts, load):
    sources = {}
    groups = defaultdict(list)
    status = {}
    for i, text in enumerate(texts, 1):
        d = draft(text)
        status[i] = int(d is not None)
        if d is None:
            continue
        rings, vertices = d
        for k, v in load(i).items():
            if rings.get(k) == v:
                sources[i, k] = vertices[k]
                groups[k, tuple(v)].append((i, k))
    return status, sources, rotate(groups)


def retrieve(items, sig):
    d, guide, base = items
    if (
        d["input"]["local_draft_guidance"] != sig["local_draft_guidance"]
        or d["input"]["draw"] != sig["draw"]
        or d["plans"]["program"] != guide["pred"]["program"]["plan"]
    ):
        raise ValueError("Different drawing")
    owner = d["owners"]["program"]
    entry = (
        base["drawings"][base["owners"]["joint"]]["entries"]["separate"]
        if owner == "joint"
        else d["entries"][owner]
    )
    if entry["drawing"]["status"] != "ok":
        raise ValueError("Unavailable recipient")
    return entry


def named(entry, names):
    obj = entry["drawing"]["geometry"]
    if [p["name"] for p in obj["panels"]] != [
        name(i) for i in range(len(names))
    ] or sorted(set(names)) != names:
        raise ValueError("Incorrect anonymous order")
    mapping = {name(i): k for i, k in enumerate(names)}
    sizes, links = structure(obj)

    def tr(a):
        return (mapping[a[0]], a[1])

    g = (
        {mapping[k]: v for k, v in sizes.items()},
        [(tr(a), tr(b), f) for a, b, f in links],
    )
    return panel_keys(g), {mapping[p["name"]]: array(p["verts"]) for p in obj["panels"]}


def run(root, val, first):
    private(root)
    locked(val / "graded.json", DEVELOPMENT)
    src = {k: inputs(root / k, "all", v) for k, v in FILES.items()}
    h = {k: digest(root / k / "all/done.json") for k in FILES}
    if list(h.values()) != [PROJ, GUIDED, DRAW]:
        raise ValueError("Different recipient")
    cases, texts, _ = answers(val.parent / "paired", val, False)

    def load(i):
        path = "local_draft_guidance"
        d = checked(root / path, src[path][1], i)
        g = d["pred"]["program"]
        from check_slot_incidence import trace

        sizes, links = trace(g["plan"]["actions"])
        names = g["selected"]

        def rename(a):
            return (names[a[0]], a[1])

        # Trace records traversal direction, while operand order is needed here.
        from anonymous_pattern import plan

        _, pairs, _ = plan(g["plan"]["actions"])
        lut = {name(j): j for j in sizes}

        def addr(a):
            return rename((lut[a[0]], a[1]))

        keyed = [(addr(a), addr(b), f) for a, b, f in pairs]
        if len(keyed) != len(links):
            raise ValueError("Stitch count drift")
        return panel_keys(({names[j]: s for j, s in sizes.items()}, keyed))

    valid, raw, rot = pool(texts["program"], load)
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "sources": h,
        "plan": digest(PLAN),
        "development": DEVELOPMENT,
        "helpers": signature(
            (
                *FILES.values(),
                "drawing_context_identity",
                "anonymous_pattern",
                "check_slot_incidence",
                "score_stitch_program",
                "project_stitch_addresses",
                "marginal_draw",
                "stitch_topology",
            )
        ),
    }
    rows = []
    for i in PILOT if first else range(1, 501):
        sig = {k: f[f"case_{i:03d}.json"] for k, (_, f) in src.items()}
        items = [checked(root / k, f, i) for k, (_, f) in src.items()]
        rings, verts = named(
            retrieve(items, sig), items[1]["pred"]["program"]["selected"]
        )
        if rings != load(i) or items[0]["design"] != cases[i - 1]["design_id"]:
            raise ValueError("Address drift")
        candidates = {}
        for k, x in verts.items():
            if (i, k) in rot:
                j = rot[i, k]
                candidates[k] = {
                    "source": j,
                    "vertices": combine(x, raw[i, k], raw[j, k]),
                }
        rows.append(
            {
                "rank": i,
                "input": sig,
                "design": items[0]["design"],
                "rings": rings,
                "valid": valid[i],
                "eligible": [k for k in rings if (i, k) in raw],
                "candidates": candidates,
            }
        )
    seal(root / "panel_chord_transfer", stamp, rows, first)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "val"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
