"""Check cached reversal provenance against regenerated GarmentCode output. No relabeling."""

import argparse
import contextlib
import io
import json
import random
import re
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import yaml
from audit_seam_parity import signs
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read
from score_coupled_images import cohort
from seam_fragments import signature

from sewable.core.pattern import Pattern, derive_flips_from_placement, load_garmentcode
from sewable.gen.schema import pattern_to_obj
from sewable.harvest.reinstantiate import (
    _compare,
    _plain,
    resolve_backend,
    resolve_target,
)

LOCK = "546222edc11edc76d25cca71aed4d92f17dcec6bbcf814572ffc189dd4b3fa0d"
BACKEND = "d449629979028123a5c4dc9e732a2ec19b7fce31"
PLAN = Path("docs/native-flip-audit.md")
SRC = {
    "seam_parity": "audit_seam_parity",
    "strong_grade": "grade_stronger",
    "covariance_grade": "grade_contour_covariance",
    "contour_covariance": "contour_covariance",
}


def native(raw, normalized):
    out = {}
    for st in raw:
        if len(st) != 2 and not (len(st) == 3 and st[2] == "right_wrong"):
            raise ValueError("Unknown sewing record")
        swapped = len(st) == 2
        refs = []
        for ref in st[:2]:
            name = ref["panel"]
            p = normalized.panels[name]
            j = int(ref["edge"])
            if not 0 <= j < len(p.edges):
                raise ValueError("Bad address")
            if p.meta.get("reversed"):
                j = len(p.edges) - 1 - j
                swapped = not swapped
            refs.append((name, j))
        key = tuple(sorted(refs))
        if key in out:
            raise ValueError("Repeated record")
        out[key] = (bool(swapped), len(st))
    return out


def conflict(records):
    return int(not signs((a[0], b[0], 1 - int(f)) for (a, b), f in records.items())[0])


def flags(stitches):
    return {tuple(sorted((tuple(s.a), tuple(s.b)))): s.flip for s in stitches}


def generate(pyg, d, i, root):
    random.seed(i)
    np.random.seed(i)
    with tempfile.TemporaryDirectory(dir=root, prefix="body_") as tmp:
        f = Path(tmp) / "body.yaml"
        f.write_text(yaml.safe_dump({"body": d["body"]}))
        with (
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            body = resolve_target(pyg, "body_class")(str(f))
            program = resolve_target(pyg, "garment_factory")(
                d["design_id"], body, d["design"]
            )
            return _plain(program.assembly().spec)


def cache_path(gid):
    m = re.fullmatch(r"garments_5000_([0-9]+)__[A-Za-z0-9_-]+__[A-Za-z0-9_-]+", gid)
    if not m:
        raise ValueError("Bad cached ID")
    return Path.home() / "sim_outputs" / ("harvest_b" + m[1]) / (gid + ".pattern.json")


def voted(items, restored):
    z, r, g, c = items
    if "complete" not in z["support"]:
        return {}
    t = r["trace"] if z["vote"] == "strong" else g["traces"]["no_ease"]
    geo = c["drawings"]["no_ease"]["geometry"]
    targets = {tuple(sorted((tuple(a), tuple(b)))): f for a, b, f in restored}
    bad = 0
    for st, link in zip(geo["stitches"], t["correspondence"], strict=True):
        key = tuple(sorted(map(tuple, link["gt"])))
        bad += int(st[2] != targets.pop(key))
    if targets:
        raise ValueError("Incomplete transport")
    return {
        "vote_seams": len(geo["stitches"]),
        "old_wrong": int(z["bad"] > 0),
        "old_bad": z["bad"],
        "native_wrong": int(bad > 0),
        "native_bad": bad,
    }


def inspect(i, root, pyg, ref, items):
    file = cache_path(ref["garment_id"])
    if not file.is_file():
        return {"status": "missing", "counts": {}}
    p = Pattern.from_json(read(file))
    frozen = [v[:3] for v in json.loads(ref["geometry_text"])["stitches"]]
    cached = pattern_to_obj(p)["stitches"]
    sources = Counter(s.flip_source for s in p.stitches)
    q = p.copy()
    assigned = derive_flips_from_placement(q)
    old = flags(p.stitches)
    if len(old) != len(p.stitches):
        raise ValueError("Duplicate pair")
    n = {
        "seams": len(old),
        "placement": sources["placement"],
        "default": sources["default"],
        "other": len(old) - sources["default"] - sources["placement"],
        "replaced": assigned,
        "placement_diff": sum(v != old[k] for k, v in flags(q.stitches).items()),
        "archive_conflict": conflict(old),
    }
    out = {"cache": digest(file), "counts": n}
    if cached != frozen:
        return {**out, "status": "archive_mismatch"}
    if items[0]["gt"] != 1 - n["archive_conflict"]:
        raise ValueError("Wrong frozen assignment")
    try:
        raw = generate(pyg, p.meta, i, root)
        gen = load_garmentcode(raw)
        cmp = _compare(p, gen)
    except (
        ValueError,
        TypeError,
        ArithmeticError,
        RuntimeError,
        LookupError,
        AssertionError,
        AttributeError,
    ) as exc:
        return {**out, "status": "error", "exception": type(exc).__name__}
    if not cmp["topology_equal"]:
        return {**out, "status": "topology"}
    output = native(raw["pattern"]["stitches"], gen)
    two = {k: v for k, (v, l) in output.items() if l == 2}
    if set(old) != set(two) or flags(gen.stitches).keys() != two.keys():
        raise ValueError("Importer does not match regenerated addresses")
    complete = {k: v for k, (v, l) in output.items()}
    changed = [k for k in old if old[k] != two[k]]
    omitted = len(output) - len(two)
    n.update(
        {
            "common": len(old),
            "diff": len(changed),
            "affected": int(bool(changed)),
            "omitted": omitted,
            "with_omitted": int(bool(omitted)),
            "replay_conflict": conflict(two),
            "all_native_conflict": conflict(complete),
        }
    )
    q = p.copy()
    for s in q.stitches:
        s.flip = two[tuple(sorted((s.a, s.b)))]
    reissued = pattern_to_obj(q)["stitches"]
    if [s[:2] for s in reissued] != [s[:2] for s in cached]:
        raise ValueError("Changed canonical order")
    n.update(voted(items, reissued))
    return {
        **out,
        "status": "close" if cmp["match"] else "moved",
        "different": [
            i
            for i, (a, b) in enumerate(zip(cached, reissued, strict=True))
            if a[2] != b[2]
        ],
        "extra": [k for k in output if k not in old],
    }


def tables(rows):
    outcomes = []
    stats = []
    for tag in ("all", "complete", "together", "dispute"):
        part = [r for r in rows if tag in r["support"]]
        if (
            len(part)
            != {"all": 500, "complete": 183, "together": 94, "dispute": 3}[tag]
        ):
            raise ValueError("Wrong support")
        counts = Counter(r["status"] for r in part)
        outcomes.append(
            {
                "support": tag,
                "n": len(part),
                **{
                    k: counts[k]
                    for k in (
                        "missing",
                        "archive_mismatch",
                        "error",
                        "topology",
                        "close",
                        "moved",
                    )
                },
            }
        )
        for stage in ("cached", "matched", "close", "moved"):
            v = [
                r["counts"]
                for r in part
                if stage == "cached"
                or (stage == "matched" and r["status"] in ("close", "moved"))
                or r["status"] == stage
            ]
            keys = (
                "seams",
                "placement",
                "default",
                "other",
                "replaced",
                "placement_diff",
                "archive_conflict",
                "common",
                "diff",
                "affected",
                "omitted",
                "with_omitted",
                "replay_conflict",
                "all_native_conflict",
                "vote_seams",
                "old_wrong",
                "old_bad",
                "native_wrong",
                "native_bad",
            )
            stats.append(
                {
                    "support": tag,
                    "stage": stage,
                    "n": len(v),
                    **{k: sum(t.get(k, 0) for t in v) for k in keys},
                }
            )
    return {"native_flip_coverage.csv": outcomes, "native_flip_audit.csv": stats}


def run(root, paired, refs, first, published):
    private(root)
    src = {k: inputs(root / k, "all", v) for k, v in SRC.items()}
    h = {k: digest(root / k / "all/done.json") for k in SRC}
    parent = src["seam_parity"][0]
    if not (
        h["seam_parity"] == LOCK
        and all(h[k] == parent["sources"][k] for k in SRC if k != "seam_parity")
        and digest(paired / "paired.json") == src["contour_covariance"][0]["paired"]
    ):
        raise ValueError("Changed inputs")
    base = Path.home() / "GarmentCode"
    if subprocess.check_output(
        ["git", "-C", str(base), "rev-parse", "HEAD"], text=True
    ).strip() != BACKEND or subprocess.check_output(
        ["git", "-C", str(base), "status", "--porcelain", "--untracked-files=no"]
    ):
        raise ValueError("Backend drift")
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": digest(PLAN),
        "backend": BACKEND,
        "sources": h,
        "helpers": {**parent["helpers"], **signature(SRC.values())},
        "modules": {
            k: digest(Path(k))
            for k in (
                "sewable/core/pattern.py",
                "sewable/gen/schema.py",
                "sewable/harvest/reinstantiate.py",
            )
        },
    }
    out = root / "native_flip_audit"
    if published:
        old, f = inputs(out, "all", Path(__file__).stem)
        rows = [checked(out, f, i) for i in range(1, 501)]
        data = tables(rows)
        if old != meta or any(
            render(v) != p.read_bytes()
            for k, v in data.items()
            for p in (out / "all" / k, Path("reports") / k)
        ):
            raise ValueError("Changed tables")
        print("Verified native comparison")
        return
    truth = cohort(paired, refs)
    pyg = resolve_backend("pygarment")[0]
    if not Path(pyg.__file__).resolve().is_relative_to(base.resolve()):
        raise ValueError("Wrong backend")
    rows = []
    for i in PILOT if first else range(1, 501):
        sig = {k: f[f"case_{i:03d}.json"] for k, (_, f) in src.items()}
        items = [checked(root / k, f, i) for k, (_, f) in src.items()]
        if not all(sig[k] == items[0]["input"][k] for k in SRC if k != "seam_parity"):
            raise ValueError("Wrong record")
        result = inspect(i, root, pyg, truth[i - 1], items)
        tags = list(items[0]["support"])
        if "mesh" in items[0]:
            tags.append("dispute")
        rows.append({"rank": i, "input": sig, "support": tags, **result})
        if i % 50 == 0:
            print("audited", i, flush=True)
    print(dict(Counter(r["status"] for r in rows)))
    seal(out, meta, rows, first, {} if first else tables(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
