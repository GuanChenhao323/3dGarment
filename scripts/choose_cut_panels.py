"""Choose between sealed vertex proposals using cut geometry and predicted stitch passes only."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from exchange_panels import closure
from free_boundary_lengths import restore
from grade_stitch_vertex import RULES, sealed
from guard_cut_geometry import failures
from metric_policy_factorial import restrict
from predict_stitch_program import digest, read, record_json
from score_stitch_program import parse_output
from score_stitch_vertex import compare
from seam_fragments import signature

from sewable.check.seamline import seam_line_residual
from sewable.core.geometry import Arc
from sewable.gen.stitch_program import compact, expand

CHOICES = ("paired", "whole", "closure", "bounded")


def certified(a, b):
    """Sufficient L1 certificate for all curve parameters. Reject arc substitutions."""
    if a.endpoints != b.endpoints:
        return False
    for x, y in zip(a.edges, b.edges, strict=True):
        if x.kind != y.kind or isinstance(x, Arc):
            return False
        delta = np.asarray(x.pts) - np.asarray(y.pts)
        if not np.isfinite(delta).all() or np.max(np.abs(delta).sum(1)) > 10.00001:
            return False
    return True


def forced(seeds, blocked, tables):
    """Find the inclusion-minimal switch set keeping every previously passing operation."""
    requires = defaultdict(set)
    conflicts = []
    for a, b, values in tables:
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite relation")
        if values[0] > 3:
            continue
        if a != b:
            if values[1] > 3:
                requires[b].add(a)
            if values[2] > 3:
                requires[a].add(b)
        if values[3] > 3:
            conflicts.append((a, b))
    selected = closure(seeds, requires)
    if selected & blocked or any(a in selected and b in selected for a, b in conflicts):
        return None
    return selected


def tables(left, right, ops):
    out = []
    for op in ops:
        a, b = map(tuple, op[1:3])
        x = [p.edge(a).length() for p in (left, right)]
        y = [p.edge(b).length() for p in (left, right)]
        out.append(
            (
                a[0],
                b[0],
                [
                    seam_line_residual(op[0], s, t, op[3] if len(op) > 3 else None)
                    for s in x
                    for t in y
                ],
            )
        )
    return out


def splice(p, q, names):
    mixed = p.copy()
    for name in names:
        mixed.panels[name] = q.panels[name]
    return mixed


def proposal(d, k, paired, local):
    src = d["paired"]["geometry"]
    alt = d["local"]["geometry"]
    if src["stitches"] != alt["stitches"]:
        raise ValueError("Different addresses")
    p, q = (parse_output(compact(obj), "geometry")[0] for obj in (src, alt))
    for item in (paired, local):
        if item["status"] != "ok":
            raise ValueError("Unavailable projection")
    left = restore(p, **paired["step"])
    right = restore(q, **local["step"])
    codes = [0] * len(src["stitches"]) if k == "equal" else restrict(d["rules"][k])
    return p, left, right, expand(src, codes)


def inspect(origin, p, q, ops):
    bad, donor = failures(p), failures(q)
    seeds = {k[0] for k in bad}
    blocked = {k[0] for k in donor}
    result = {
        "failures": dict(Counter(k[1] for k in bad.elements())),
        "local_failures": dict(Counter(k[1] for k in donor.elements())),
        "failed_panels": sorted(seeds),
        "blocked_panels": sorted(blocked),
    }
    switch = forced(seeds, blocked, tables(p, q, ops)) if seeds else set()
    bound = switch is not None and all(
        certified(origin.panels[name], q.panels[name]) for name in switch
    )
    choices = {
        "paired": set(),
        "whole": set(p.panels) if seeds and not blocked else set(),
        "closure": switch or set(),
        "bounded": switch if bound else set(),
    }
    before = compare(p, ops)
    for mode, names in choices.items():
        if names:
            mixed = splice(p, q, names)
            if failures(mixed):
                raise ValueError("Still not cuttable")
            after = compare(mixed, ops)
        else:
            after = before
        if mode in ("closure", "bounded") and not after <= before:
            raise ValueError("Lost protected pass")
        result[mode] = {
            "names": sorted(names),
            "repaired": len(before - after),
            "harmed": len(after - before),
            "predicted_over": len(after),
        }
    return result


def run(pred, solve, local, out, first):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    part = "first" if first else "all"
    filesets = []
    sources = []
    for folder, script, key in (
        (pred, "predict_stitch_vertex", None),
        (solve, "solve_stitch_vertex", "input"),
        (local, "compare_local_vertex", "pred"),
    ):
        meta = read(folder / "protocol.json")
        if (
            meta["code"] != digest(Path(__file__).with_name(script + ".py"))
            or meta["helpers"] != signature(meta["helpers"])
            or (key and meta[key] != sources[0])
            or (not key and meta["small"])
        ):
            raise ValueError("Different source")
        sources.append(digest(folder / "protocol.json"))
        filesets.append(sealed(folder, part))
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "sources": sources,
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "score_stitch_vertex",
                    "grade_stitch_vertex",
                    "exchange_panels",
                    "free_boundary_lengths",
                    "guard_cut_geometry",
                    "metric_policy_factorial",
                    "score_stitch_program",
                )
            ),
            "checks": {
                k: digest(Path("sewable/check") / k)
                for k in ("config.py", "t1_cut.py", "seamline.py")
            },
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    counts = Counter()
    for i in range(1, (8 if first else 500) + 1):
        name = f"case_{i:03d}.json"
        path = out / name
        hashes = [digest(root / name) for root in (pred, solve, local)]
        if hashes != [v[name] for v in filesets]:
            raise ValueError("Unsealed input")
        if not path.exists():
            d, a, b = [read(root / name) for root in (pred, solve, local)]
            if (
                not i == d["rank"] == a["rank"] == b["rank"]
                or [r["source"] for r in (d, a, b)] != sources
                or not a["prediction"] == b["prediction"] == hashes[0]
            ):
                raise ValueError("Changed input")
            cache = {}
            result = {}
            for k in RULES:
                s, t = a["paths"]["paired"][k], b["paths"][k]
                raw = proposal(d, k, s, t)
                key = compact([s, t, raw[3]])
                if key not in cache:
                    cache[key] = inspect(*raw)
                result[k] = cache[key]
            record_json(
                path, {"source": stamp, "hashes": hashes, "rank": i, "choices": result}
            )
        r = read(path)
        if not r["rank"] == i or r["hashes"] != hashes or r["source"] != stamp:
            raise ValueError("Changed result")
        for k, v in r["choices"].items():
            for m in CHOICES:
                counts[k, m] += int(bool(v[m]["names"]))
        files[name] = digest(path)
        if i % 50 == 0:
            print(i, flush=True)
    folder = out / part
    folder.mkdir(exist_ok=True)
    record_json(folder / "done.json", {"source": stamp, "files": files})
    print("complete", len(files), dict(counts), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("pred", "solve", "local", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
