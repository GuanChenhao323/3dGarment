"""PostEarly with a second solve only after a T1 failure. Use one thread per process."""

import argparse
import hashlib
from pathlib import Path

from guard_cut_geometry import failures

from experiments.structure import audit_novel_counts as old
from experiments.structure import blind_radius as src
from experiments.structure import cut_route as route
from experiments.structure import draw_novel_counts as model
from sewable.gen.stitch_program import compact

SPEC = Path("docs/cut-cascade.md")
STUDY = "cut_cascade"
ARCHIVES = {
    route.STUDY: "42f02956ca61ed4dca51006df74c27350f52e09fdc2ef999522cabbf6ff8ebd9",
    src.STUDY: "e26c3d2fe7a7a96c026258845f7b28b35a1943c54500df8a68c976e9b528bdde",
    "draw": src.ARCHIVES["draw"],
}


def execute(conditioned, neutral, rules):
    """Return the chosen branch, its native geometry, T1 failures and attempted projections."""
    a, b = src.geometry(conditioned), src.geometry(neutral)
    if (
        a is None
        or b is None
        or conditioned["geometry"]["stitches"] != neutral["geometry"]["stitches"]
    ):
        raise ValueError("Need two drafts with common operands")
    src.motion.peak(a, b)
    calls = {}

    def project(key, d, p, radius):
        sol = src.project(d, {key: rules}, radius)[key]
        if sol["status"] != "ok":
            raise ValueError(f"{key} projection failed")
        q = src.solver.restore(p, **sol["step"])
        if src.motion.peak(p, q) > radius + 1e-5:
            raise ValueError("Local motion exceeded")
        calls[key] = sol
        return q, failures(q)

    q, bad = project("early", conditioned, a, 10.0)
    if bad:
        radius = src.budget(src.motion.peak(b, q))
        w, other = project("wide", neutral, b, radius)
        if not other:
            return "wide", w, other, calls
    return "early", q, bad, calls


def evaluate(items, sig):
    prior, blind, draw = items
    if prior["input"][:2] != sig[1:] or blind["input"][0] != sig[2]:
        raise ValueError("Mismatched archive")
    x = draw["drawings"][draw["owners"]["joint"]]
    a = x["entries"]["separate"]
    e, d = a["drawing"], x["free"]["drawing"]
    k, q, issues, calls = execute(e, d, a["rules"])
    # No archived outcomes enter execute. Only now compare all live calls.
    original = {"early": a["solution"], "wide": blind["solutions"]["wide"]}
    for method, v in calls.items():
        if v != original[method]:
            raise ValueError("Changed projection")
    if (
        k != prior["choices"]["post_early"]
        or route.encode(issues) != prior["errors"][k]
    ):
        raise ValueError("Different decision or final cut")
    if ("wide" in calls) != bool(prior["errors"]["early"]):
        raise ValueError("Unexpected fallback count")
    p = src.geometry(e if k == "early" else d)
    target = src.solver.restore(p, **original[k]["step"])
    if src.motion.peak(target, q) != 0 or compact(target.to_json()) != compact(
        q.to_json()
    ):
        raise ValueError("Different geometry")
    return {
        "choice": k,
        "calls": len(calls),
        "cut": int(bool(issues)),
        "digest": hashlib.sha256(compact(q.to_json()).encode()).hexdigest(),
    }


def tables(rows):
    return {
        "cut_cascade.csv": [
            {
                "n": len(rows),
                "calls": sum(r["calls"] for r in rows),
                "fallback": sum(r["calls"] == 2 for r in rows),
                "selected_wide": sum(r["choice"] == "wide" for r in rows),
                "cut": sum(r["cut"] for r in rows),
                "saved": sum(2 - r["calls"] for r in rows),
            }
        ]
    }


def run(root, published, full):
    old.private(root)
    arc = [(root / k, old.bind(root / k, h)) for k, h in ARCHIVES.items()]
    out = root / STUDY
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": old.digest(SPEC),
        "archives": ARCHIVES,
        "cut": old.digest(Path(route.t1_cut.__file__)),
        "route": old.digest(Path(route.__file__)),
        "config": repr(route.CheckConfig()),
        "projection": old.digest(Path(src.__file__)),
        "helpers": model.signature(
            (
                "free_boundary_lengths",
                "guard_cut_geometry",
                "free_pair_readout",
                "predict_receiver",
            )
        ),
    }
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", stamp)
    if old.read(out / "protocol.json") != stamp:
        raise ValueError("Source drift")
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            sig = [f[f"case_{i:03d}.json"] for _, f in arc]
            items = [old.checked(d, f, i) for d, f in arc]
            z = evaluate(items, sig)
            rows.append({"rank": i, "input": sig, **z})
            if i % 25 == 0:
                print(i, flush=True)
        model.save(out, part, rows, published, tables(rows) if n == 500 else None)
        if not published and not full:
            break


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--published", action="store_true")
    cli.add_argument("--full", action="store_true")
    run(**vars(cli.parse_args()))
