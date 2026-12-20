"""Compare exact single-score bounds, fixing the chosen Shape roles and ease."""

import argparse
import math
from fractions import Fraction
from pathlib import Path

from bound_monotone_gathers import MIN, SEAL, intervals, optimize, witness
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from predict_gather_context import CONTEXT, PLAN
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature

PRED = "0e1582034ca08703650ac1ab0dec74aaf2738a3bffb3e90ac3c152cf4c2377ed"
CONTROL = "0e33e1cf7d6c0d267d8eec53ef8af557653037bd1ad36e2d9cc9815f14c946de"
METHODS = ("constant", "ratio", *CONTEXT)


def evaluate(a, raw, method):
    if any(r["kind"] == "ease" and not r["original"] for r in a):
        return None, False
    if {tuple(r["u"]) for r in a if r["kind"] == "gather"} != set(raw):
        raise ValueError("Gather addresses changed")
    ok = True
    req = set()
    for r in a:
        if r["kind"] != "gather" or not r["y"]:
            continue
        ((x, lo, hi),) = intervals([r], "generated", "fixed")
        if method == "constant":
            x = (0, Fraction(0))
            value = MIN
        elif method == "ratio":
            value = max(MIN, x[1]) if not x[0] else None
        else:
            z = raw[tuple(r["u"])][method]
            x = (0, Fraction(z))
            value = max(MIN, Fraction(math.exp(min(3, z))))
        ok &= value is not None and lo <= value <= hi
        req.add((x, lo, hi))
    return tuple(sorted(req)), ok


def score(g, sub, method):
    cases = {}
    orig = set()
    raw_hits = set()
    for i, rows, raw, old in g:
        if old == 7:
            orig.add(i)
        for j, a in enumerate(rows):
            req, ok = evaluate(a, raw, method)
            if ok:
                raw_hits.add(i)
            if req is not None and witness(req) is not None:
                cases[i, j] = req
    best = optimize(cases, orig, False)
    keep = optimize(cases, orig, True)
    individual = {i for i, _ in cases}
    if not raw_hits <= individual or best["n"] < len(raw_hits) or keep["n"] > best["n"]:
        raise ValueError("Inconsistent monotone witness")
    info = {
        "subset": sub,
        "method": method,
        "n": len(g),
        "original": len(orig),
        "raw": len(raw_hits),
        "individual": len(individual),
        "shared": best["n"],
        "kept_max": keep["kept"],
        "add_if_kept": keep["n"] - len(orig) if keep["kept"] == len(orig) else "",
    }
    return info, {
        "best": best,
        "keep": keep,
        "raw": sorted(raw_hits),
        "individual": sorted(individual),
    }


def compute(root, first):
    path = root / "gather_witnesses"
    src = root / "gather_context"
    _, pi = inputs(src, "all", "predict_gather_context")
    _, wi = inputs(path, "all", "enumerate_gather_witnesses")
    prev = root / "monotone_gathers/all"
    if (
        digest(src / "all/done.json") != PRED
        or digest(path / "all/done.json") != SEAL
        or digest(prev / "done.json") != CONTROL
        or digest(prev / "monotone_gathers.csv") != read(prev / "done.json")["counts"]
    ):
        raise ValueError("Unsealed inputs")
    prior = read(prev / "proof.json")
    if digest(prev / "proof.json") != read(prev / "done.json")["certificate"]:
        raise ValueError("Invalid previous certificate")
    rows = []
    nonmodal = []
    for i in range(1, 9 if first else 501):
        r = checked(path, wi, i)
        p = checked(src, pi, i)
        a = r["maps"].get("shape", [])
        raw = {tuple(x["donor"]): x["raw"] for x in (p["scores"] or [])}
        if len(raw) != len(p["scores"] or []) or (p["scores"] is None and a):
            raise ValueError("Inconsistent scores")
        row = (i, a, raw, r["old"]["shape"])
        rows.append(row)
        if r["nonmodal"]:
            nonmodal.append(row)
    counts = []
    certs = []
    for j, (sub, g) in enumerate([("overall", rows), ("nonmodal", nonmodal)]):
        for method in METHODS:
            info, cert = score(g, sub, method)
            if not first and method == "ratio":
                previous = prior[j * 8]
                if (
                    cert["best"] != previous["optimum"]
                    or cert["keep"] != previous["retain"]
                ):
                    raise ValueError("Previous optimum not reproduced")
            counts.append(info)
            certs.append(cert)
            print(sub, method, info["individual"], info["shared"], flush=True)
    return counts, certs


def run(root, first, published):
    if not root.resolve().is_relative_to(Path.home() / "sim_outputs"):
        raise ValueError("Private only")
    out = root / "context_limits"
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "plan": digest(PLAN),
        "scores": PRED,
        "proof": CONTROL,
        "maps": SEAL,
        "helpers": signature(
            (
                "predict_gather_context",
                "enumerate_gather_witnesses",
                "bound_monotone_gathers",
                "check_plan_evidence",
                "compare_vertex_transfer",
                "draw_port_stream",
            )
        ),
    }
    folder = out / ("first" if first else "all")
    if not published:
        folder.mkdir(parents=True, exist_ok=True)
        record_json(out / "protocol.json", stamp)
    if read(out / "protocol.json") != stamp:
        raise ValueError("Changed protocol")
    if not first:
        prev = out / "first"
        proof = read(prev / "done.json")
        if (
            proof["source"] != digest(out / "protocol.json")
            or proof["proof"] != digest(prev / "proof.json")
            or proof["table"] != digest(prev / "context_limits.csv")
        ):
            raise ValueError("Missing pilot")
    scores, certs = compute(root, first)
    table = folder / "context_limits.csv"
    proof = folder / "proof.json"
    if not published:
        record_json(proof, certs)
        if not table.exists():
            table.write_bytes(render(scores))
    if read(proof) != certs or table.read_bytes() != render(scores):
        raise ValueError("Certificate drift")
    receipt = {
        "source": digest(out / "protocol.json"),
        "table": digest(table),
        "proof": digest(proof),
    }
    if not published:
        record_json(folder / "done.json", receipt)
    if (
        read(folder / "done.json") != receipt
        or published
        and table.read_bytes() != (Path("reports") / table.name).read_bytes()
    ):
        raise ValueError("Changed results")
    print(table.name, digest(table))
    print(folder.name, digest(folder / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    flags = p.add_mutually_exclusive_group()
    flags.add_argument("--first", action="store_true")
    flags.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
