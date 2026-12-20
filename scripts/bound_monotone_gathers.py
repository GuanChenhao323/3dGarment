"""Exact upper bounds on complete programs attainable by monotone ratio calibration."""

import argparse
from fractions import Fraction
from itertools import combinations
from pathlib import Path

import networkx as nx
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from enumerate_gather_witnesses import PLAN, READERS
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature

SEAL = "0445744fad285690b259a9729d3e4c943c527b36868f151f5091a74509ab1b55"
PILOT = "20baa4a755534bd9825c94fde580bacadc583a9f76ce8eb09dc4ab7170c6f5bb"
MIN = Fraction(11, 10)


def intervals(assign, source, ease):
    rows = set()
    for r in assign:
        if r["kind"] == "ease":
            if ease == "fixed" and not r["original"]:
                return None
            continue
        if r["kind"] != "gather":
            raise ValueError("Unknown role")
        d, l = (r["d"], r["r"]) if source == "generated" else (r["x"], r["y"])
        t, y = Fraction(r["t"]), Fraction(r["y"])
        if min(d, l, y) < 0 or t <= 0:
            raise ValueError("Invalid input")
        if not y:
            continue
        x = (0, Fraction(d) / Fraction(l)) if l else (1, Fraction(0))
        gap = 3 * t / y
        rows.add((x, max(MIN, t - gap), t + gap))
    return tuple(sorted(rows))


def witness(rows):
    # Coalesce tied abscissae before testing their common value.
    limits = {}
    for x, low, high in rows:
        a, b = limits.get(x, (MIN, high))
        limits[x] = max(a, low), min(b, high)
    value = MIN
    curve = {}
    for x, (a, b) in sorted(limits.items()):
        value = max(value, a)
        if value > b:
            return None
        curve[x] = value
    return curve


def compatible(a, b):
    # Independent check using the pairwise characterization.
    return not any(
        (x <= y and lo > hi2) or (y <= x and lo2 > hi)
        for x, lo, hi in a
        for y, lo2, hi2 in b
    )


def prove(graph, limit):
    # Verify an incumbent by a second exhaustive algorithm on bit masks.
    # A clique takes at most one vertex from any independent color class.
    vertices = sorted(
        graph, key=lambda v: (-graph.nodes[v]["weight"], -graph.degree(v), v)
    )
    ids = {v: 1 << i for i, v in enumerate(vertices)}
    nb = [sum(ids[u] for u in graph[v]) for v in vertices]
    wt = [graph.nodes[v]["weight"] for v in vertices]

    def upper(s):
        total = 0
        while s:
            avail = s
            total += wt[(avail & -avail).bit_length() - 1]
            while avail:
                u = avail & -avail
                s ^= u
                avail = (avail ^ u) & ~nb[u.bit_length() - 1]
        return total

    def check(s, score):
        if score > limit:
            raise ValueError("Better feasible clique")
        while s and score + upper(s) > limit:
            u = s & -s
            s ^= u
            j = u.bit_length() - 1
            check(s & nb[j], score + wt[j])

    check((1 << len(vertices)) - 1, 0)


def optimize(cases, original, keep):
    graph = nx.Graph()
    bonus = len(original | {v[0] for v in cases}) + 1
    for v in cases:
        graph.add_node(v, weight=1 + bonus * int(keep and v[0] in original))
    for u, v in combinations(cases, 2):
        if u[0] != v[0] and compatible(cases[u], cases[v]):
            graph.add_edge(u, v)
    chosen, score = nx.max_weight_clique(graph)
    chosen.sort()
    ids = {v[0] for v in chosen}
    count = len(ids & original)
    if len(ids) != len(chosen) or score != len(ids) + bonus * int(keep) * count:
        raise ValueError("Bad objective")
    curve = witness(row for v in chosen for row in cases[v])
    if curve is None or any(
        not lo <= curve[x] <= hi for v in chosen for x, lo, hi in cases[v]
    ):
        raise ValueError("No joint function")
    prove(graph, score)
    return {
        "n": len(ids),
        "kept": count,
        "chosen": [list(v) for v in chosen],
        "knots": [[flag, str(x), str(y)] for (flag, x), y in curve.items()],
    }


def solve(rows, reader, source, ease, sub):
    cases = {}
    orig = set()
    eligible = set()
    roles = 0
    for r in rows:
        i = r["rank"]
        if r["old"][reader] == 7:
            orig.add(i)
        if r["old"][reader] >= 3:
            roles += 1
        for j, a in enumerate(r["maps"].get(reader, ())):
            req = intervals(a, source, ease)
            if req is None:
                continue
            eligible.add(i)
            if witness(req) is not None:
                cases[i, j] = req
    optimal = optimize(cases, orig, False)
    retain = optimize(cases, orig, True)
    if retain["n"] > optimal["n"] or retain["kept"] < optimal["kept"]:
        raise ValueError("Inconsistent optima")
    individual = {i for i, _ in cases}
    counts = {
        "subset": sub,
        "reader": reader,
        "source": source,
        "ease": ease,
        "n": len(rows),
        "original": len(orig),
        "roles": roles,
        "eligible": len(eligible),
        "individual": len(individual),
        "recoverable": len(individual - orig),
        "shared": optimal["n"],
        "kept_max": retain["kept"],
        "add_if_kept": retain["n"] - len(orig) if retain["kept"] == len(orig) else "",
    }
    return counts, {"optimum": optimal, "retain": retain}


def compute(rows):
    counts = []
    certs = []
    for sub, g in [("overall", rows), ("nonmodal", [r for r in rows if r["nonmodal"]])]:
        for m in READERS:
            for source in ("generated", "supplied"):
                for ease in ("fixed", "perfect"):
                    result, cert = solve(g, m, source, ease, sub)
                    counts.append(result)
                    certs.append(cert)
    return counts, certs


def run(root, first, published):
    if not root.resolve().is_relative_to(Path.home() / "sim_outputs"):
        raise ValueError("Private study only")
    src = root / "gather_witnesses"
    if (
        digest(src / "first/done.json") != PILOT
        or digest(src / "all/done.json") != SEAL
    ):
        raise ValueError("Unsealed assignments")
    part = "first" if first else "all"
    meta, idx = inputs(src, part, "enumerate_gather_witnesses")
    out = root / "monotone_gathers"
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "plan": digest(PLAN),
        "src": SEAL,
        "nx": nx.__version__,
        "helpers": {**meta["helpers"], **signature(("enumerate_gather_witnesses",))},
    }
    if meta["plan"] != digest(PLAN):
        raise ValueError("Protocol mismatch")
    if not published:
        (out / part).mkdir(parents=True, exist_ok=True)
        record_json(out / "protocol.json", stamp)
    if read(out / "protocol.json") != stamp:
        raise ValueError("Changed protocol")
    if not first:
        p = read(out / "first/done.json")
        if (
            p["source"] != digest(out / "protocol.json")
            or p["certificate"] != digest(out / "first/proof.json")
            or p["counts"] != digest(out / "first/monotone_gathers.csv")
        ):
            raise ValueError("Pilot changed")
    rows = [checked(src, idx, i) for i in range(1, 9 if first else 501)]
    if not first and sum(r["nonmodal"] for r in rows) != 303:
        raise ValueError("Changed design group")
    counts, proof = compute(rows)
    table = out / part / "monotone_gathers.csv"
    cert = out / part / "proof.json"
    if not published:
        record_json(cert, proof)
        if not table.exists():
            table.write_bytes(render(counts))
    if read(cert) != proof or table.read_bytes() != render(counts):
        raise ValueError("Failed recomputation")
    receipt = {
        "source": digest(out / "protocol.json"),
        "input": PILOT if first else SEAL,
        "counts": digest(table),
        "certificate": digest(cert),
    }
    done = out / part / "done.json"
    if not published:
        record_json(done, receipt)
    if read(done) != receipt:
        raise ValueError("Broken receipt")
    if published and (Path("reports") / table.name).read_bytes() != render(counts):
        raise ValueError("Report changed")
    print(table.name, digest(table))
    print(part, digest(done), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    flags = p.add_mutually_exclusive_group()
    flags.add_argument("--first", action="store_true")
    flags.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
