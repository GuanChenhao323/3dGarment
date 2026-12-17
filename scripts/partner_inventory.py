"""Measure which partner alternatives coexist for Joint's predicted panel names."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import networkx as nx
from boundary_bundles import train_rows
from check_plan_evidence import render
from check_slot_incidence import isomorphic, reference, trace
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read
from score_coupled_images import cohort
from seam_fragments import signature

REGIONS = {
    "all": 500,
    "names": 387,
    "neighbors": 69,
    "focus": 59,
    "unseen": 111,
    "novel": 42,
}
SOURCES = {
    "presence_grade": (
        "grade_presence_mass",
        "299aa57d42566a64e9426059313bb694fa8421b042f09800d826dd3042ca7ff6",
    ),
    "presence_mass": (
        "plan_presence_mass",
        "4a041bb131efc6bed084b53b986ca034d522a212d617771fedf338c72248391c",
    ),
}


def named(data, slots=None):
    sizes, seams = data
    names = tuple(sorted(slots if slots is not None else sizes))
    if len(set(names)) != len(sizes) or len(names) != len(sizes):
        raise ValueError("Invalid slots")
    title = dict(zip(sorted(sizes), names, strict=True))
    c = Counter(tuple(sorted((title[a], title[b]))) for (a, _), (b, _), _ in seams)
    return names, tuple(sorted((a, b, n) for (a, b), n in c.items()))


def inventory(data, paired, cfg):
    keys, vocab, ids, _ = train_rows(data, paired, cfg, 10000)
    out = defaultdict(Counter)
    indices = ids.numpy()
    offset = 0
    for i, opts in enumerate(vocab):
        indices[:, i] -= offset
        offset += len(opts)
    for row in indices:
        v = [(keys[j], vocab[j][row[j]]) for j in row.nonzero()[0]]
        names = tuple(k[0] for k, _ in v if len(k) == 1)
        graph = tuple((k[0], k[1], len(links)) for k, links in v if len(k) == 2)
        if (
            not names
            or not graph
            or names != tuple(sorted(names))
            or graph != tuple(sorted(graph))
        ):
            raise ValueError("Empty or unordered training graph")
        out[names][graph] += 1
    return out


def simple(edges):
    return tuple((a, b) for a, b, _ in edges if a != b)


def build(names, edges, full):
    g = nx.Graph()
    g.add_nodes_from(names)
    for a, b, n in edges:
        if full or a != b:
            g.add_edge(a, b, count=n)
    if len(g) != len(names):
        raise ValueError("Missing panel")
    return g


def mode(counts):
    return min(counts, key=lambda k: (-counts[k], k))


def choose(counts, base):
    freq = Counter()
    for e, n in counts.items():
        freq[simple(e)] += n
    if not freq:
        return base
    key = mode(freq)
    return mode({e: n for e, n in counts.items() if simple(e) == key})


def evaluate(pred, target, counts):
    names, base = pred
    truth, want = target
    pick = choose(counts, base)
    ans = {"available": int(bool(counts)), "support": sum(counts.values())}
    for level, full in (("adj", False), ("graph", True)):

        def key(e, full=full):
            return e if full else simple(e)

        match = isomorphic if full else nx.is_isomorphic
        ref = build(truth, want, full)
        old = build(names, base, full)
        candidates = {key(e): build(names, e, full) for e in counts}
        reps = []
        for g in candidates.values():
            if not any(match(g, v) for v in reps):
                reps.append(g)
        ok = match(old, ref)
        now = match(build(names, pick, full), ref)
        block = {
            "choices": len(candidates),
            "classes": len(reps),
            "multiple": len(candidates) > 1,
            "distinct": len(reps) > 1,
            "aliases": len(reps) < len(candidates),
            "base": ok,
            "mode": now,
            "gain": now and not ok,
            "loss": ok and not now,
        }
        for label, p, q in (
            (
                "named",
                key(base) in candidates,
                truth == names and key(want) in candidates,
            ),
            (
                "anon",
                any(match(g, old) for g in reps),
                any(match(g, ref) for g in reps),
            ),
        ):
            for tag, x in (
                ("both", p and q),
                ("target_only", q and not p),
                ("pred_only", p and not q),
                ("neither", not p and not q),
            ):
                block[label + "_" + tag] = x
        ans.update({level + "_" + k: int(v) for k, v in block.items()})
    return ans


def decision(d):
    a = d["adj_named_both"]
    b = d["adj_named_target_only"]
    return {
        "both": a,
        "target_only": b,
        "next": "instructions" if a >= 30 else "combinations" if b >= 30 else "links",
    }


def tables(rows):
    scores = []
    for tag, n in REGIONS.items():
        g = [r["metrics"] for r in rows if tag in r["tags"]]
        if len(g) != n:
            raise ValueError("Wrong stratum")
        scores.append(dict(region=tag, n=n, **{k: sum(x[k] for x in g) for k in g[0]}))
    focus = next(d for d in scores if d["region"] == "focus")
    if (
        scores[0]["graph_base"] != 316
        or focus["adj_base"]
        or scores[-1]["graph_anon_both"] + scores[-1]["graph_anon_target_only"]
    ):
        raise ValueError("Changed reference")
    return {"partner_inventory.csv": scores, "partner_decision.csv": [decision(focus)]}


def run(data, root, paired, refs, first, published):
    private(root)
    src = {k: inputs(root / k, "all", s) for k, (s, _) in SOURCES.items()}
    cfg = read(data / "protocol.json")
    h = {k: digest(root / k / "all/done.json") for k in src}
    if any(h[k] != t for k, (_, t) in SOURCES.items()) or not (
        cfg["paired"]
        == digest(paired / "paired.json")
        == src["presence_mass"][0]["paired"]
        and not cfg["pilot"]
        and src["presence_grade"][0]["sources"]["presence_mass"] == h["presence_mass"]
        and read(paired / "paired.json")["val"]["source_sha256"] == digest(refs)
    ):
        raise ValueError("Unmatched archives")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "sources": h,
        "plan": digest(Path("docs/partner-inventory.md")),
        "training": digest(data / "protocol.json"),
        "helpers": {
            **src["presence_grade"][0]["helpers"],
            **signature(
                (
                    "grade_presence_mass",
                    "check_slot_incidence",
                    "boundary_bundles",
                    "score_coupled_images",
                )
            ),
        },
    }
    out = root / "partner_inventory"
    if published:
        old, f = inputs(out, "all", Path(__file__).stem)
        t = tables([checked(out, f, i) for i in range(1, 501)])
        if old != stamp or any(
            render(v) != (out / "all" / k).read_bytes()
            or render(v) != (Path("reports") / k).read_bytes()
            for k, v in t.items()
        ):
            raise ValueError("Changed published results")
        print("Verified partner inventory")
        return
    inv = inventory(data, paired, cfg)
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        sig = {k: f[f"case_{i:03d}.json"] for k, (_, f) in src.items()}
        grade, pred = [checked(root / k, f, i) for k, (_, f) in src.items()]
        if grade["input"]["presence_mass"] != sig["presence_mass"]:
            raise ValueError("Misaligned image")
        joint = pred["pred"]["joint"]
        base = named(trace(joint["plan"]["actions"]), joint["selected"])
        counts = inv.get(base[0], {})
        target = named(reference(truth[i - 1]["geometry_text"]))
        z = evaluate(base, target, counts)
        a = grade["scores"]["joint"]
        if (
            z["graph_base"] != a["incidence"]
            or z["adj_base"] != (a["reason"] not in ("panels", "neighbors"))
            or a["selected_correct"] != (base[0] == target[0])
        ):
            raise ValueError("Structural mismatch")
        tags = [t for t in grade["tags"] if t in REGIONS]
        if a["selected_correct"]:
            tags.append("names")
            if "neighbors" in tags:
                tags.append("focus")
        rows.append({"rank": i, "tags": tags, "input": sig, "metrics": z})
    summary = {} if first else tables(rows)
    seal(out, stamp, rows, first, summary)
    if not first:
        print(render(summary["partner_decision.csv"]).decode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
