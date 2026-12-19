"""Reference-assisted diagnosis of image sensitivity in matched local graph contrasts."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import networkx as nx
import numpy as np
import torch
from audit_sewn_order import incidence
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_typed_links import SUPPORT
from local_choices import FROZEN, recover
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read
from propose_bundle_graphs import Search
from repeat_typed_draw import restore
from repeat_typed_fit import ARMS, SEED
from repeat_typed_grade import ALL
from score_coupled_images import cohort
from seam_fragments import signature
from stitch_topology import structure
from train_typed_links import Slots, backbone, pool

STRATA = ("roster", "partners", "multiplicity")
TOL = 1e-7


def graphs(targets):
    buckets = defaultdict(list)
    rows = []
    for i, data in enumerate(targets):
        g = incidence(data)
        roster = frozenset(g.nodes)
        counts = Counter(tuple(sorted(e)) for e in g.edges())
        cats = {(p,): int(g.degree(p)) for p in roster} | dict(counts)
        # Exact graph equality ignores names. Use invariants only as a prefilter.
        bucket = buckets[
            tuple(sorted((g.degree(p), g.number_of_edges(p, p)) for p in g))
        ]
        for tag, old in bucket:
            if nx.is_isomorphic(g, old):
                break
        else:
            tag = i
            bucket.append((i, g))
        rows.append((roster, counts, cats, tag))
    return rows


def neighbors(rows, i):
    roster, counts, _, tag = rows[i]
    best = {}
    for j, (other, links, _, key) in enumerate(rows):
        if key == tag:
            continue
        k = (
            "roster"
            if roster != other
            else ("partners" if counts.keys() != links.keys() else "multiplicity")
        )
        d = len(roster ^ other) + sum(
            abs(counts[t] - links[t]) for t in counts.keys() | links.keys()
        )
        if d <= 0:
            raise ValueError("Indistinguishable references")
        if k not in best or d < best[k][0]:
            best[k] = (d, [])
        if d == best[k][0]:
            best[k][1].append(j)
    return best


def masses(keys, vocab, z, rows):
    # Rows are image queries, columns are requested reference graphs.
    # Subtract the log mass of the absent option once per group for stability.
    z = np.asarray(z, dtype=np.float64)
    if z.shape != (len(rows), sum(map(len, vocab))) or not np.isfinite(z).all():
        raise ValueError("Unaligned logits")
    lookup = {}
    offset = 0
    for raw, choices in zip(keys, vocab, strict=True):
        k = tuple(raw)
        if choices[0] or any(not v for v in choices[1:]):
            raise ValueError("Unexpected absence")
        groups = defaultdict(list)
        for j, v in enumerate(choices[1:], 1):
            groups[sum(v) if len(k) == 1 else len(v)].append(offset + j)
        for cat, ix in groups.items():
            lookup[k, cat] = np.logaddexp.reduce(z[:, ix], axis=1) - z[:, offset]
        offset += len(choices)
    out = np.zeros((len(rows), len(rows), 2))
    available = []
    for t, (_, _, cats, _) in enumerate(rows):
        ok = all(item in lookup for item in cats.items())
        available.append(ok)
        if ok:
            for item in sorted(cats.items()):
                out[:, t, len(item[0]) - 1] += lookup[item]
    return out, available


def margins(mat, i, j):
    n = len(mat)
    if n % 2:
        raise ValueError("Expected even comparison bank")
    a, b = (i + n // 2) % n, (j + n // 2) % n
    u = mat[i, i] - mat[i, j]
    v = mat[j, j] - mat[j, i]
    rotated = mat[a, i] - mat[a, j] + mat[b, j] - mat[b, i]
    return [*u.tolist(), *v.tolist(), float(rotated.sum())]


def verdict(row):
    p, q, r, s, t = row
    u, v = p + q, r + s

    def win(x):
        return float(x > TOL) + 0.5 * (abs(x) <= TOL)

    return {
        "single": win(u),
        "both": int(min(u, v) > TOL),
        "swap": win(u + v),
        "rotated": win(t),
        "same": int((u > TOL and v < -TOL) or (v > TOL and u < -TOL)),
        "panel": win(p + r),
        "pair": win(q + s),
    }


def evaluate(i, rows, mats, available, grade, source):
    rec = {
        "rank": i + 1,
        "input": source,
        "unseen": grade["unseen"],
        "novel": grade["novel"],
        "available": available[i],
        "miss": {
            s: {k: 1 - grade["runs"][s]["scores"][k]["incidence"] for k in ARMS}
            for s in ALL
        },
        "comparisons": {},
    }
    for label, (distance, js) in neighbors(rows, i).items():
        scored = [j for j in js if available[i] and available[j]]
        rec["comparisons"][label] = {
            "distance": distance,
            "closest": [j + 1 for j in js],
            "scored": [j + 1 for j in scored],
            "equal": sum(
                len(rows[i][0]) == len(rows[j][0])
                and rows[i][1].total() == rows[j][1].total()
                for j in scored
            ),
            "runs": {
                s: {k: [margins(mats[int(s), k], i, j) for j in scored] for k in ARMS}
                for s in ALL
            },
        }
    return rec


def ppm(x):
    return round(1e6 * sum(x) / len(x)) if len(x) else -1


def tables(rows, first):
    out = []
    for tag, n in SUPPORT.items():
        group = [r for r in rows if tag == "all" or r[tag]]
        if not first and len(group) != n:
            raise ValueError("Wrong cohort")
        if not group:
            continue
        for label in STRATA:
            have = [r for r in group if label in r["comparisons"]]
            ok = [r for r in have if r["comparisons"][label]["scored"]]
            c = [r["comparisons"][label] for r in ok]
            base = {
                "support": tag,
                "stratum": label,
                "n": len(group),
                "missing": sum(not r["available"] for r in group),
                "no_foil": len(group) - len(have),
                "unsupported": len(have) - len(ok),
                "anchors": len(ok),
                "candidates": sum(
                    len(r["comparisons"][label]["closest"]) for r in have
                ),
                "scored": sum(len(v["scored"]) for v in c),
                "distinct": len({j for v in c for j in v["scored"]}),
                "equal_ppm": ppm([v["equal"] / len(v["scored"]) for v in c]),
            }
            for k in ARMS:
                for s in ALL:
                    per = [[verdict(z) for z in v["runs"][s][k]] for v in c]
                    miss = [r["miss"][s][k] for r in ok]
                    metrics = {}
                    for m in verdict([0] * 5):
                        x = [sum(z[m] for z in a) / len(a) for a in per]
                        metrics[m] = ppm(x)
                        metrics["miss_" + m] = ppm(
                            [y for y, h in zip(x, miss, strict=True) if h]
                        )
                    out.append(dict(**base, arm=k, seed=s, miss=sum(miss), **metrics))
    return {"exchange_scores.csv": out}


@torch.no_grad()
def run(features, data, serial, plain, root, paired, refs, first, published):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, x, cfg = backbone(features, data, serial, plain, "val")
    src = [root / "typed_draw", root / "typed_repeat_draw"]
    a, ai = inputs(src[0], "all", "plan_typed_links")
    b, bi = inputs(src[1], "all", "repeat_typed_draw")
    fit = root / "typed_fit/all"
    m = read(fit / "done.json")
    if not (
        tuple(digest(p / "all/done.json") for p in src) == FROZEN
        and a["paired"] == b["paired"] == cfg["paired"]
        and len(x) == 500
        and b["baseline"] == FROZEN[0]
        and a["fit"] == digest(fit / "done.json")
        and b["fit"] == digest(root / "typed_repeats/all/done.json")
    ):
        raise ValueError("Unpaired inputs")
    dec, bank, scores, _ = restore(root, data, plain, cfg, x)
    search = Search(dec.keys, dec.vocab)
    for k in ARMS:
        net = Slots(x.size(1), [range(j) for j in m["width"]])
        file = fit / (k + ".pt")
        if digest(file) != m["fits"][k]["hash"]:
            raise ValueError("Old weights")
        net.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
        net.eval()
        z = torch.cat([net.net(x[:112]), net.net(x[112:])])
        scores[SEED, k] = (
            z.numpy(),
            pool(z, torch.tensor(m["parent"]), len(bank)).numpy(),
        )
    meta = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "helpers": {
            **a["helpers"],
            **b["helpers"],
            **signature(
                (
                    "local_choices",
                    "audit_sewn_order",
                    "stitch_topology",
                    "grade_typed_links",
                    "repeat_typed_grade",
                    "score_coupled_images",
                    "plan_typed_links",
                    "repeat_typed_draw",
                    "propose_bundle_graphs",
                )
            ),
        },
        "plan": digest(Path("docs/graph-image-exchange.md")),
        "paired": cfg["paired"],
        "sources": list(FROZEN),
        "fit": a["fit"],
    }
    trail = root / "typed_repeat_grade"
    prior, ids = inputs(trail, "all", "repeat_typed_grade")
    base, _ = inputs(root / "typed_grade", "all", "grade_typed_links")
    if not (
        prior["predictions"] == FROZEN[1]
        and prior["baseline"] == digest(root / "typed_grade/all/done.json")
        and base["refs"] == digest(refs)
        and base["draw"] == FROZEN[0]
        and digest(paired / "paired.json") == cfg["paired"]
    ):
        raise ValueError("Wrong grade inputs")
    meta.update(grade=digest(trail / "all/done.json"), refs=digest(refs))
    for i in range(1, 501):
        filename = f"case_{i:03d}.json"
        old = checked(src[0], ai, i)
        rep = checked(src[1], bi, i)
        if rep["input"] != ai[filename]:
            raise ValueError("Wrong design")
        runs = {str(SEED): {k: old["plans"][k] for k in ARMS}, **rep["plans"]}
        recover(search, bank, runs, scores, i)
    print("Replayed nine original fits", flush=True)
    targets = [structure(json.loads(r["geometry_text"])) for r in cohort(paired, refs)]
    refs_graph = graphs(targets)
    mats = {}
    available = None
    for key, (_, z) in scores.items():
        mats[key], flags = masses(dec.keys, dec.vocab, z, refs_graph)
        if available is not None and flags != available:
            raise ValueError("Different supports")
        available = flags
    rows = []
    for i in PILOT if first else range(1, 501):
        filename = f"case_{i:03d}.json"
        grade = checked(trail, ids, i)
        if grade["input"][0] != bi[filename]:
            raise ValueError("Mismatched evaluation")
        rows.append(evaluate(i - 1, refs_graph, mats, available, grade, ids[filename]))
    out = root / "graph_exchange"
    data = tables(rows, first)
    if not published:
        seal(out, meta, rows, first, data)
    part = "first" if first else "all"
    saved, idx = inputs(out, part, Path(__file__).stem)
    if saved != meta:
        raise ValueError("Different configuration")
    for r in rows:
        if {**r, "source": digest(out / "protocol.json")} != checked(
            out, idx, r["rank"]
        ):
            raise ValueError("Different comparison")
    for name, table in data.items():
        content = render(table)
        if (
            content != (out / part / name).read_bytes()
            or published
            and content != Path("reports", name).read_bytes()
        ):
            raise ValueError("Changed table")
        print(name, digest(out / part / name))
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    for k in ("first", "published"):
        g.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
