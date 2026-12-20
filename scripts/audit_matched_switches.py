"""Test both directions of a structural change on real matched training contexts."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from audit_option_distance import choices
from audit_option_sources import DIST
from boundary_bundles import train_rows
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_components import footprint
from draw_port_stream import checked
from grade_typed_links import SUPPORT
from marginal_draw import seal
from option_sources import columns, switches
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read
from propose_bundle_graphs import Search
from rank_seam_probability import PLANS
from seam_fragments import signature
from train_pair_readout import backbone
from train_panel_rebalance import ORIGINAL
from train_typed_links import protocol

from sewable.gen.stitch_program import compact

SPEC = Path("docs/matched-switches.md")
SOURCE = "ad65f6fe0861f3cdb3cd56e847328b49156b31799717be7b71ce4650478eb839"
SOURCES = {
    "edge_budget_plans": ("rank_edge_budgets", PLANS),
    "option_distance": ("audit_option_distance", DIST),
    "option_sources": ("audit_option_sources", SOURCE),
}


def margin(x, before, after):
    return ((2 * x - before - after) * (after - before)).sum(axis=-1)


def heldout(left, right):
    if len(left) < 2:
        return None
    a, b = [(v.sum(axis=0) - v) / (len(v) - 1) for v in (left, right)]
    z = np.r_[-margin(left, a, b), margin(right, a, b)]
    return float(np.mean((z > 0) + 0.5 * (z == 0)))


def contrast(bank, x, queries, base, goal, group):
    if np.array_equal(base[group], goal[group]):
        return {"status": "neutral"}
    keep = np.ones(len(base), bool)
    keep[group] = False

    def context_key(row):
        return row[keep].tobytes()

    if not base.dtype == goal.dtype == bank.dtype:
        raise ValueError("Context encoding")
    excluded = {context_key(base), context_key(goal)}

    def sides(row):
        ids = np.flatnonzero((bank[:, group] == row[group]).all(1))
        buckets = {}
        for idx in ids:
            buckets.setdefault(context_key(bank[idx]), []).append(int(idx))
        return buckets, len(ids)

    a, an = sides(base)
    b, bn = sides(goal)
    shared = a.keys() & b.keys()
    paired = sorted(shared - excluded)
    r = {"before": an, "after": bn, "shared": len(shared), "transfer": len(paired)}
    if not paired:
        return {
            **r,
            "status": "endpoint"
            if not an or not bn
            else "excluded"
            if shared
            else "context",
        }

    def averages(rows):
        idx = [i for k in sorted(rows.keys() - excluded) for i in rows[k]]
        return np.array([x[rows[k]].mean(axis=0) for k in paired]), x[idx].mean(axis=0)

    left, u = averages(a)
    right, v = averages(b)
    actual, shift = margin(queries, left.mean(0), right.mean(0))
    return {
        **r,
        "status": "transfer",
        "matched": float(actual),
        "rotated": float(shift),
        "unmatched": float(margin(queries[0], u, v)),
        "accuracy": heldout(left, right),
        "contexts": [[a[k], b[k]] for k in paired],
    }


def study(dec, ports, banks, x, queries, pool, dist, src):
    vals = {"fine": [], "graph": []}
    if src["distance"] <= 0:
        return vals
    menu = choices(dec, pool)
    goal = columns(dec, dist["result"]["structure"]["witness"])
    bases = [dec.offsets[:-1] + v["picks"] for v in pool["candidates"]]
    bank = banks["fine"]
    sw = switches(dec, ports, bases, goal, menu, bank)
    if sw != src["switch"] or not sw["box"]:
        raise ValueError("Stored partition changed")
    base = bases[sw["anchor"]]
    for p in sw["parts"]:
        if not p["outside"]:
            continue
        group = dec.groups[p["options"]]
        for name, rows in banks.items():
            l, r = (
                (base, goal)
                if name == "fine"
                else (dec.classes[base], dec.classes[goal])
            )
            rec = contrast(
                rows, x, queries, l.astype(rows.dtype), r.astype(rows.dtype), group
            )
            if name == "fine" and rec["after"] != p["support"]:
                raise ValueError("Replacement support changed")
            vals[name].append({"groups": group.tolist(), **rec})
    if not vals["fine"]:
        raise ValueError("Missing switch")
    return vals


def summary(items, ignore_neutral):
    parts = [p for t in items for p in t]
    if ignore_neutral:
        items = [[p for p in t if p["status"] != "neutral"] for t in items]
    ok = [t for t in items if t and all(p["status"] == "transfer" for p in t)]
    stats = {
        k: sum(p["status"] == k for p in parts)
        for k in ("neutral", "endpoint", "context", "excluded", "transfer")
    }
    acc = [p["accuracy"] for p in parts if p.get("accuracy") is not None]
    return {
        "misses": len(items),
        "parts": len(parts),
        **stats,
        "shared_contexts": sum(p.get("shared", 0) for p in parts),
        "excluded_contexts": sum(
            p.get("shared", 0) - p.get("transfer", 0) for p in parts
        ),
        "distinct_designs": sum(
            any(p["status"] != "neutral" for p in t) for t in items
        ),
        "supported": len(ok),
        **{
            k: sum(all(p[k] > 0 for p in t) for t in ok)
            for k in ("matched", "rotated", "unmatched")
        },
        "loo_parts": len(acc),
        "balanced": float(np.mean(acc)) if acc else -1.0,
    }


def gate(r):
    return int(
        r["supported"] >= 8
        and r["matched"] >= 6
        and r["matched"] >= r["rotated"] + 3
        and r["matched"] > r["unmatched"]
        and r["loo_parts"] >= 8
        and r["balanced"] >= 0.65
    )


def tables(rows):
    counts = []
    for tag, n in SUPPORT.items():
        cases = [r for r in rows if tag == "all" or r[tag]]
        g = [r for r in cases if r["fine"]]
        if len(cases) != n or len(g) != {"all": 136, "unseen": 69, "novel": 32}[tag]:
            raise ValueError("Support changed")
        for key, method, partial in (
            ("fine", "fine", False),
            ("graph", "graph", False),
            ("graph", "graph_only", True),
        ):
            r = summary([v[key] for v in g], partial)
            counts.append({"support": tag, "n": n, "method": method, **r})
    a, b, c = [x for x in counts if x["support"] == "novel"]
    if a["parts"] != 57 or a["neutral"] or b["parts"] != 57:
        raise ValueError("Wrong component count")
    return {
        "contrastedit_counts.csv": counts,
        "contrastedit_gate.csv": [{"fine": gate(a), "graph_only": gate(c)}],
    }


@torch.no_grad()
def run(features, data, serial, plain, root, paired, published):
    private(root)
    torch.set_num_threads(1)
    helpers = {}
    files = {}
    for k, (name, sha) in SOURCES.items():
        m, files[k] = inputs(root / k, "all", name)
        if digest(root / k / "all/done.json") != sha:
            raise ValueError("Changed input")
        helpers.update(m["helpers"])
    fit = root / "typed_fit/all/done.json"
    t = read(fit)
    _, x, cfg = backbone(features, data, serial, plain, "train")
    _, q, val = backbone(features, data, serial, plain, "val")
    if (
        digest(fit) != ORIGINAL
        or t["source"] != digest(fit.parent.parent / "protocol.json")
        or protocol(data, plain, cfg) != read(fit.parent.parent / "protocol.json")
        or not cfg["paired"] == val["paired"] == digest(paired / "paired.json")
        or len(x) != 10000
        or len(q) != 500
    ):
        raise ValueError("Model provenance")
    keys, vocab, y, _ = train_rows(data, paired, cfg, 10000)
    if compact([keys, vocab]) != compact([t["keys"], t["vocab"]]):
        raise ValueError("Changed options")
    dec = Search(keys, vocab)
    ports = footprint(dec)
    training = y.numpy()
    banks = {"fine": training, "graph": dec.classes[training]}
    x, q = [v.double().numpy() for v in (x, q)]
    for mat in (x, q):
        norm = np.linalg.norm(mat, axis=1, keepdims=True)
        if not np.all(np.isfinite(norm) & (norm > 0)):
            raise ValueError("Invalid feature")
        mat /= norm
    meta = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "inputs": [PLANS, DIST, SOURCE, ORIGINAL],
        "helpers": {
            **helpers,
            **signature(
                (
                    "audit_option_sources",
                    "audit_option_distance",
                    "draw_port_components",
                    "option_sources",
                    "train_pair_readout",
                    "train_typed_links",
                    "boundary_bundles",
                    "propose_bundle_graphs",
                )
            ),
        },
    }
    out = root / "matched_switches"
    if published:
        before, index = inputs(out, "all", Path(__file__).stem)
        if before != meta:
            raise ValueError("Inconsistent replay")
    for first in [False] if published else [True, False]:
        rows = []
        for i in PILOT if first else range(1, 501):
            pool, d, s = [checked(root / k, files[k], i) for k in SOURCES]
            hashes = [f[f"case_{i:03d}.json"] for f in files.values()]
            if (
                hashes[0] != d["input"][0]
                or hashes[1] != s["input"][0]
                or s["rank"] != i
            ):
                raise ValueError("Unpaired witnesses")
            v = study(dec, ports, banks, x, q[[i - 1, (i - 1 + 250) % 500]], pool, d, s)
            row = {
                "rank": i,
                "input": hashes,
                "novel": s["novel"],
                "unseen": s["unseen"],
                **v,
            }
            row = json.loads(json.dumps(row, allow_nan=False))
            if published and checked(out, index, i) != {
                **row,
                "source": digest(out / "protocol.json"),
            }:
                raise ValueError("Mismatch in evidence")
            rows.append(row)
        tab = {} if first else tables(rows)
        if published:
            for k, v in tab.items():
                if (
                    not render(v)
                    == (Path("reports") / k).read_bytes()
                    == (out / "all" / k).read_bytes()
                ):
                    raise ValueError("Report drift")
            print("Replayed all contexts, contrasts and tables")
            return
        seal(out, meta, rows, first, tab)
        for k in tab:
            print(k, digest(out / "all" / k))
        print(digest(out / ("first" if first else "all") / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("features", "data", "serial", "plain", "root", "paired"):
        p.add_argument(name, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
