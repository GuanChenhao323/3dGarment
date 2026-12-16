"""Check if rule gains concentrate on repeated targets or changing assignment."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, record_json
from score_coupled_images import cohort
from seam_fragments import signature
from stitch_topology import contour_key, structure
from trace_plan_rules import PAIRS, owners

ARCHIVES = {
    "draw": "draw_conditional_links",
    "controls": "verify_conditional_links",
    "garments": "verify_conditional_links",
    "intent_rules": "trace_plan_rules",
}
FIELDS = ("t2", "strict", "verified", "joint", "exact_joint")
LABELS = ("same", "different", "only_first", "only_second", "neither")


def category(first, second, ma, mb):
    if first and second:
        return "same" if ma == mb else "different"
    return "only_first" if first else "only_second" if second else "neither"


def mapping(t):
    if not t:
        return []
    return [v.get("gt") for v in t["correspondence"]]


def describe(data, signatures, ref):
    a = data["intent_rules"]
    if any(v != signatures.get(k) for k, v in a["input"].items() if k in ARCHIVES):
        raise ValueError("Different assignment inputs")
    topology = structure(json.loads(ref["geometry_text"]))
    record = {
        "target": {
            name: hashlib.sha256(
                repr(contour_key(*topology, flag)).encode()
            ).hexdigest()
            for name, flag in (("exact", False), ("runs", True))
        }
    }
    for first, second in PAIRS["rules"]:
        u, v = [data["controls"]["scores"][k] for k in (first, second)]
        for k, ev in ((first, u), (second, v)):
            z = a["results"][k]
            if ev["verified"] != z["verified"] or ev["complete"] != z["complete"]:
                raise ValueError("Different scores")
            record[k] = {f: z[f] if f in z else ev[f] for f in FIELDS}
        ma, mb = [mapping(owners(data, "rules", k)[1]) for k in (first, second)]
        record[first + "_condition"] = category(u["complete"], v["complete"], ma, mb)
    return record


def cluster(labels, delta):
    groups = defaultdict(list)
    for tag, row in zip(labels, delta, strict=True):
        groups[json.dumps(tag)].append(row)
    sizes = np.array([len(v) for v in groups.values()])
    net = np.array([np.sum(v, axis=0) for v in groups.values()])
    n = len(net)
    if n == 1:
        raise ValueError("One group")
    rng = np.random.default_rng(1212)
    w = rng.multinomial(n, np.full(n, 1 / n), size=10000)
    values = (w @ net) / (w @ sizes)[:, None]
    lower, upper = np.quantile(values, [0.025, 0.975], axis=0)
    return [
        {
            "groups": n,
            "largest": int(sizes.max()),
            "positive": int(sum(x > 0)),
            "negative": int(sum(x < 0)),
            "max_gain": int(x.max()),
            "min_gain": int(x.min()),
            "leave_min": int(x.sum() - x.max()),
            "leave_max": int(x.sum() - x.min()),
            "equal_ppm": round(1e6 * np.mean(x / sizes)),
            "delta_ppm": round(1e6 * x.sum() / sum(sizes)),
            "lo_ppm": round(1e6 * lo),
            "hi_ppm": round(1e6 * hi),
        }
        for x, lo, hi in zip(net.T, lower, upper, strict=True)
    ]


def tables(rows, first):
    counts = []
    robust = []
    for a, b in PAIRS["rules"]:
        mask = np.array([row[a + "_condition"] for row in rows])
        delta = np.array([[row[a][k] - row[b][k] for k in FIELDS] for row in rows])
        for category_name in LABELS:
            idx = mask == category_name
            for k, x in zip(FIELDS, delta[idx].T, strict=True):
                counts.append(
                    {
                        "support": "all",
                        "method": a,
                        "control": b,
                        "metric": k,
                        "split": category_name,
                        "n": int(sum(idx)),
                        "first": sum(
                            r[a][k]
                            for r in rows
                            if r[a + "_condition"] == category_name
                        ),
                        "second": sum(
                            r[b][k]
                            for r in rows
                            if r[a + "_condition"] == category_name
                        ),
                        "higher": int(sum(x > 0)),
                        "lower": int(sum(x < 0)),
                    }
                )
        if not first:
            for key in ("exact", "runs"):
                labels = [row["target"][key] for row in rows]
                for k, cell in zip(FIELDS, cluster(labels, delta), strict=True):
                    robust.append(
                        dict(
                            support="all",
                            method=a,
                            control=b,
                            metric=k,
                            split=key,
                            n=len(rows),
                            **cell,
                        )
                    )
    t = {"strata.csv": counts}
    if robust:
        t["clusters.csv"] = robust
    return t


def run(paired, refs, root, first):
    private(root)
    meta = {}
    files = {}
    for k, script in ARCHIVES.items():
        meta[k], files[k] = inputs(root / k, "all", script)
    info = meta["intent_rules"]
    if (
        info["mode"] != "rules"
        or info["paired"] != digest(paired / "paired.json")
        or info["refs"] != digest(refs)
    ):
        raise ValueError("Different rule archive")
    out = root / "plan_clusters"
    out.mkdir(exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **info["helpers"],
                **signature(("stitch_topology", "trace_plan_rules")),
            },
            "archives": {k: digest(root / k / "all/done.json") for k in ARCHIVES},
            "refs": info["refs"],
            "paired": info["paired"],
        },
    )
    h = digest(out / "protocol.json")
    old = None if first else inputs(out, "first", "cluster_plan_rules")[1]
    truth = cohort(paired, refs)
    saved = {}
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        data = {k: checked(root / k, ff, i) for k, ff in files.items()}
        sig = {k: ff[name] for k, ff in files.items()}
        fields = describe(data, sig, truth[i - 1])
        row = json.loads(
            json.dumps(dict(rank=i, source=h, input=sig, **fields), allow_nan=False)
        )
        if old and i in PILOT and checked(out, old, i) != row:
            raise ValueError("Pilot changed")
        record_json(out / name, row)
        saved[name] = digest(out / name)
        rows.append(row)
    finish(out, "first" if first else "all", saved, tables(rows, first))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
