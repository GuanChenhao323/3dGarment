"""Learn contact classes where both operands exist, using only paired training layouts."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import scipy
from direct_gather_mode import finish
from mate_image_features import parts, validate
from paired_endpoint import locked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from scipy.linalg import cho_factor, cho_solve
from seam_fragments import signature
from visual_gather_votes import FEATURES, PAIRING

from experiments.structure import draw_positions as draw
from experiments.structure import evaluate_walk as base
from sewable.gen.stitch_program import compact

STUDY = "conditional_contacts"
SPEC = Path("docs/conditional-contact-images.md")
METHODS = (
    "coupled",
    "count",
    "fixed",
    "roster",
    "local",
    "unconditional",
    "global",
    "cross",
    "shift",
)


def images(path, n, q):
    meta = locked(path / "done.json", FEATURES)
    proto = locked(path / "protocol.json", meta["source"])
    if proto["paired"] != PAIRING or proto["pilot"] or proto["block"] != 128:
        raise ValueError("Feature drift")

    def load(split, total, take):
        arrays = []
        for i, p in parts(path, split, total):
            if i >= take:
                break
            info = locked(p.with_suffix(".json"), meta["files"][p.name])
            if info["stamp"] != meta["source"] or info["features"] != digest(p):
                raise ValueError("Unpaired features")
            arrays.append(validate(p, min(128, total - i)))
        return np.concatenate(arrays)[:take].astype(float)

    x = load("train", 10000, n)
    test = load("val", 500, q)
    return ((np.vstack([x, test]) - x.mean(0)) / x.std(0).clip(0.01)).clip(-5, 5)


def kernel(x, bands):
    if x.shape[1] % bands:
        raise ValueError("Ragged grid")
    result = np.zeros((len(x), len(x)))
    for part in np.split(x, bands, axis=1):
        gram = part @ part.T
        norms = gram.diagonal().copy()
        gram *= 2
        gram -= norms[:, None]
        gram -= norms
        gram /= 2 * part.shape[1]
        np.exp(gram, out=gram)
        result += gram / bands
    return result


def ridge(k, n, ids, y):
    """Profile the intercept before estimating the dual coefficients."""
    train = k[np.ix_(ids, ids)]
    train.flat[:: len(ids) + 1] += 0.05
    system = cho_factor(train, overwrite_a=True, check_finite=False)
    z = cho_solve(system, np.column_stack((np.ones(len(y)), y)), check_finite=False)
    bias = z[:, 1:].sum(0) / z[:, 0].sum()
    alpha = z[:, 1:] - z[:, :1] * bias
    if not np.allclose(alpha.sum(0), 0, atol=1e-7):
        raise ValueError("Biased fit")
    return bias + k[n:, ids] @ alpha


def sizes(graph):
    return set(graph[0]), Counter(
        tuple(sorted((p, q))) for (p, _), (q, _), _ in graph[1]
    )


def training(paired, n):
    rows = []
    for _, _, g in base.rows(paired, "geometry", 0, n):
        rows.append(sizes(([p["name"] for p in g["panels"]], g["stitches"])))
    names = sorted(set().union(*(s for s, _ in rows)))
    links = sorted(set().union(*(c.keys() for _, c in rows)))
    presence = np.array([[p in s for p in names] for s, c in rows])
    counts = np.array([[c[k] for k in links] for _, c in rows])
    if n == 10000 and (len(names), len(links), presence.sum(), counts.sum()) != (
        75,
        202,
        109440,
        301662,
    ):
        raise ValueError("Wrong training input")
    return names, links, presence, counts


def learn(k, names, links, presence, counts, control):
    n = len(counts)
    groups = defaultdict(list)
    all_ids = tuple(range(n))
    for j, (p, q) in enumerate(links):
        both = presence[:, names.index(p)] & presence[:, names.index(q)]
        if counts[~both, j].any():
            raise ValueError("Absent operand")
        groups[tuple(np.flatnonzero(both))].append(("contact", j))
        if control:
            groups[all_ids].append(("unconditional", j))
    result = {}
    groups[all_ids].extend(("panel", j) for j in range(len(names)))
    for active, entries in groups.items():
        idx = np.asarray(active)
        outputs = []
        offset = 0
        desc = []
        for task, j in entries:
            a = (presence if task == "panel" else counts)[idx, j].astype(int)
            classes = np.unique(a)
            if len(classes) == 1:
                result[task, j] = (classes, np.ones((len(k) - n, 1)))
                continue
            outputs.append(a[:, None] == classes)
            desc.append((task, j, offset, classes))
            offset += len(classes)
        if not outputs:
            continue
        fit = ridge(k, n, idx, np.hstack(outputs))
        for task, j, start, classes in desc:
            v = fit[:, start : start + len(classes)]
            if not np.isfinite(v).all() or not np.allclose(v.sum(1), 1):
                raise ValueError("Bad scores")
            result[task, j] = classes, v
    return result


def top(scores, i, positive=False):
    classes, v = scores
    start = int(positive and classes[0] == 0)
    return int(classes[start + np.argmax(v[i, start:])])


def pack(s, c):
    if any(p not in s or q not in s or v < 1 or p > q for (p, q), v in c.items()):
        raise ValueError("Illegal join")
    return {
        "panels": sorted(s),
        "links": [[p, q, v] for (p, q), v in sorted(c.items())],
    }


def unpack(obj):
    s = set(obj["panels"])
    c = Counter({(p, q): v for p, q, v in obj["links"]})
    if pack(s, c) != obj:
        raise ValueError("Noncanonical graph")
    return s, c


def decode(i, names, links, local, whole, original, nq):
    old, joins = original
    if not old.issubset(names) or not joins.keys() <= set(links):
        raise ValueError("Different support")
    result = {"coupled": pack(old, joins)}
    for m in METHODS[1:]:
        roster = whole if m == "global" else local
        s = (
            old
            if m in ("count", "fixed")
            else {p for j, p in enumerate(names) if top(roster["panel", j], i)}
        )
        net = whole if m in ("global", "cross") else local
        j = (i + 1) % nq if m == "shift" else i
        c = Counter()
        for t, pair in enumerate(links):
            if not set(pair) <= s or (m == "count" and pair not in joins):
                continue
            if m == "roster" and set(pair) <= old:
                v = joins[pair]
            else:
                k = "unconditional" if m == "unconditional" else "contact"
                v = top(net[k, t], j, m == "count")
            if v:
                c[pair] = v
        result[m] = pack(s, c)
    return result


def protocol(paired, features):
    src = paired / "geometry.train.jsonl"
    if (
        digest(paired / "paired.json") != PAIRING
        or digest(features / "done.json") != FEATURES
        or digest(src) != read(paired / "paired.json")["train"]["geometry"]["sha256"]
    ):
        raise ValueError("Changed cohort")
    return {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "features": FEATURES,
        "paired": PAIRING,
        "training": digest(src),
        "source": draw.protocol(paired),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "helpers": signature(
            ("mate_image_features", "audit_realized_graphs", "paired_endpoint")
        ),
    }


def fit(x, train):
    scores = []
    for bands in (6, 1):
        print("fitting", len(x), bands, flush=True)
        scores.append(learn(kernel(x, bands), *train, bands == 6))
    return scores


def run(features, root, paired):
    private(root)
    path = root / STUDY / "execute"
    path.mkdir(parents=True, exist_ok=True)
    stamp = protocol(paired, features)
    files = draw.archives(root, paired)
    train = training(paired, 128)
    pilot = fit(images(features, 128, 16), train)
    for j in range(16):
        g = decode(j, *train[:2], *pilot, (set(), Counter()), 16)
        for obj in g.values():
            unpack(obj)
    train = training(paired, 10000)
    scores = fit(images(features, 10000, 500), train)
    record_json(path / "protocol.json", stamp)
    for part, ids in (("first", PILOT), ("all", range(1, 501))):
        saved = {}
        if part == "all":
            base.check(path, "first")
        for i in ids:
            p = draw.plans(files, i)["source"]
            graph = sizes(draw.study.named(p))
            proposals = decode(i - 1, *train[:2], *scores, graph, 500)
            f = path / f"case_{i:03d}.json"
            row = json.loads(
                compact(
                    {
                        "rank": i,
                        "graphs": proposals,
                        "input": files[1][1][f.name],
                        "source": digest(path / "protocol.json"),
                    }
                )
            )
            if part == "all" and i in PILOT:
                if read(f) != row:
                    raise ValueError("Pilot drift")
            else:
                record_json(f, row)
            saved[f.name] = digest(f)
        finish(path, part, saved)
        print(part, digest(path / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "root", "paired"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
