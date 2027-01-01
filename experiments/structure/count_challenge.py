"""Optimally realize every locally preferred count and split its image score."""

import argparse
import warnings
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest, read
from scipy.optimize import Bounds, LinearConstraint, milp
from seam_fragments import signature

from experiments.structure import repeated_presence as pred

SPEC = Path("docs/count-challenge.md")
STUDY = "count_challenge"
ARMS = ("focal", "net", "agree", "shift")
store = pred.store
dec = pred.dec
TOL = 1e-8


def ablate(root, features, tower, cells, m, original):
    fit = pred.base.fit
    path = root / fit.STUDY / "all"
    record = read(path / "done.json")
    state = {
        k: np.load(root / "regional_fit/all" / (k + ".npy"), allow_pickle=False)
        for k in ("mean", "std")
    }
    x, _ = fit.reg.visual(features, tower, cells, "val", 500, state)
    torch.manual_seed(dec.SEED)
    net = dec.restore(
        fit.network(m["width"], record["bands"], "height"), path, "height"
    )
    if not np.array_equal(pred.base.logits(net, x, False).numpy(), original):
        raise ValueError("Wrong checkpoint")
    blank = torch.zeros_like(x)

    def evaluate(a, b):
        z = torch.cat(
            [net.net(u, v) for u, v in zip(a.split(112), b.split(112), strict=True)]
        )
        return dec.pool(z, torch.tensor(m["parent"]), len(m["bank"])).numpy()

    return evaluate(x, blank), evaluate(blank, x)


def pool(s, z):
    cnt = np.full(s.codes.max() + 1, -np.inf)
    np.logaddexp.at(cnt, s.codes, z)
    return cnt[s.codes]


def proposals(s, z, old, active):
    masses = pool(s, z)
    probs = np.exp(masses - np.logaddexp.reduceat(z, s.offsets[:-1])[s.groups])
    for j, k in enumerate(s.keys):
        if len(k) != 2 or not set(k) <= active:
            continue
        a, b = s.offsets[j : j + 2]
        if not np.isfinite(probs[a:b]).all():
            raise ValueError("Nonfinite probabilities")
        options = s.classes[a:b][probs[a:b] > probs[old[j]] + 1e-10]
        for c in np.unique(options):
            yield j, int(c)


def force(s, cost, active, j, count):
    keep = np.zeros(len(s.ind), dtype=bool)
    for i, k in enumerate(s.keys):
        a, b = s.offsets[i : i + 2]
        if not set(k) <= active:
            keep[a] = True
        elif len(k) == 1:
            keep[a + 1 : b] = True
        elif i == j:
            keep[a:b] = s.classes[a:b] == count
        else:
            keep[a:b] = True
    idx = np.flatnonzero(keep)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="Unrecognized options detected.*threads.*"
        )
        r = milp(
            cost[idx],
            integrality=1,
            bounds=Bounds(0, 1),
            constraints=LinearConstraint(s.A[:, idx], s.lo, s.hi),
            options={"threads": 1, "node_limit": 2000, "mip_rel_gap": 0.0},
        )
    if r.status in (1, 2):
        return None, "limit" if r.status == 1 else "infeasible"
    if not r.success:
        raise ValueError("Solver failure")
    ids = idx[np.rint(r.x).astype(bool)]
    if (
        not np.array_equal(s.groups[ids], np.arange(len(s.keys)))
        or s.classes[ids[j]] != count
        or abs(cost[ids].sum() - r.fun) > 1e-5
    ):
        raise ValueError("Changed count or cost")
    return ids, ""


def split(s, z, masses, old, ids, j):
    delta = z[ids] - z[old]
    gain = {k: float((v[ids] - v[old])[~s.panels].sum()) for k, v in masses.items()}
    f = float(delta.sum())
    m = float(delta[s.panels].sum())
    g = gain["net"]
    focal = float(masses["net"][ids[j]] - masses["net"][old[j]])
    own = float(delta[j]) - focal
    rest = float(delta[~s.panels].sum() - g - own)
    if focal <= 0 or f > 1e-5 or abs(f - m - g - own - rest) > 1e-7:
        raise ValueError("Invalid decomposition")
    return {
        **gain,
        "focal": focal,
        "other": g - focal,
        "mask": m,
        "own": own,
        "rest": rest,
        "fine": f,
        "n_counts": int((s.classes[ids] != s.classes[old]).sum()),
        "n_masks": int(((ids != old) & s.panels).sum()),
    }


def choose(rows):
    if any(r["failure"] == "limit" for r in rows):
        return dict.fromkeys(ARMS, -2)
    out = {}
    for k in ARMS:
        candidates = []
        for i, r in enumerate(rows):
            if r["failure"]:
                continue
            d = r["values"]
            if k != "focal" and d["net"] <= TOL:
                continue
            if k in ("agree", "shift") and (
                d["net"] <= d["local"] + TOL
                or d["shift" if k == "shift" else "net"] <= d["global"] + TOL
            ):
                continue
            candidates.append((d["focal" if k == "focal" else "net"], d["fine"], -i))
        out[k] = -max(candidates)[-1] if candidates else -1
    return out


def generate(s, bank, v, raw, z, other):
    dec.check(s, bank, v, raw, z)
    active = set(v["slots"])
    old = s.offsets[:-1] + np.array(v["picks"])
    cost, broad = s.costs(z)
    masses = {k: pool(s, x) for k, x in {"net": z, **other}.items()}
    rows = []
    for j, count in proposals(s, z, old, active):
        ids, failure = force(s, cost, active, j, count)
        row = {"slot": j, "count": count, "failure": failure}
        if not failure:
            a = s.unpack(ids, cost, broad)
            a["regret"] = a.pop("fine")
            a["mismatch"] = 0
            p = dec.attach(s, a, bank, raw)
            dec.check(s, bank, p, raw, z)
            if v["slots"] != p["slots"]:
                raise ValueError("Roster changed")
            row.update(plan=p, values=split(s, z, masses, old, ids, j))
        rows.append(row)
    return {"rows": rows, "selected": choose(rows)}


@torch.no_grad()
def run(features, data, serial, plain, paired, root, tower, cells, full, published):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    store.old.private(root)
    cfg = read(root / pred.STUDY / "protocol.json")
    m, scores, h = pred.base.load_bank(
        root, features, data, serial, plain, tower, cells, pred.FIT
    )
    if not (
        h == cfg["paired"] == digest(paired / "paired.json")
        and cfg["code"] == digest(Path(pred.__file__))
    ):
        raise ValueError("Changed inputs")
    keys = list(map(tuple, m["keys"]))
    vocab = [
        [tuple(map(tuple, v)) if len(k) == 2 else tuple(v) for v in s]
        for k, s in zip(keys, m["vocab"], strict=True)
    ]
    search = pred.dec.Search(keys, vocab)
    raw, z = scores["height"]
    z = z.astype(float)
    overall, local = ablate(root, features, tower, cells, m, raw)
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "paired": h,
        "archives": {pred.base.STUDY: pred.CONTROL},
        "fit": pred.FIT,
        "modules": [
            digest(Path(v.__file__))
            for v in (pred, store, dec, pred.base, pred.base.fit)
        ],
        "helpers": signature(
            (
                "propose_bundle_graphs",
                "decode_boundary_bundles",
                "boundary_bundles",
                "anonymous_pattern",
                "plan_typed_links",
                "train_regional_programs",
            )
        ),
    }

    def process(i, items, sig):
        j = i - 1
        other = {
            "global": overall[j].astype(float),
            "local": local[j].astype(float),
            "shift": scores["shift"][1][j].astype(float),
        }
        return generate(
            search, m["bank"], items[0]["plans"]["height"], raw[j], z[j], other
        )

    store.stage(root, STUDY, tag, full, published, process)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in pred.base.fit.ARGS:
        cli.add_argument(k, type=Path)
    for k in ("full", "published"):
        cli.add_argument("--" + k, action="store_true")
    run(**vars(cli.parse_args()))
