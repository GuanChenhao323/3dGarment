"""Bootstrap paired design differences with whole target contour groups."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiments.structure import audit_novel_counts as old
from experiments.structure import draw_novel_counts as model
from experiments.structure import grade_soft_veto as src

STUDY = "cluster_soft_veto"
SPEC = Path("docs/soft-veto-clusters.md")
ARCHIVES = {
    src.STUDY: "22b5521c688baea7ec0037eb983bd8228bf644e42f5241e5b814887c1ae3445e",
    "cluster_image_closure": "fd431bdf1ae9b46c7f039ecb533b30d77a4fdfc1822fed8af3603c88754cb5fc",
}
CONTROLS = ("keep", "weak", "within")
FIELDS = (
    "signed_verified",
    "signed_joint",
    "verified",
    "joint",
    "complete",
    "t2",
    "t1_fail",
    "nonmodal_hits",
    "f1_ppm",
    "iou_ppm",
)


def effects(z):
    a = z["soft"]
    return [
        (a[k] - z[b][k]) * (-1 if k == "t1_fail" else 1)
        for b in CONTROLS
        for k in FIELDS
    ]


def grouped(labels, values):
    if len(labels) != len(values):
        raise ValueError("Unpaired values")
    groups = defaultdict(list)
    for key, v in zip(labels, values, strict=True):
        groups[json.dumps(key, sort_keys=True)].append(v)
    n = len(groups)
    if n < 2:
        raise ValueError("Too few groups")
    size = np.array([len(g) for g in groups.values()], dtype=np.int64)
    delta = np.asarray([np.sum(g, axis=0) for g in groups.values()], dtype=np.float64)
    if delta.shape != (n, len(FIELDS) * len(CONTROLS)):
        raise ValueError("Different shape")
    scale = np.array(
        [1e6 if k.endswith("_ppm") else 1 for _ in CONTROLS for k in FIELDS]
    )
    delta /= scale
    rng = np.random.default_rng(1212)
    weights = rng.multinomial(n, np.full(n, 1 / n), size=10000)
    boot = (weights @ delta) / (weights @ size)[:, None]
    lo, hi = np.quantile(boot, [0.025, 0.975], axis=0)
    stats = []
    for j, col in enumerate(delta.T):
        f = FIELDS[j % len(FIELDS)]
        k = {"t1_fail": "cut_avoided", "iou_ppm": "iou", "f1_ppm": "f1"}.get(f, f)
        stats.append(
            {
                "vs": CONTROLS[j // len(FIELDS)],
                "metric": k,
                "groups": n,
                "positive": int(sum(col > 0)),
                "negative": int(sum(col < 0)),
                "mean": round(float(col.sum() / len(labels)), 8),
                "lo": round(float(lo[j]), 8),
                "hi": round(float(hi[j]), 8),
            }
        )
    return stats


def tables(rows):
    if [x["rank"] for x in rows] != list(range(1, 501)):
        raise ValueError("Missing images")
    clusters = []
    for k in ("exact", "runs"):
        stats = grouped([r["keys"][k] for r in rows], [r["diff"] for r in rows])
        clusters.extend([{"key": k, **v} for v in stats])
    bounds = []
    for arm in ("soft", "weak", "within"):
        sub = [r["bounds"][arm] for r in rows if r["eligible"]]
        if len(sub) != 301:
            raise ValueError("Eligibility changed")
        low = sum(z["rescued_low"] - z["new_high"] for z in sub)
        high = sum(z["rescued_high"] - z["new_low"] for z in sub)
        bounds.append(
            {"arm": arm, "n": len(rows), "eligible": len(sub), "low": low, "high": high}
        )
    # Descriptive post hoc attribution of new signed verification events.
    events = []
    for k in ("soft", "weak", "within"):
        xs = [r["gains"][k] for r in rows if r["gains"][k] is not None]
        events.append(
            {
                "arm": k,
                "n": len(xs),
                **{
                    f: sum(v[f] for v in xs)
                    for f in (
                        "rule_error",
                        "self_error",
                        "both",
                        "shared_all",
                        "prior_complete",
                        "unseen",
                    )
                },
            }
        )
    return {
        "soft_veto_clusters.csv": clusters,
        "soft_veto_bounds.csv": bounds,
        "soft_veto_gains.csv": events,
    }


def run(root, published):
    old.private(root)
    arc = [(root / k, old.bind(root / k, h)) for k, h in ARCHIVES.items()]
    out = root / STUDY
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": old.digest(SPEC),
        "archives": ARCHIVES,
        "seed": 1212,
        "replicates": 10000,
    }
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", stamp)
    if old.read(out / "protocol.json") != stamp:
        raise ValueError("Stale protocol")
    a, b = [old.read(path / "protocol.json") for path, _ in arc]
    if any(a[k] != b[k] for k in ("paired", "refs")):
        raise ValueError("Different targets")
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            grade, grp = [old.checked(path, f, i) for path, f in arc]
            sig = [f[f"case_{i:03d}.json"] for _, f in arc]
            bound = {
                k: {m: z[m] for m in src.prior.BOUNDS}
                for k, z in grade["scores"].items()
            }
            s = grade["scores"]
            gains = {}
            for k in ("soft", "weak", "within"):
                z = s[k]
                gains[k] = None
                if z["signed_verified"] and not s["keep"]["signed_verified"]:
                    gains[k] = {
                        "rule_error": 1 - z["full_rule"],
                        "self_error": 1 - z["self_pass"],
                        "both": (1 - z["full_rule"]) * (1 - z["self_pass"]),
                        "shared_all": int(
                            all(
                                s[m]["signed_verified"]
                                for m in ("soft", "weak", "within")
                            )
                        ),
                        "prior_complete": s["keep"]["complete"],
                        "unseen": grade["unseen"],
                    }
            rows.append(
                {
                    "rank": i,
                    "input": sig,
                    "gains": gains,
                    "keys": grp["keys"],
                    "diff": effects(grade["scores"]),
                    "eligible": grade["eligible"],
                    "bounds": bound,
                }
            )
        model.save(out, part, rows, published, tables(rows) if n == 500 else None)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
