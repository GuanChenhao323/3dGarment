"""Audit existing training vectors on autonomous plans and disclosed layouts."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest, read

from experiments.structure import grade_reflection_information as recent
from experiments.structure import transition_amounts as measure

STUDY = "reflection_support"
SPEC = Path("docs/reflection-support.md")
ARMS = ("height", "joint", "coupled")
ARCHIVES = {
    "height_draw": recent.draw.prev.parent.CONTROL,
    "reflection_decoder": "1fa5e31d999555bbd58f0b0bb71005bef5abe34ae4eeca8cd28dc22fceca288b",
    "reflection_decoder_grade": "ddcc65a18d77ff9518f5dcb3b48fd92193b6db7878585efb4af15e94ee231d0e",
    "reflection_information": "dbd0e3de16bfd19c6283cbff60b54c9e735370cc79f4af548978b9e1b6d5339d",
    "reflection_information_grade": "6050d6b4956c162e64f26e037dc3f1e8af523fa952805807c596d33948210a6d",
    "transition_amounts": "6390c3abd2013f9e6fefd6e7594207a220ceea07fbea562173a4abbd421a830d",
}
ordered = measure.ordered
store = recent.draw.store


def evaluate(items, sig, ref, lookup):
    h, old, g, d, grade, history = items
    if (
        any(r["rank"] != h["rank"] for r in items)
        or any(r["input"]["height_draw"] != sig["height_draw"] for r in items[1:])
        or g["input"]["reflection_decoder"] != sig["reflection_decoder"]
        or grade["input"]["reflection_information"] != sig["reflection_information"]
    ):
        raise ValueError("Crossed plans")
    target = ordered.annotated(
        ordered.structure(json.loads(ref["geometry_text"])),
        truth=ordered.expected(*ordered.reference(ref)),
    )
    targets = {m: ordered.rings(target, m == "sewn") for m in measure.base.MODES}
    z = {}
    cache = {}
    for arm, src, report in zip(ARMS, (h, old, d), (g, g, grade), strict=True):
        v = src["plans"][arm]
        r = report["scores"][arm]
        token = json.dumps([v.get(k) for k in ("picks", "operations", "mode")])
        if token not in cache:
            result = measure.measure(
                v, {"oriented": r["order"], "exact": r["exact"]}, targets, lookup
            )
            cache[token] = {m: t.tolist() for m, t in result.items()}
        out = cache[token]
        if arm == "height" and out != history["height"]:
            raise ValueError("Different Height decision")
        for m, a in out.items():
            y = np.asarray(a)
            if (
                int(y[1, 0] >= 1) != r["order" if m == "sewn" else "exact"]
                or int(y[1, 0] >= 4) != r["full" if m == "sewn" else "exact_full"]
                or np.any(y[1] > y[2])
                or np.any(y.clip(max=3) != y[:, :1].clip(max=3))
            ):
                raise ValueError("Ordered evaluation drift")
            if m == "sewn" and any(
                int(y[1, 0] >= j) != r[k] for j, k in [(2, "kind"), (3, "side")]
            ):
                raise ValueError("Different directed result")
        z[arm] = out
    return {**{k: grade[k] for k in ("novel", "unseen")}, "scores": z}


def counts(values):
    z = np.asarray(values, dtype=int).reshape((-1, len(measure.ARMS)))
    return {
        "order": int((z[:, 0] >= 1).sum()),
        "kind": int((z[:, 0] >= 2).sum()),
        "side": int((z[:, 0] >= 3).sum()),
        **{k: int((z[:, j] == 4).sum()) for j, k in enumerate(measure.ARMS)},
    }


def tables(rows):
    results = []
    decisions = []
    for group, n in recent.base.base.base.SUPPORT.items():
        pop = [r["scores"] for r in rows if group == "all" or r[group]]
        if len(pop) != n:
            raise ValueError("Population changed")
        for arm in ARMS:
            new = []
            retained = []
            for r in pop:
                if r[arm]["sewn"][1][0] > 0:
                    (retained if r["height"]["sewn"][1][0] > 0 else new).append(r)
            for name, seq in (("all", pop), ("new", new), ("retained", retained)):
                for m in measure.base.MODES:
                    for j in (1, 2):
                        z = counts([r[arm][m][j] for r in seq])
                        results.append(
                            {
                                "group": group,
                                "arm": arm,
                                "subset": name,
                                "resolution": m,
                                "reader": measure.base.READERS[j],
                                "n": len(seq),
                                **z,
                            }
                        )
                        if (
                            group == "novel"
                            and name == "all"
                            and m == "sewn"
                            and j == 2
                        ):
                            decisions.append(
                                {
                                    "arm": arm,
                                    "orders": z["order"],
                                    "no_label": z["order"] - z["side"],
                                    "no_amount": z["side"] - z["shared"],
                                    "feasible": z["shared"],
                                    "reader": int(0 < z["order"] <= 2 * z["shared"]),
                                    "vocabulary": int(z["order"] > 2 * z["side"]),
                                    "amount": int(
                                        2 * z["shared"] < z["order"] <= 2 * z["side"]
                                    ),
                                }
                            )
    return {
        "reflection_support_scores.csv": results,
        "reflection_support_gate.csv": decisions,
    }


def run(root, paired, refs, data, full, published):
    torch.set_num_threads(1)
    cfg = read(root / measure.base.STUDY / "protocol.json")
    path = root / "regional_fit/all/done.json"
    prior = read(root / measure.STUDY / "protocol.json")
    if not (
        cfg["paired"] == digest(paired / "paired.json")
        and cfg["refs"] == digest(refs)
        and cfg["code"] == digest(Path(measure.base.__file__))
        and digest(path) == measure.base.pred.pred.base.fit.FIT
        and prior["training"] == digest(data / "protocol.json")
        and prior["code"] == digest(Path(measure.__file__))
    ):
        raise ValueError("S460 inputs changed")
    lookup = measure.dictionary(read(path), data, paired, cfg)
    cohort = ordered.cohort(paired, refs)
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "paired": cfg["paired"],
        "refs": cfg["refs"],
        "previous": digest(root / measure.STUDY / "protocol.json"),
        "archives": ARCHIVES,
    }
    if full:
        store.old.base.check(root / STUDY, "first")
    store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: evaluate(items, sig, cohort[i - 1], lookup),
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs", "data"):
        p.add_argument(k, type=Path)
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
