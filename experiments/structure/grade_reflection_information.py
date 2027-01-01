"""Distinguish reference panel inventory from additional effects of shared decisions."""

import argparse
from itertools import pairwise
from pathlib import Path

from predict_stitch_program import digest, read

from experiments.structure import grade_reflection_decoder as base
from experiments.structure import reflection_information as draw

STUDY = "reflection_information_grade"
ARMS = ("height", *draw.ARMS)
COMPARE = list(pairwise(ARMS)) + [("height", a) for a in ARMS[2:]]
METRICS = (
    "graph",
    "order",
    "exact",
    "kind",
    "side",
    "full",
    "exact_full",
    "roster",
    "correct",
)
aux = (
    "failed",
    "change",
    "missing",
    "extras",
    "given_both",
    "given_size",
    "all_sizes",
    "loss_order",
    "loss_exact",
    "loss_roster",
)


def evaluate(items, sig, ref, rules):
    *src, history = items
    row = base.evaluate(src, sig, ref, rules)
    d, h = src[:2]
    if (
        history["rank"] != d["rank"]
        or history["scores"]["height"] != row["scores"]["height"]
        or d["given"] != [list(t) for t in draw.disclose(ref, rules)]
    ):
        raise ValueError("Parent or disclosure changed")
    lost = int(
        row["novel"]
        and row["scores"]["height"]["order"]
        and not history["scores"]["size"]["order"]
    )
    for m, v in {"height": h["plans"]["height"], **d["plans"]}.items():
        sizes, _ = base.unpack(v)
        z = row["scores"][m]
        names = sum(a in sizes and b in sizes for a, b, _ in d["given"])
        counts = sum(sizes.get(a) == n == sizes.get(b) for a, b, n in d["given"])
        if not z["failed"] and (
            (m != "height" and names != len(d["given"]))
            or (m in ("count", "coupled") and counts != len(d["given"]))
        ):
            raise ValueError("Not realized")
        z.update(
            given_both=names,
            given_size=counts,
            all_sizes=int(bool(d["given"]) and counts == len(d["given"])),
            loss_order=lost * z["order"],
            loss_exact=lost * z["exact"],
            loss_roster=lost * z["roster"],
        )
        row["scores"][m] = {k: z[k] for k in (*METRICS, *aux)}
    return {
        **row,
        "lost": lost,
        "given": len(d["given"]),
        "declared": src[-1]["laws"]["source"]["links"],
    }


def tables(rows):
    overall = {}
    pairs = []
    for group, n in base.base.base.SUPPORT.items():
        pop = [r for r in rows if group == "all" or r[group]]
        if len(pop) != n:
            raise ValueError("Cohort changed")
        for m in ARMS:
            overall[group, m] = {
                "group": group,
                "arm": m,
                "n": n,
                "declared": sum(r["declared"] for r in pop),
                "given": sum(r["given"] for r in pop),
                "covered": sum(r["given"] > 0 for r in pop),
                "loss_cases": sum(r["lost"] for r in pop),
                **{k: sum(r["scores"][m][k] for r in pop) for k in (*METRICS, *aux)},
            }
        keys = [(a, b, k) for b, a in COMPARE for k in METRICS]
        delta = [
            [r["scores"][a][k] - r["scores"][b][k] for a, b, k in keys] for r in pop
        ]
        ci = base.cluster([r["group"] for r in pop], delta)
        for (a, b, k), v, c in zip(keys, zip(*delta, strict=True), ci, strict=True):
            pairs.append(
                {
                    "group": group,
                    "arm": a,
                    "control": b,
                    "metric": k,
                    "up": sum(x > 0 for x in v),
                    "down": sum(x < 0 for x in v),
                    **{t: c[t] for t in ("groups", "delta_ppm", "lo_ppm", "hi_ppm")},
                }
            )
    gate = []
    for b, a in pairwise(ARMS):

        def delta_(g, k, x=a, y=b):
            return overall[g, x][k] - overall[g, y][k]

        full, novel, order = (
            delta_("all", "full"),
            delta_("novel", "full"),
            delta_("all", "order"),
        )
        gate.append(
            {
                "arm": a,
                "control": b,
                "full": full,
                "novel": novel,
                "order": order,
                "advance": int((full >= 5 or novel >= 2) and order >= 0),
            }
        )
    return {
        "reflection_information_scores.csv": list(overall.values()),
        "reflection_information_pairs.csv": pairs,
        "reflection_information_gate.csv": gate,
    }


def run(root, paired, refs, receipt, full, published):
    cfg = read(root / draw.STUDY / "protocol.json")
    grade = read(root / base.STUDY / "protocol.json")
    prev = root / draw.prev.STUDY / "protocol.json"
    if not (
        cfg["code"] == digest(Path(draw.__file__))
        and cfg["spec"] == digest(draw.SPEC)
        and cfg["paired"] == digest(paired / "paired.json") == grade["paired"]
        and cfg["refs"] == digest(refs) == grade["refs"]
        and cfg["previous"] == digest(prev)
        and grade["code"] == digest(Path(base.__file__))
        and cfg["assisted"]
    ):
        raise ValueError("Source drift")
    rules = tuple(map(tuple, read(prev)["rules"]))
    hist = {k: v for k, v in grade["archives"].items() if k != draw.prev.STUDY}
    if tuple(hist) != (draw.src.HEIGHT, draw.src.STUDY, base.base.STUDY):
        raise ValueError("Archive order changed")
    tag = {
        "code": digest(Path(__file__)),
        "spec": cfg["spec"],
        "paired": cfg["paired"],
        "refs": cfg["refs"],
        "archives": {
            draw.STUDY: receipt,
            **hist,
            base.STUDY: "ddcc65a18d77ff9518f5dcb3b48fd92193b6db7878585efb4af15e94ee231d0e",
        },
    }
    if full:
        draw.store.old.base.check(root / STUDY, "first")
    pop = draw.store.old.cohort(paired, refs)
    draw.store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: evaluate(items, sig, pop[i - 1], rules),
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("receipt")
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
