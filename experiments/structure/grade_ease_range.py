"""Score isolated ease substitutions and replay the old caps and references."""

import argparse
from pathlib import Path

from cluster_plan_rules import cluster
from predict_stitch_program import digest, read

from experiments.structure import ease_range_draw as pred

prev = pred.prev
grade = prev.grade
draw = prev.draw
STUDY = "ease_range_grade"
CENTERS = "956ba75ac9007617585a491348a4945b07871733136406cfeeb54685e6823968"
COMPARE = (
    ("narrow", "joint"),
    ("narrow", "separate"),
    ("narrow", "original"),
    ("isolated", "joint"),
    ("preserve", "old_ease"),
    ("preserve", "original"),
)


def adapt(base, new):
    """Fill the four intervention slots of S492 without changing its scoring."""
    if not base:
        if base != new:
            raise ValueError("Rejection mismatch")
        return base
    return {
        "original": base["original"],
        **{name: new[k] for name, k in zip(draw.ARMS[1:], pred.ARMS, strict=True)},
    }


def evaluate(i, items, sig, refs, source, texts, pop):
    new, old, parent, centers, h, raw, hist, arch = items
    if not (
        all(r["rank"] == i for r in items)
        and new["input8"] == old["input8"]
        and all(new["input"][k] == sig[k] for k in (draw.STUDY, draw.HEIGHT))
        and centers["input"][grade.STUDY] == sig[grade.STUDY]
        and parent["input"][draw.STUDY] == sig[draw.STUDY]
    ):
        raise ValueError("Wrong proposals")
    control = {
        key: {k: adapt(v, new[key][k]) for k, v in old[key].items()}
        for key in ("plans", "drawings")
    }
    results = grade.evaluate(
        i, [{**old, **control}, h, raw, hist, arch], sig, refs, source, texts, pop
    )
    for src in prev.SOURCES:
        k = "signed" if src in draw.SOURCES else "full_rule"
        x = results[src]
        if x["original"] != parent[src]["original"]:
            raise ValueError("Original changed")
        y = {a: x[b] for a, b in zip(pred.ARMS, draw.ARMS[1:], strict=True)}
        if y["old_ease"][k] != centers[src]["ease"]:
            raise ValueError("Prior intervention changed")
        results[src] = {
            **{a: parent[src][a] for a in ("original", "joint", "separate")},
            **y,
        }
    return results


def tables(rows):
    scores = []
    changes = []
    summary = []
    for group, n in (("all", 500), ("unseen", 111), ("novel", 42)):
        for src in prev.SOURCES:
            sub = [r for r in rows if group == "all" or r[group]]
            if len(sub) != n:
                raise ValueError("Different group")
            s = [r[src] for r in sub]
            plan = src in draw.SOURCES
            m = "signed" if plan else "full_rule"
            totals = {}
            for name in s[0]:
                count = sum(r[name][m] for r in s)
                totals[name] = count
                scores.append(
                    {
                        "group": group,
                        "source": src,
                        "arm": name,
                        "n": n,
                        "full": count,
                        "direction": sum(
                            r[name]["side" if plan else "full_side"] for r in s
                        ),
                        "hits": sum(r[name]["hits" if plan else "three"] for r in s),
                        "exact": sum(r[name]["exact"] for r in s) if plan else "",
                        "ease": "" if plan else sum(r[name]["ease"] for r in s),
                        "gather": "" if plan else sum(r[name]["gather"] for r in s),
                    }
                )
            delta = [[v[a][m] - v[b][m] for a, b in COMPARE] for v in s]
            ci = cluster([r["group"] for r in sub], delta)
            for (a, b), v, t in zip(COMPARE, zip(*delta, strict=True), ci, strict=True):
                changes.append(
                    {
                        "group": group,
                        "source": src,
                        "arm": a,
                        "control": b,
                        "gain": v.count(1),
                        "loss": v.count(-1),
                        **{
                            k: t[k] for k in ("groups", "delta_ppm", "lo_ppm", "hi_ppm")
                        },
                    }
                )
            if group == "all":
                lost = [r for r in s if r["original"][m] and not r["joint"][m]]
                for a in ("isolated", "narrow", "preserve"):
                    kept = sum(r[a][m] for r in lost)
                    new = sum(
                        not r[a][m] and r["joint"][m] and r["original"][m] for r in s
                    )
                    threshold = ci[COMPARE.index(("isolated", "joint"))]["lo_ppm"] > 0
                    summary.append(
                        {
                            "source": src,
                            "arm": a,
                            "lost": len(lost),
                            "recovered": kept,
                            "new_loss": new,
                            "explained": int(
                                src == "both"
                                and a == "isolated"
                                and kept >= 8
                                and threshold
                            ),
                            "project": int(
                                not plan
                                and a == "narrow"
                                and totals[a] - totals["original"] >= 2
                                and totals[a] > max(totals["joint"], totals["separate"])
                            ),
                        }
                    )
    return {
        "ease_range_scores.csv": scores,
        "ease_range_pairs.csv": changes,
        "ease_range_gate.csv": summary,
    }


def run(root, paired, refs, val, adr, receipt, full, published):
    cfg = read(root / pred.STUDY / "protocol.json")
    prior = read(root / grade.STUDY / "protocol.json")
    inputs, source, _, _, texts, pop = grade.load_sources(val, adr, refs)
    if not (
        cfg["code"] == digest(Path(pred.__file__))
        and cfg["spec"] == digest(pred.SPEC)
        and prior["code"] == digest(Path(grade.__file__))
        and prior["inputs"] == inputs
        and prior["refs"] == digest(refs)
        and prior["paired"] == digest(paired / "paired.json")
    ):
        raise ValueError("Source mismatch")
    cohort = grade.ordered.cohort(paired, refs)
    tag = {
        "code": digest(Path(__file__)),
        "spec": cfg["spec"],
        "archives": {
            pred.STUDY: receipt,
            draw.STUDY: prev.PRED,
            grade.STUDY: prev.GRADE,
            prev.STUDY: CENTERS,
            **prior["archives"],
        },
    }
    if full:
        draw.store.old.base.check(root / STUDY, "first")
    draw.store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: evaluate(i, items, sig, cohort, source, texts, pop),
        tables,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs", "val", "adr"):
        cli.add_argument(k, type=Path)
    cli.add_argument("receipt")
    for k in ("full", "published"):
        cli.add_argument("--" + k, action="store_true")
    run(**vars(cli.parse_args()))
