"""Separate loss of panel identities from loss of anonymous degree profiles."""

import argparse
import json
from collections import Counter
from pathlib import Path

from audit_realized_graphs import named
from audit_sewn_order import levels
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature

from experiments.structure import grade_rank_transfer as prev
from experiments.structure import panel_profiles as core

SPEC = Path("docs/profile-permutation.md")
STUDY = "profile_permutation"
RANK = "c7edaca6d0a413e1bf9bc1231f41be21536a99c1cddb3d2f296a859085e87168"
store = prev.blind.store
ARMS = prev.rt.ARMS
STAGES = ("panels", "stitches", "profile", "incidence", "oriented", "exact")
ACTIVE = (
    "active",
    "stitches",
    "positive",
    "isolated",
    "incidence",
    "oriented",
    "exact",
)


def stage(record, order=STAGES):
    return next((k for k in order if not record[k]), "pass")


def frequencies(cand, target, bank):
    x, y = core.profile(cand), core.profile(target)
    a, b = bank[x], bank[y]
    contrast = core.stratum(x) == core.stratum(y) and x != y
    return {
        "target_seen": int(b > 0),
        "output_seen": int(a > 0),
        "seen_error": int(x != y and a > 0 and not b),
        "higher": int(contrast and a > b),
        "lower": int(contrast and a < b),
        "tie": int(contrast and a == b),
        "both_seen": int(contrast and a > 0 and b > 0),
    }


def evaluate(items, sig, ref, bank):
    archived, new, base, old = items
    if any(
        archived["input"][k] != sig[k] or old["input"][k] != sig[k]
        for k in prev.blind.ARCHIVES
    ):
        raise ValueError("Sealed plans misaligned")
    target = prev.prev.old.old.structure(json.loads(ref["geometry_text"]))
    wanted = core.degrees(target)
    result = {}
    for k, plan in prev.blind.inputs([new, base]).items():
        layout = named(plan)
        cand = core.degrees(layout)
        check = levels(layout, target)
        v = core.compare(cand, wanted)
        v.update({m: check[m] for m in STAGES[3:]})
        limits = archived["results"][k]["limits"]
        if (
            any(v[m] != limits[m] for m in ("slots", "degree"))
            or any(
                v[m] != old["scores"][k][m]
                for m in (
                    "panels",
                    "stitches",
                    "both",
                    "incidence",
                    "oriented",
                    "exact",
                )
            )
            or not v["degree"] <= v["positive"]
            or not v["incidence"] <= v["profile"] <= v["both"]
            or v["profile"] != v["positive"] * v["isolated"]
        ):
            raise ValueError("Profile nesting or replay failure")
        result[k] = {**v, **frequencies(cand, wanted, bank)}
    return {**{k: old[k] for k in ("group", "unseen", "novel")}, "scores": result}


def tables(rows):
    totals = []
    failures = []
    for g, n in prev.prev.old.SUPPORT.items():
        sub = [r for r in rows if g == "all" or r[g]]
        if len(sub) != n:
            raise ValueError("Population")
        for k in ARMS:
            tab = [r["scores"][k] for r in sub]
            keys = {"group": g, "arm": k}
            totals.append(
                {**keys, "n": n, **{m: sum(r[m] for r in tab) for m in sorted(tab[0])}}
            )
            for partition in ("all", "slots", "degree", "aligned"):
                q = [
                    r
                    for r in tab
                    if partition == "all"
                    or partition
                    == stage(r, ("slots", "degree")).replace("pass", "aligned")
                ]
                order = STAGES if partition == "all" else ACTIVE
                failures.append(
                    {
                        **keys,
                        "partition": partition,
                        "n": len(q),
                        **{
                            m: sum(stage(r, order) == m for r in q)
                            for m in (*dict.fromkeys((*STAGES, *ACTIVE)), "pass")
                        },
                        **{
                            "same_" + m: sum(r[m] for r in q)
                            for m in (
                                "positive",
                                "profile",
                                "incidence",
                                "oriented",
                                "exact",
                                "roster",
                                "isolated",
                            )
                        },
                    }
                )
    return {
        "profile_permutation.csv": totals,
        "profile_permutation_steps.csv": failures,
    }


def run(root, paired, refs, pilot, full, published):
    store.old.private(root)
    cfg = read(root / prev.STUDY / "protocol.json")
    if (
        cfg["paired"] != digest(paired / "paired.json")
        or cfg["refs"] != digest(refs)
        or cfg["code"] != digest(Path(prev.__file__))
    ):
        raise ValueError("Invalid prior")
    tag = {
        "spec": digest(SPEC),
        "code": digest(Path(__file__)),
        "paired": cfg["paired"],
        "refs": cfg["refs"],
        "modules": [
            digest(Path(x.__file__)) for x in (prev, prev.blind, prev.rt, store, core)
        ],
        "helpers": signature(
            (
                "audit_sewn_order",
                "audit_realized_graphs",
                "score_anonymous_beam",
                "anonymous_pattern",
                "stitch_topology",
                "audit_stitch_novelty",
            )
        ),
        "archives": {
            prev.STUDY: RANK,
            **prev.blind.ARCHIVES,
            prev.prev.STUDY: prev.HIST,
        },
    }
    path = root / (STUDY + "_pilot")
    if pilot:
        if full:
            raise ValueError("Conflicting options")
        rows = core.training(paired, 128)
        rec = {"inputs": tag, "weights": core.exposure(rows, core.schedules(rows))}
        path.mkdir(exist_ok=True)
        if not published:
            record_json(path / "done.json", rec)
        if read(path / "done.json") != rec:
            raise ValueError("Changed pilot")
        print(digest(path / "done.json"), flush=True)
        return
    if read(path / "done.json")["inputs"] != tag:
        raise ValueError("Missing pilot")
    if full:
        store.old.base.check(root / STUDY, "first")
    bank = Counter(core.training(paired, 10000))
    cohort = prev.prev.old.old.cohort(paired, refs)
    store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: evaluate(items, sig, cohort[i - 1], bank),
        tables,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        cli.add_argument(k, type=Path)
    for k in ("pilot", "full", "published"):
        cli.add_argument("--" + k, action="store_true")
    run(**vars(cli.parse_args()))
