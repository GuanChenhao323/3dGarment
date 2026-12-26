"""Independently reconstruct and grade sealed mixed replacement banks."""

import argparse
import json
from pathlib import Path

from cluster_plan_rules import cluster

from experiments.structure import predict_mixed_blocks as pred

base = pred.base
old = pred.old
model = pred.model
sf = pred.sf
b = pred.b
STUDY = "grade_mixed_blocks"
PRIOR = "77aa20c9bb5c91f5ec50a0de949049be084e4ccb2ed48bf7472090a22c279d18"
UPPER = "785609c105d274df009c8945ecf0a969069fa194b337f4fa7da43fd7c71127a1"
METRICS = base.METRICS[3:]
POLICIES = ("list", "degree", "count")


def evaluate(items, sig, bank, ref):
    new, initial, _, _, _, _, grade, upper = items
    if (
        new["input"] != sig[1:6]
        or grade["input"][:3] != [sig[1], sig[2], sig[5]]
        or upper["input"][:3] != [sig[6], sig[1], sig[2]]
        or any(grade[k] != upper[k] for k in ("unseen", "novel"))
    ):
        raise ValueError("Archive alignment")
    host, voters = pred.prepare(items[1:6], sig[1:6])
    target = old.structure(json.loads(ref["geometry_text"]))
    first = base.score(old.shape(host), target)
    parts = sf.split(host)
    ids = initial["neighbors"][0]
    hkey = b.identity(b.layout(parts))
    if (
        host != grade["key"]
        or first != grade["baseline"]
        or not 0 <= new["examined"] <= new["trials"] <= 4096
    ):
        raise ValueError("Host or budget changed")
    outputs = {}
    cache = {}
    for arm in pred.BANKS:
        entry = new["outputs"][arm]
        control = arm in pred.BANKS[:2]
        seq = initial["outputs"][arm]["items"] if control else entry["items"]
        if len(seq) > 64:
            raise ValueError("Budget")
        seen = {hkey}
        votes = [pred.evidence(host, voters)]
        scores = [first]
        profiles = [pred.structure(tuple(host))[0]]
        for u in seq:
            mode = arm if control else u["mode"]
            if (
                mode not in pred.BANKS[:2]
                or not 1 <= u["position"] <= 32
                or ids[u["position"] - 1] != u["donor"]
            ):
                raise ValueError("Donor changed")
            layout = base.rebuild(parts, bank[u["donor"] - 1], u["edit"], mode)
            acts = u["actions"]
            if (
                len(layout[0]) > 40
                or len(acts) > 320
                or layout != b.layout(sf.split(acts))
            ):
                raise ValueError("Transfer drift")
            d, _, key = pred.structure(tuple(acts))
            if key in seen:
                raise ValueError("Duplicate")
            seen.add(key)
            profiles.append(d)
            votes.append(pred.evidence(acts, voters))
            if key not in cache:
                cache[key] = base.score(old.shape(acts), target)
            hit = cache[key]
            if grade["unseen"] and any(
                hit[j] and m not in upper[mode]
                for j, m in enumerate(base.METRICS[4:], 4)
            ):
                raise ValueError("Outside attainable set")
            scores.append(hit)
        if control and scores[1:] != grade["outputs"][arm]["scores"]:
            raise ValueError("Prior score changed")
        if votes != entry["scores"] or pred.choices(votes) != entry["choices"]:
            raise ValueError("Selector mismatch")
        outputs[arm] = {}
        for budget in pred.BUDGETS:
            pick = entry["choices"][str(budget)]
            outputs[arm][str(budget)] = measure(
                scores[: budget + 1], votes[: budget + 1], profiles[: budget + 1], pick
            )
    return {
        "unseen": grade["unseen"],
        "novel": grade["novel"],
        "key": host,
        "first": first[3:],
        "outputs": outputs,
        "trials": new["trials"],
        "examined": new["examined"],
    }


def measure(scores, votes, profiles, pick):
    best = [max(t) for t in zip(*scores, strict=True)]
    supported = [
        v for s, v in zip(scores, votes, strict=True) if s[4] and not scores[0][4]
    ]
    return {
        "width": len(scores) - 1,
        "profiles": len(set(profiles)),
        "list": best[3:],
        **{k: scores[i][3:] for k, i in pick.items()},
        "new": int(bool(supported)),
        "degree_support": int(any(v[1] for v in supported)),
        "sewn_support": int(any(v[2] for v in supported)),
        **{k + "_change": int(i > 0) for k, i in pick.items()},
    }


def decision(t):
    def hits(group, arm, policy="degree", m="sewn"):
        return t[group, arm, 64, policy][m]

    a = hits("novel", "profile", "list")
    rank = {
        "coverage": int(a >= 11),
        "allocation": int(a > max(hits("novel", k, "list") for k in ("mix", "total"))),
        "preserve": int(hits("unseen", "profile", "list", "exact") >= 13),
    }
    draw = {
        "gain": int(
            hits("all", "profile")
            >= 5 + max(hits("all", k) for k in ("first", *pred.BANKS[:-1]))
        ),
        "novel": int(hits("novel", "profile") > hits("novel", "first")),
        "exact": int(
            hits("unseen", "profile", m="exact") >= hits("unseen", "first", m="exact")
        ),
    }
    return {
        **rank,
        **draw,
        "rank_lists": int(all(rank.values())),
        "draw": int(all(draw.values())),
    }


def tables(rows):
    totals = {}
    pairs = []
    effort = []
    for g, n, prior in (
        ("all", 500, [316, 301, 177]),
        ("unseen", 111, [37, 29, 6]),
        ("novel", 42, [6, 4, 4]),
    ):
        group = [x for x in rows if g == "all" or x[g]]
        first = [x["first"] for x in group]
        if len(group) != n or list(map(sum, zip(*first, strict=True))) != prior:
            raise ValueError("Group changed")
        for budget in pred.BUDGETS:
            by = {}
            for k in pred.BANKS:
                a = [r["outputs"][k][str(budget)] for r in group]
                effort.append(
                    {
                        "group": g,
                        "arm": k,
                        "budget": budget,
                        "n": n,
                        **{
                            m: sum(x[m] for x in a)
                            for m in (
                                "width",
                                "profiles",
                                "new",
                                "degree_support",
                                "sewn_support",
                                "degree_change",
                                "count_change",
                            )
                        },
                    }
                )
                for policy in POLICIES:
                    by[k, policy] = [x[policy] for x in a]
            for policy in POLICIES:
                by["first", policy] = first
            for (k, p), v in by.items():
                totals[g, k, budget, p] = {
                    "group": g,
                    "arm": k,
                    "budget": budget,
                    "policy": p,
                    "n": n,
                    **dict(zip(METRICS, map(sum, zip(*v, strict=True)), strict=True)),
                }
            keys = [
                (p, k, j)
                for p in POLICIES
                for k in ("first", *pred.BANKS[:-1])
                for j in range(3)
            ]
            delta = [
                [by["profile", p][i][j] - by[k, p][i][j] for p, k, j in keys]
                for i in range(n)
            ]
            stats = cluster([r["key"] for r in group], delta)
            for (p, k, j), d, z in zip(
                keys, zip(*delta, strict=True), stats, strict=True
            ):
                pairs.append(
                    {
                        "group": g,
                        "budget": budget,
                        "policy": p,
                        "control": k,
                        "metric": METRICS[j],
                        "gain": d.count(1),
                        "loss": d.count(-1),
                        "plans": z["groups"],
                        "delta": z["delta_ppm"],
                        "lo": z["lo_ppm"],
                        "hi": z["hi_ppm"],
                    }
                )
    return {
        "mixed_scores.csv": list(totals.values()),
        "mixed_pairs.csv": pairs,
        "mixed_support.csv": effort,
        "mixed_gate.csv": [decision(totals)],
        "mixed_trials.csv": [
            {m: sum(r[m] for r in rows) for m in ("trials", "examined")}
        ],
    }


def run(root, data, paired, refs, archive, published):
    old.private(root)
    info = old.read(root / pred.STUDY / "protocol.json")
    past = old.read(root / base.STUDY / "protocol.json")
    if (
        info["code"] != old.digest(Path(pred.__file__))
        or info["spec"] != old.digest(pred.SPEC)
        or info["archives"] != pred.ARCHIVES
        or info["data"] != old.digest(data / "protocol.json")
        or past["refs"] != old.digest(refs)
        or past["paired"] != old.digest(paired / "paired.json")
    ):
        raise ValueError("Protocol drift")
    parents = {
        pred.STUDY: archive,
        **pred.ARCHIVES,
        base.STUDY: PRIOR,
        "exhaustive_joins_checked": UPPER,
    }
    arc = [(root / k, old.bind(root / k, h)) for k, h in parents.items()]
    tag = {
        "code": old.digest(Path(__file__)),
        "spec": info["spec"],
        "archives": parents,
        "refs": past["refs"],
        "paired": past["paired"],
        "modules": [
            old.digest(Path(m.__file__)) for m in (pred, base, b, sf, old, model)
        ],
        "helpers": model.signature(
            (
                "score_coupled_images",
                "score_prefix_beam",
                "audit_sewn_order",
                "stitch_topology",
                "cluster_plan_rules",
                "score_anonymous_beam",
            )
        ),
    }
    out = root / STUDY
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", tag)
    if old.read(out / "protocol.json") != tag:
        raise ValueError("Protocol changed")
    bank = sf.corpus(data)
    rows = []
    for i, ref in enumerate(old.cohort(paired, refs), 1):
        sig = [idx[f"case_{i:03d}.json"] for _, idx in arc]
        items = [old.checked(p, idx, i) for p, idx in arc]
        rows.append({"rank": i, "input": sig, **evaluate(items, sig, bank, ref)})
        if i == 8:
            model.save(out, "first", rows, published)
        if i % 50 == 0:
            print(i, flush=True)
    model.save(out, "all", rows, published, tables(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "data", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("archive")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
