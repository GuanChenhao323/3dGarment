"""Account for matched command changes and exact selection limits by layout."""

import argparse
from collections import Counter
from pathlib import Path

from compare_visible_repairs import pair
from predict_stitch_program import digest, read
from score_rule_recovery import agreement

from experiments.structure import attach_cross_reader as old
from experiments.structure import cross_reader_masks as calc
from experiments.structure.cross_reader_masks import choices

past = old.past
audit = old.audit
STUDY = "cross_reader_opportunity"
SPEC = Path("docs/cross-reader-opportunity.md")
ARCHIVES = {
    old.STUDY: "e12cb95019ffed769f4c89107be5d714f66ba73b247db7991eb3bac536c87c73",
    **old.ARCHIVES,
}
ARMS = old.blind.LAYOUTS
KINDS = ("seam_equal", "ease", "floor", "variable")
STAGES = ("target", "matched", "both", "gain", "loss", "role", "amount")


def kind(q):
    if q[0] != "gather":
        return q[0]
    return "floor" if abs(q[2] - 1.1) <= 1e-6 else "variable"


def account(arm, detail, origin, truth):
    entry, trace, base, rules = detail
    if rules is None:
        raise ValueError("S268 reported no rejections")
    obj = entry["drawing"]["geometry"]
    p = old.parse_output(old.compact(obj), "geometry")[0]
    q = old.restore(p, entry["solutions"][arm + "_mode"])
    ops = [old.expand(obj, rules[k]) for k in ("mode", "image")]
    counts = {k: Counter() for k in KINDS}
    for v in truth.values():
        counts[kind(v)]["target"] += 1
    panels = []
    hit = []
    fit = []
    seen = set()
    for i, (st, link, x, y) in enumerate(
        zip(obj["stitches"], trace["correspondence"], *ops, strict=True)
    ):
        if link["stitch"] != i:
            raise ValueError("Broken order")
        if link["source"] == "unmatched":
            continue
        u, v = link["gt"]
        key = pair(u, v)
        if key in seen or link["source"] != "gt_match":
            raise ValueError("Repeated or non-reference assignment")
        seen.add(key)
        t = truth[key]
        z = counts[kind(t)]
        z["matched"] += 1
        side = tuple(st[0] if tuple(u) == t[1] else st[1])
        mask = on = 0
        role = False
        for bit, op in ((1, x), (2, y)):
            if pair(*op[1:3]) != pair(*st[:2]):
                raise ValueError("Changed endpoint")
            r = agreement(t[0], t[2], t[3], op, side)
            role |= bool(r.get("side"))
            if r.get("three"):
                mask |= bit
                if q is not None and audit.residual(q, op) <= 3:
                    on |= bit
        z[("amount" if role else "role", "loss", "gain", "both")[mask]] += 1
        panels.append((st[0][0], st[1][0]))
        hit.append(mask)
        fit.append(on)
    complete = int(len(seen) == len(obj["stitches"]) == len(truth) > 0)
    command = choices(panels, hit, complete)
    joint = choices(panels, fit, complete and base["mode"]["verified"])
    for bit, name in ((1, "mode"), (2, "image")):
        a = origin[name]
        if (a["complete"], a["hits"], a["full_rule"], a["joint"]) != (
            complete,
            sum(bool(t & bit) for t in hit),
            command[name],
            joint[name],
        ):
            raise ValueError("Historical grade drift")
    failed = complete - command["edge"]
    role = int(any(c["role"] for c in counts.values()))
    amount = int(any(c["amount"] for c in counts.values()))
    if failed != int(complete and (role or amount)):
        raise ValueError("Incorrect end state")
    return {
        "complete": complete,
        "extra": len(obj["stitches"]) - len(seen),
        "counts": counts,
        "command": command,
        "joint": joint,
        "role": failed * role * (1 - amount),
        "amount": failed * amount * (1 - role),
        "mixed": failed * role * amount,
        "masks": list(zip(panels, hit, fit, strict=True)),
    }


def evaluate(items, sig, ref):
    attached, *sources = items
    if any(attached["input"][k] != sig[k] for k in old.ARCHIVES):
        raise ValueError("Changed parent")
    details, group = old.unpack(sources, sig)
    truth = audit.expected(*audit.reference(ref))
    return {
        **group,
        "arms": {a: account(a, details[a], attached["scores"][a], truth) for a in ARMS},
    }


def tables(rows):
    counts = []
    reach = []
    effect = []
    for group, n in past.SUPPORT.items():
        seq = [r for r in rows if group == "all" or r[group]]
        if len(seq) != n:
            raise ValueError("Population")
        for arm in ARMS:
            header = {"group": group, "layout": arm, "n": n}
            z = [r["arms"][arm] for r in seq]
            for flag, label in ((0, "partial"), (1, "complete")):
                part = [r for r in z if r["complete"] == flag]
                for k in KINDS:
                    counts.append(
                        {
                            **header,
                            "map": label,
                            "cases": len(part),
                            "kind": k,
                            **{
                                f: sum(r["counts"][k].get(f, 0) for r in part)
                                for f in STAGES
                            },
                        }
                    )
            for metric in ("command", "joint"):
                reach.append(
                    {
                        **header,
                        "metric": metric,
                        **{
                            f: sum(r[f] for r in z)
                            for f in ("complete", "extra", "role", "amount", "mixed")
                        },
                        **{k: sum(r[metric][k] for r in z) for k in z[0][metric]},
                    }
                )
            delta = []
            for r in z:
                total = sum(
                    c.get("gain", 0) - c.get("loss", 0) for c in r["counts"].values()
                )
                delta.append(
                    [total * (1 - r["complete"]), total * r["complete"], total]
                )
            for k, d, s in zip(
                ("partial", "complete", "all"),
                zip(*delta, strict=True),
                past.prior.cluster([r["group"] for r in seq], delta),
                strict=True,
            ):
                effect.append(
                    {
                        **header,
                        "map": k,
                        "net": sum(d),
                        "clusters": s["groups"],
                        "delta": s["delta_ppm"],
                        "lo": s["lo_ppm"],
                        "hi": s["hi_ppm"],
                    }
                )
    t = {
        (r["group"], r["layout"], r["metric"]): r["pair"] - max(r["mode"], r["image"])
        for r in reach
    }
    gate = [
        {
            "layout": a,
            "added": t["all", a, "command"],
            "static": t["all", a, "joint"],
            "unseen": t["unseen", a, "command"],
        }
        for a in ARMS
    ]
    advance = int(
        all(r["added"] >= 10 and r["static"] >= 5 and r["unseen"] >= 1 for r in gate)
    )
    return {
        "cross_opportunity_counts.csv": counts,
        "cross_opportunity_bounds.csv": reach,
        "cross_opportunity_effects.csv": effect,
        "cross_opportunity_gate.csv": [{**r, "advance": advance} for r in gate],
    }


def run(root, paired, refs, full, published):
    cfg = old.protocol(root, paired, refs)
    if cfg != read(root / old.STUDY / "protocol.json"):
        raise ValueError("Changed attachment")
    tag = {
        "archives": ARCHIVES,
        "paired": cfg["paired"],
        "refs": cfg["refs"],
        "spec": digest(SPEC),
        "code": digest(Path(__file__)),
        "calc": digest(Path(calc.__file__)),
        "source": digest(root / old.STUDY / "protocol.json"),
    }
    if full:
        old.store.old.base.check(root / STUDY, "first")
    pop = old.store.old.cohort(paired, refs)
    old.store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: evaluate(items, sig, pop[i - 1]),
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
