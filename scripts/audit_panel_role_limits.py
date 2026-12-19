"""Separate the type, side and amount costs at relaxed and fixed incident sets."""

import argparse
from pathlib import Path

import numpy as np
from audit_ordered_instructions import quality
from audit_panel_star_limits import SEAL, group, maximum
from audit_panel_stars import ALL, ARMS, SOURCES
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked
from grade_typed_links import SUPPORT
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature

from sewable.gen.stitch_program import expand

SPEC = Path("docs/panel-role-limits.md")
FROZEN = "7c6cd524136a1dceb3761df2e9b3aedcf9391003f1c6c74db572c3035bb32274"
LEVELS = ("structure", "kind", "donor", "commands")


def bottleneck(left, right, score):
    """Highest worst score over one bijection."""
    if len(left) != len(right):
        return 0
    if not left:
        return 4
    if len(left) == 1:
        return score(left[0], right[0])
    matrix = np.array([[score(a, b) for b in right] for a in left])
    for k in range(4, 0, -1):
        if len(maximum(matrix >= k)) == len(left):
            return k
    return 0


def neighbor(a, b):
    return bottleneck(a, b, quality)


def compatible(a, b):
    x = [v for k, v in a.items() if k is not None]
    y = [v for k, v in b.items() if k is not None]
    if sorted(map(len, x)) != sorted(map(len, y)):
        return 0
    return min(neighbor(a.get(None, []), b.get(None, [])), bottleneck(x, y, neighbor))


def fixed_levels(truth, ops, trace, stitches, stable):
    out = dict.fromkeys(stable, 4)
    seen = set()
    for op, link, (a, b, _) in zip(ops, trace, stitches, strict=True):
        if link["gt"] is None:
            continue
        ga, gb = link["gt"]
        kind, d, v, length = truth[pair(ga, gb)]
        q = kind, d == tuple(ga), v, length
        r = op[0], op[1] == a, op[3] if len(op) > 3 else None, None
        for name, index in (ga, gb):
            if name in out:
                seen.add((name, index))
                out[name] = min(out[name], quality(r, q))
    if seen != {e for t in truth for e in t if e[0] in out}:
        raise ValueError("Incomplete fixed set")
    return out


def stages(pred, target, subsets, old, fixed):
    names = list(pred)
    panels = list(target)
    matrix = np.array([[compatible(pred[b], target[a]) for b in names] for a in panels])
    out = {}
    for subset, ids in subsets.items():
        selected = matrix[[panels.index(p) for p in ids]]
        choices = {}
        counts = {}
        for k, f in enumerate(LEVELS, 1):
            choices[f] = [[ids[a], names[b]] for a, b in maximum(selected >= k)]
            counts[f] = len(choices[f])
            counts["fixed_" + f] = sum(fixed.get(i, 0) >= k for i in ids)
        prev = old[subset]["counts"]
        if not (
            prev["structure"] == counts["structure"]
            and prev["commands"] == counts["commands"]
            and prev["stable"] == counts["fixed_structure"]
            and prev["requests"] == counts["fixed_commands"]
            and all(counts[f] >= counts["fixed_" + f] for f in LEVELS)
        ):
            raise ValueError("Previous assignment bounds disagree")
        out[subset] = {"counts": counts, "witness": choices}
    return out


def evaluate(ref, d, o, b, prior, old):
    truth = expected(*reference(ref))
    target = group(
        (a[0], z[0], kind, donor[0], v, l)
        for (a, z), (kind, donor, v, l) in truth.items()
    )
    subsets = {k: prior[k] for k in ("panels", "directed")}
    if sorted(target) != subsets["panels"]:
        raise ValueError("Changed panels")
    entries = d["entries"] + b["fresh"]
    out = {}
    cache = {}
    for s in ALL:
        out[s] = {}
        for arm in ARMS:
            j = (b if arm == "joint" else d)["runs"][s][arm]
            if j not in cache:
                e = entries[j]
                u = e["draft"]
                obj = d["drawings"][u]["geometry"]
                ops = expand(obj, e["rules"])
                pred = group(
                    (
                        r[1][0],
                        r[2][0],
                        r[0],
                        r[1][0],
                        r[3] if len(r) > 3 else None,
                        None,
                    )
                    for r in ops
                )
                trace = o["proofs"][u]["initial"]["correspondence"]
                obs = prior["results"][s][arm]
                fixed = fixed_levels(truth, ops, trace, obj["stitches"], obs["stable"])
                if {k for k, v in fixed.items() if v == 4} != set(obs["requests"]):
                    raise ValueError("Fixed commands differ")
                cache[j] = stages(pred, target, subsets, old["runs"][s][arm], fixed)
            out[s][arm] = cache[j]
            for subset in subsets:
                counts = cache[j][subset]["counts"]
                check = old["runs"][s][arm][subset]["counts"]
                if any(check[f] != counts[f] for f in ("structure", "commands")):
                    raise ValueError("Reused bound mismatch")
    return out


def tables(rows, first):
    result = []
    for tag, n in SUPPORT.items():
        g = [r for r in rows if tag == "all" or r[tag]]
        if not first and len(g) != n:
            raise ValueError("Changed population")
        if not g:
            continue
        for part in ("panels", "directed"):
            for s in ALL:
                for k in ARMS:
                    group = [r["runs"][s][k][part]["counts"] for r in g]
                    total = {f: sum(row[f] for row in group) for f in group[0]}
                    result.append(
                        dict(
                            support=tag,
                            subset=part,
                            n=len(g),
                            seed=s,
                            reader=k,
                            target=sum(r[part] for r in g),
                            **total,
                        )
                    )
    return {"panelrole_scores.csv": result}


def run(root, paired, refs, first, published):
    private(root)
    names = {k: v for k, v in SOURCES.items() if k != "interval_verification"} | {
        "panel_stars_v2": "audit_panel_stars",
        "panel_limits": "audit_panel_star_limits",
    }
    src = {k: inputs(root / k, "all", v) for k, v in names.items()}
    hashes = {k: digest(root / k / "all/done.json") for k in src}
    meta = src["panel_limits"][0]
    if not (
        hashes["panel_limits"] == FROZEN
        and hashes["panel_stars_v2"] == SEAL
        and meta["paired"] == digest(paired / "paired.json")
        and meta["refs"] == digest(refs)
        and all(
            meta["inputs"][k] == h for k, h in hashes.items() if k != "panel_limits"
        )
    ):
        raise ValueError("Changed cohort")
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "helpers": signature(
            (
                *names.values(),
                "audit_ordered_instructions",
                "score_rule_recovery",
                "score_coupled_images",
                "score_stitch_program",
                "marginal_draw",
            )
        ),
        "plan": digest(SPEC),
        "inputs": hashes,
        "paired": meta["paired"],
        "refs": meta["refs"],
    }
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        ids = {k: f[name] for k, (_, f) in src.items()}
        d, o, b, prev, old = [checked(root / k, f, i) for k, (_, f) in src.items()]
        if any(old["input"][k] != h for k, h in ids.items() if k != "panel_limits"):
            raise ValueError("Changed reference")
        rows.append(
            {
                "rank": i,
                "input": ids,
                "runs": evaluate(truth[i - 1], d, o, b, prev, old),
                "panels": len(prev["panels"]),
                "directed": len(prev["directed"]),
                "unseen": prev["unseen"],
                "novel": prev["novel"],
            }
        )
    out = root / "panel_role_limits"
    data = tables(rows, first)
    if not published:
        seal(out, stamp, rows, first, data)
    part = "first" if first else "all"
    m, files = inputs(out, part, Path(__file__).stem)
    if stamp != m or any(
        checked(out, files, r["rank"]) != {**r, "source": digest(out / "protocol.json")}
        for r in rows
    ):
        raise ValueError("Different evaluation")
    for k, t in data.items():
        path = out / part / k
        if (
            path.read_bytes() != render(t)
            or published
            and path.read_bytes() != Path("reports", k).read_bytes()
        ):
            raise ValueError("Changed aggregate")
        print(k, digest(path))
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--first", action="store_true")
    mode.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
