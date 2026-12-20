"""Estimate directed amounts from anonymous generated boundary and role neighbourhoods."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

import numpy as np
from audit_stitch_novelty import records
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from exchange_free_role_amounts import ARMS, MEASURES, TOOLS, evaluate
from fit_contour_amounts import TRAIN as BANK_PAIR
from fit_contour_amounts import Pool
from fit_stitch_address_table import addresses, config
from grade_joint_commands import ALL, interval
from grade_typed_links import SUPPORT
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_free_panel_roles import transformed
from predict_stitch_program import digest, read
from score_coupled_images import cohort
from seam_fragments import signature
from stitch_topology import structure
from trace_command_transfer import LABELS
from visual_gather_votes import PAIRING

from sewable.gen.stitch_program import compact
from sewable.gen.train import target_of

TRAIN = "c275a5996212a77246739c23adc4c535c182f13da1d2f90f506b15be774b0150"
PLAN = Path("docs/anonymous-role-amounts.md")
MODES = ("global", "structure", "context", "median")
LEVELS = ("role", "shape", "kind")


def keys(obj, ops):
    sizes, stitches = structure(obj)
    ports = {}
    for (a, b, f), op in zip(stitches, ops, strict=True):
        for j, (p, q) in enumerate(((a, b), (b, a))):
            if p in ports:
                raise ValueError("Repeated seam")
            label = 1 if not op else (2 if op[0] == "ease" else 4) + int(j == op[1])
            ports[p] = (q, f, label)

    def word(root, mate):
        p, i = root
        n = sizes[p]
        geometry = []
        roles = []
        for offset in range(n):
            slot = (p, (i + offset) % n)
            if slot not in ports:
                geometry.append((-1, -1, -1))
                roles.append(0)
                continue
            (q, h), flip, label = ports[slot]
            if p == q:
                contact = 0, (h - i) % n
            elif mate[0] == q:
                contact = 1, (h - mate[1]) % sizes[q]
            else:
                contact = 2, 0
            geometry.append((int(flip), *contact))
            roles.append(label)
        return tuple(geometry), tuple(roles)

    for (a, b, _), op in zip(stitches, ops, strict=True):
        if not op:
            yield None
            continue
        d, r = (b, a) if op[1] else (a, b)
        x, y = word(d, r)
        u, v = word(r, d)
        structural = (op[0], a[0] == b[0], x, u)
        yield ((structural, y, v), structural, op[0])


def fit(paired, store):
    cfg = read(store / "fit/protocol.json")
    # The two frozen manifests differ. Require identical training file, readers and engine.
    source = config(paired)
    path = store / "fit/all"
    meta = read(path / "done.json")
    if (
        digest(path / "done.json") != TRAIN
        or source["paired"] != PAIRING
        or cfg["source"] != {**source, "paired": BANK_PAIR}
        or cfg["code"] != digest(Path(__file__).with_name("fit_contour_amounts.py"))
        or cfg["helpers"] != signature(cfg["helpers"])
        or meta["source"] != digest(store / "fit/protocol.json")
        or digest(path / "bank.json") != meta["hash"]
    ):
        raise ValueError("Wrong training data")
    observations = iter(read(path / "bank.json"))
    groups = defaultdict(list)
    n = 0
    for r in records(paired / "program.train.jsonl"):
        obj = json.loads(target_of(r))
        ops = obj["relations"]
        for spec, k, op in zip(addresses(obj), keys(obj, ops), ops, strict=True):
            if not op:
                continue
            where, kind, side, t, d, rec = next(observations)
            if compact(where) != compact(spec) or [kind, side, t] != op:
                raise ValueError("Alignment lost")
            n += 1
            for i, name in enumerate(k):
                groups[i, name].append((t, d, rec))
    if n != 77669 or next(observations, None) is not None:
        raise ValueError("Missing amounts")
    result = {}
    for (i, name), rows in groups.items():
        kind = (name[0][0], name[0], name)[i]
        result[i, name] = (Pool(rows, kind).freq, float(median(x[0] for x in rows)))
    return result


def propose(bank, obj, ops):
    commands = {m: [] for m in MODES}
    counts = Counter()
    for key, op in zip(keys(obj, ops), ops, strict=True):
        if not op:
            for row in commands.values():
                row.append(0)
            continue
        options = [(j, bank[j, v]) for j, v in enumerate(key) if (j, v) in bank]
        level, (pick, mid) = options[0]
        counts[LEVELS[level]] += 1
        bare = next(x[0] for j, x in options if j >= 1)
        vals = (options[-1][1][0], bare, pick, mid)
        for m, v in zip(MODES, vals, strict=True):
            commands[m].append([*op[:2], v])
    return {"original": ops, **commands, "support": dict(counts)}


def predict(bank, d, p, i):
    runs = {}
    for s in ALL:
        e = d["entries"][d["runs"][s]["original"]]
        j = e["draft"]
        item = p["results"][str(j)]
        if p["runs"][s] != j:
            raise ValueError("Different draft")
        if "failed" in item:
            runs[s] = None
            continue
        obj = d["drawings"][j]["geometry"]
        result = {"draft": j}
        for m, ops in zip(ARMS, [e["rules"], item["commands"]["panel"]], strict=True):
            result[m] = propose(bank, obj, ops)
            if i in PILOT and result[m] != propose(bank, transformed(obj), ops):
                raise ValueError("Boundary dependence")
        runs[s] = result
    return runs


def grade(d, pred, g, c, ref):
    scores = {}
    for m in MODES:
        view = {}
        for s, v in pred.items():
            if v is None:
                view[s] = None
                continue
            lists = [v[a][k] for a in ARMS for k in ("original", m)]
            view[s] = [v["draft"], lists]
        res = evaluate(d, view, g, c, ref)
        for s, r in res.items():
            for j, a in enumerate(ARMS):
                z = scores.setdefault(s, {}).setdefault(a, {})
                x, y = r["metrics"][2 * j : 2 * j + 2]
                if z.setdefault("base", x) != x:
                    raise ValueError("Baseline")
                z[m] = y
    return scores


def tables(rows, first):
    if first:
        return {}
    counts = []
    effects = []
    names = ("base", *MODES)
    for sub, n in SUPPORT.items():
        r = [v for v in rows if sub == "all" or v[sub]]
        if len(r) != n:
            raise ValueError("Population")
        for a in ARMS:
            x = np.array(
                [[[v["scores"][s][a][m] for m in names] for s in ALL] for v in r]
            )
            hist = Counter()
            for v in r:
                for z in v["supports"]:
                    if z:
                        hist.update(z[a])
            for j, m in enumerate(names):
                counts.append(
                    {
                        "subset": sub,
                        "n": n,
                        "reader": a,
                        "value": m,
                        **dict(
                            zip(MEASURES, x[:, :, j].sum((0, 1)).tolist(), strict=True)
                        ),
                        **{k: hist[k] for k in LEVELS},
                    }
                )
            for j, m in enumerate(names):
                if m == "context":
                    continue
                d = x[:, :, names.index("context")] - x[:, :, j]
                y = d.mean(1)
                ng, (l, u) = interval(y, [v["group"] for v in r])
                for h, k in enumerate(MEASURES):
                    scale = 1 if h < 2 else 100
                    effects.append(
                        {
                            "subset": sub,
                            "n": n,
                            "groups": ng,
                            "reader": a,
                            "baseline": m,
                            "metric": k,
                            "up": int((d[:, :, h] > 0).sum()),
                            "down": int((d[:, :, h] < 0).sum()),
                            "net": int(d[:, :, h].sum()),
                            "delta": round(float(100 * y[:, h].mean() / scale), 6),
                            "lo": round(float(l[h] / scale), 6),
                            "hi": round(float(u[h] / scale), 6),
                        }
                    )
    return {"portamount_counts.csv": counts, "portamount_effects.csv": effects}


def run(root, paired, store, refs, first, published, scoring):
    private(root)
    pred = root / "panel_num_blind"
    out = root / "panel_num_grade" if scoring else pred
    sources = list(TOOLS if scoring else TOOLS[:2])
    if scoring:
        sources.append((pred.name, Path(__file__).stem, digest(pred / "all/done.json")))
    idx = []
    for k, script, h in sources:
        src = root / k
        meta, f = inputs(src, "all", script)
        if (
            digest(src / "all/done.json") != h
            or "paired" in meta
            and meta["paired"] != digest(paired / "paired.json")
            or "refs" in meta
            and meta["refs"] != digest(refs)
        ):
            raise ValueError("Input drift")
        idx.append(f)
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "helpers": signature(
            (
                "exchange_free_role_amounts",
                "grade_free_panel_roles",
                "predict_free_panel_roles",
                "fit_contour_amounts",
                "fit_stitch_address_table",
                "score_rule_recovery",
                "audit_ordered_instructions",
                "score_coupled_images",
                "score_stitch_program",
                "stitch_topology",
                "marginal_draw",
                "grade_joint_commands",
                "repeat_typed_grade",
                "trace_command_transfer",
                "grade_typed_links",
            )
        ),
        "sources": [h for _, _, h in sources],
        "train": TRAIN,
        "plan": digest(PLAN),
    }
    if scoring:
        truth = cohort(paired, refs)
        stamp["refs"] = digest(refs)
    else:
        bank = fit(paired, store)
    rows = []
    for i in PILOT if first else range(1, 501):
        key = [f[f"case_{i:03d}.json"] for f in idx]
        d, p, *others = [
            checked(root / k, f, i) for (k, _, _), f in zip(sources, idx, strict=True)
        ]
        if p["input"][0] != key[0]:
            raise ValueError("Lost pairing")
        if scoring:
            g, c, r = others
            if (
                c["input"][1:] != [key[0], key[2], key[1]]
                or g["input"][0] != key[0]
                or r["input"] != key[:2]
            ):
                raise ValueError("Lost scores")
            scores = grade(d, r["runs"], g, c, truth[i - 1])
            supports = [
                {a: v[a]["support"] for a in ARMS} if v else None
                for v in r["runs"].values()
            ]
            rows.append(
                {
                    "rank": i,
                    "input": key,
                    **{k: c[k] for k in LABELS},
                    "scores": scores,
                    "supports": supports,
                }
            )
        else:
            rows.append({"rank": i, "input": key, "runs": predict(bank, d, p, i)})
    part = "first" if first else "all"
    t = tables(rows, first) if scoring else {}
    if not published:
        seal(out, stamp, rows, first, t)
    info, files = inputs(out, part, Path(__file__).stem)
    if info != stamp:
        raise ValueError("Changed protocol")
    for r in rows:
        if checked(out, files, r["rank"]) != {
            **r,
            "source": digest(out / "protocol.json"),
        }:
            raise ValueError("Changed case")
    for name, data in t.items():
        f = out / part / name
        if (
            render(data) != f.read_bytes()
            or published
            and render(data) != (Path("reports") / name).read_bytes()
        ):
            raise ValueError("Table drift")
        print(name, digest(f))
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("paired", type=Path)
    p.add_argument("refs", type=Path)
    p.add_argument("store", type=Path)
    p.add_argument("--scoring", action="store_true")
    opts = p.add_mutually_exclusive_group()
    for k in ("first", "published"):
        opts.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
