"""Localize signed-order gaps by exact subsets of four generated plans."""

import argparse
import json
from itertools import combinations, permutations
from pathlib import Path

import numpy as np
from audit_bundle_counts import vocabulary
from audit_ordered_instructions import annotated, rings
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_components import components, footprint
from draw_port_stream import checked
from grade_conditional_links import tally
from grade_typed_links import METRICS, SUPPORT
from option_distance import Model, prepare
from option_sources import columns
from ordered_dictionary import Library
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from propose_bundle_graphs import Search
from propose_option_ratio import ARMS
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import structure
from train_panel_rebalance import ORIGINAL

SPEC = Path("docs/ratio-assembly.md")
PRED = "9c159b1b87334f284b3686a0e308d646c365bef60c5ea8cef5414a664678299f"
GRADE = "2ac6047490904606b860a75ae4b943b682accc78431d1b63be499ae29960e006"


def split_valid(a, b, pieces, c):
    if not ((c == a) | (c == b)).all():
        return False
    for p in pieces:
        groups = [g for g, _ in p]
        if not ((c[groups] == a[groups]).all() or (c[groups] == b[groups]).all()):
            return False
    return True


def switch_decisions(dec, ports, a, b):
    _, pieces = components(a, b, ports, dec.panels)
    for p in pieces:
        c = a.copy()
        g, v = np.array(p).T
        c[g] = v
        values = dec.A @ np.isin(dec.ind, c).astype(int)
        if np.any(values[dec.start :]):
            raise ValueError("Broken port balance")
        if np.all(values >= dec.lo) and np.all(values <= dec.hi):
            yield c


def hierarchy(valid, reachable):
    whole = tuple(range(4))
    if whole not in valid:
        raise ValueError("Missing full-set witness")
    for x in valid:
        for j in set(whole) - set(x):
            if tuple(sorted((*x, j))) not in valid:
                raise ValueError("Non-monotone support")
    if any(tuple(sorted((a, b))) not in valid for a, b in reachable):
        raise ValueError("Connected switch missing from pair")
    return {
        "parents": min(map(len, valid)),
        "first_min": min(len(v) for v in valid if 0 in v),
        "single": int(bool(reachable)),
        "first_single": int(any(a == 0 for a, b in reachable)),
        "first_pair": int(any(0 in v and len(v) == 2 for v in valid)),
    }


def inspect(lib, ports, plans, archive, target, annotations):
    dec = lib.dec
    facts = archive["stats"]
    if not facts["pooled"] or facts["oriented"] or len(plans) != 4:
        raise ValueError("Wrong selection")
    model = Model(lib, prepare(lib, annotations), 1)
    truth = rings(annotations, False), rings(annotations, True)
    zeros = np.zeros(len(dec.ind))
    rows = [dec.offsets[:-1] + v["picks"] for v in plans]

    def score(c):
        plan = dec.unpack(c, zeros, zeros)
        result = tally(plan, target, plans[0]["actions"])
        return {k: result[k] for k in METRICS}

    if [score(c) for c in rows] != archive["scores"]:
        raise ValueError("Different plan metrics")
    valid = {}
    for k in range(2, 5):
        for ids in combinations(range(4), k):
            menu = np.isin(dec.ind, np.concatenate([rows[j] for j in ids]))
            optimum = model.minimize(menu, truth, "both")
            if not optimum:
                raise ValueError("Missing dictionary solution")
            if optimum["distance"]:
                continue
            c = columns(dec, optimum["witness"])
            if not menu[c].all() or not score(c)["oriented"]:
                raise ValueError("Invalid mixture")
            if k == 2:
                a, b = [rows[i] for i in ids]
                _, parts = components(a, b, ports, dec.panels)
                if not split_valid(a, b, parts, c):
                    raise ValueError("Split a dependent block")
            valid[ids] = c.tolist()
    reachable = {}
    tried = set()
    for a, b in permutations(range(4), 2):
        for c in switch_decisions(dec, ports, rows[a], rows[b]):
            if any(np.array_equal(c, v) for v in rows):
                continue
            tried.add(tuple(c))
            if score(c)["oriented"]:
                reachable.setdefault((a, b), []).append(c.tolist())
    return {
        **hierarchy(valid, reachable),
        "totals": facts["both"],
        "graph": facts["incidence"],
        "tested": len(tried),
        "subsets": [[list(ids), v] for ids, v in valid.items()],
        "hits": [[list(ids), v] for ids, v in reachable.items()],
    }


def tables(rows):
    tab = []
    for tag, n in SUPPORT.items():
        for mode in ARMS:
            cases = [r for r in rows[mode] if tag == "all" or r[tag]]
            for flag in (False, True) if mode == "new" else (False,):
                t = [r for r in cases if not flag or not r["sum_pool"]]
                tab.append(
                    {
                        "support": tag,
                        "n": n,
                        "method": mode,
                        "sum_missing": int(flag),
                        "gaps": len(t),
                        "wrong_totals": sum(not r["totals"] for r in t),
                        "wrong_graph": sum(r["totals"] - r["graph"] for r in t),
                        "wrong_order": sum(r["graph"] for r in t),
                        **{
                            name: sum(r["parents"] == j for r in t)
                            for j, name in enumerate(("two", "three", "four"), 2)
                        },
                        **{
                            k: sum(r[k] for r in t)
                            for k in ("single", "first_pair", "first_single", "tested")
                        },
                        "switch_pairs": sum(len(r["hits"]) for r in t),
                    }
                )
    x = next(
        v
        for v in tab
        if v["support"] == "novel" and v["method"] == "new" and not v["sum_missing"]
    )
    if x["gaps"] != 5 or [len(rows[m]) for m in ARMS] != [13, 10, 48]:
        raise ValueError("Gaps changed")
    gate = {
        "from_first": int(x["first_single"] >= 3),
        "multiple": int(x["three"] + x["four"] >= 3),
    }
    return {"ratiojoin_counts.csv": tab, "ratiojoin_gate.csv": [gate]}


def run(root, paired, refs, first, published):
    private(root)
    pred = root / "option_ratio"
    grade = root / "option_ratio_grade"
    p, pf = inputs(pred, "all", "propose_option_ratio")
    g, gf = inputs(grade, "all", "grade_option_ratio")
    fit = root / "typed_fit/all/done.json"
    if (
        digest(pred / "all/done.json") != PRED
        or g["pred"] != PRED
        or digest(grade / "all/done.json") != GRADE
        or digest(fit) != ORIGINAL
        or digest(paired / "paired.json") != p["paired"]
        or digest(refs) != read(root / "seam_mass_grade/protocol.json")["refs"]
    ):
        raise ValueError("Archive drift")
    train = read(fit)
    lib = Library(Search(*vocabulary(train)), train["bank"])
    ports = footprint(lib.dec)
    truth = cohort(paired, refs)
    out = root / "ratio_assembly"
    out.mkdir(exist_ok=True)
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "spec": digest(SPEC),
        "inputs": [PRED, GRADE, ORIGINAL],
        "refs": digest(refs),
        "helpers": {
            **p["helpers"],
            **g["helpers"],
            **signature(
                (
                    "grade_option_ratio",
                    "option_sources",
                    "draw_port_components",
                    "audit_bundle_counts",
                    "option_distance",
                    "ordered_dictionary",
                )
            ),
        },
    }
    if first:
        record_json(out / "protocol.json", meta)
    else:
        prev, saved = inputs(out, "all" if published else "first", Path(__file__).stem)
        if prev != meta or any(digest(out / k) != v for k, v in saved.items()):
            raise ValueError("Changed run")
    rows = {m: [] for m in ARMS}
    for i in range(1, 501):
        gr = checked(grade, gf, i)
        for m in ARMS:
            a = gr["results"][m]
            if (
                first
                and len(rows[m]) >= 2
                or not a["stats"]["pooled"]
                or a["stats"]["oriented"]
            ):
                continue
            case = checked(pred, pf, i)
            key = f"case_{i:03d}.json"
            if (
                gr["input"][0] != pf[key]
                or case["plans"][m]["candidates"][0]
                != case["plans"]["sum"]["candidates"][0]
            ):
                raise ValueError("Wrong prediction")
            ref = truth[i - 1]
            target = structure(json.loads(ref["geometry_text"]))
            ann = annotated(target, truth=expected(*reference(ref)))
            z = inspect(lib, ports, case["plans"][m]["candidates"], a, target, ann)
            rows[m].append(
                {
                    "rank": i,
                    "inputs": [pf[key], gf[key]],
                    "novel": gr["novel"],
                    "unseen": gr["unseen"],
                    "sum_pool": gr["results"]["sum"]["stats"]["pooled"],
                    **z,
                }
            )
    rows = json.loads(json.dumps(rows))
    name = "pilot.json" if first else "results.json"
    if first and any(len(t) != 2 for t in rows.values()):
        raise ValueError("Pilot incomplete")
    if not first and read(out / "pilot.json") != {k: v[:2] for k, v in rows.items()}:
        raise ValueError("Pilot drift")
    extra = {} if first else tables(rows)
    part = "first" if first else "all"
    if published:
        if read(out / name) != rows:
            raise ValueError("Different mixtures")
    else:
        record_json(out / name, rows)
        finish(out, part, {name: digest(out / name)}, extra)
    for k, v in extra.items():
        if render(v) != (out / part / k).read_bytes() or (
            published and render(v) != Path("reports", k).read_bytes()
        ):
            raise ValueError("Table drift")
        print(k, digest(out / part / k))
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    for opt in ("first", "published"):
        g.add_argument("--" + opt, action="store_true")
    run(**vars(p.parse_args()))
