"""Separate type support from choice errors at the same geometric joins."""

import argparse
from collections import defaultdict
from itertools import permutations
from pathlib import Path

from audit_panel_stars import ALL
from audit_realized_graphs import named
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked
from grade_typed_links import SUPPORT
from local_choices import FROZEN
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_bundle_axis import addresses
from predict_stitch_program import digest, read
from predict_tied_bundles import plans
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature

SPEC = Path("docs/panel-kind-errors.md")
PRIOR = "f64fb9fd3a4c079e3dd6bb4ad8429e63657ffd79f2c3ee1b8944f7164b3f0fdf"
TYPES = ("seam_equal", "ease", "gather")
POLICIES = ("original", "mode", "joint")


def kind(op):
    return "seam_equal" if op == 0 else op[0]


def support(group):
    return int(all(any(col) for col in group) and bool(group)), int(
        any(all(row) for row in zip(*group, strict=True))
    )


def panel(entries):
    options = defaultdict(list)
    errors = set()
    signs = set()
    for h, correct, truth, values, status in entries:
        options[h].append(correct)
        if values["original"] != truth:
            errors.add((truth, values["original"]))
            signs.add(status)
    if not entries:
        raise ValueError("Empty panel")
    valid = [support(z) for z in options.values()]
    ok = {k: int(all(v[k] == truth for _, _, truth, v, _ in entries)) for k in POLICIES}
    return {
        "ok": ok,
        "slot": min(v[0] for v in valid),
        "vector": min(v[1] for v in valid),
        "errors": [list(z) for z in sorted(errors)],
        "signs": sorted(signs),
        "matched": sum(z[-1] == "same" for z in entries),
        "changed": sum(z[-1] == "changed" for z in entries),
        "missing": sum(z[-1] == "missing" for z in entries),
    }


def evaluate(ref, d, o, b, prior, old, a, c, m):
    truth = expected(*reference(ref))
    entries = d["entries"] + b["fresh"]
    all_plans = plans(a, c)
    out = {}
    for s in ALL:
        v = all_plans["typed_" + s]
        current = prior["results"][s]["original"]
        codes = {}
        u = None
        for k in POLICIES:
            j = (b if k == "joint" else d)["runs"][s][k]
            entry = entries[j]
            if u is None:
                u = entry["draft"]
            if entry["draft"] != u:
                raise ValueError("Different input")
            codes[k] = entry["rules"]
        if (
            codes["original"] != v["operations"]
            or codes["mode"] != v["mode"]
            or v["stitches"] != d["drawings"][u]["geometry"]["stitches"]
        ):
            raise ValueError("Wrong structural choices")
        trace = o["proofs"][u]["initial"]["correspondence"]
        slots = addresses(v, m)
        by_panel = defaultdict(list)
        for i, ((h, j, t), (x, y, _), link) in enumerate(
            zip(slots, named(v)[1], trace, strict=True)
        ):
            if link["gt"] is None:
                continue
            ga, gb = link["gt"]
            target = pair(ga, gb)
            desired = truth[target][0]
            vals = {k: kind(codes[k][i]) for k in POLICIES}
            states = [
                TYPES[0 if z[0][t] == 0 else 1 if z[0][t] < 3 else 2]
                for z in m["bank"][h]
            ]
            if states[j] != vals["original"] or not set(vals.values()) <= set(states):
                raise ValueError("Wrong bank")
            allowed = [z == desired for z in states]
            status = (
                "same"
                if pair(x, y) == target
                else "changed"
                if pair(x, y) in truth
                else "missing"
            )
            for p in {ga[0], gb[0]}:
                by_panel[p].append((h, allowed, desired, vals, status))
        panels = {p: panel(by_panel[p]) for p in current["stable"]}
        for part in ("panels", "directed"):
            selected = [r for p, r in panels.items() if p in prior[part]]
            archived = old["runs"][s]["original"][part]["counts"]
            if (
                len(selected) != archived["fixed_structure"]
                or sum(r["ok"]["original"] for r in selected) != archived["fixed_kind"]
            ):
                raise ValueError("Changed type matches")
        out[s] = {p: r for p, r in panels.items() if p in prior["directed"]}
    return out


def summarize(records):
    fail = [r for r in records if r["errors"]]
    if any(
        r["ok"]["original"] != int(not r["errors"])
        or not r["slot"] >= r["vector"] >= max(r["ok"].values())
        for r in records
    ):
        raise ValueError("Impossible reader")
    impossible = [r for r in fail if not r["vector"]]
    out = {
        "stable": len(records),
        "wrong": len(fail),
        "no_slot": sum(not r["slot"] for r in fail),
        "no_vector": len(impossible),
        "changed_error": sum("changed" in r["signs"] for r in impossible),
        "missing_only": sum(
            "changed" not in r["signs"] and "missing" in r["signs"] for r in impossible
        ),
        "same_only": sum(r["signs"] == ["same"] for r in impossible),
    }
    for tag in ("matched", "changed", "missing"):
        out[tag] = sum(r[tag] for r in records)
    for k in ("mode", "joint"):
        out[k + "_gain"] = sum(r["ok"][k] for r in fail)
        out[k + "_loss"] = sum(r["ok"]["original"] and not r["ok"][k] for r in records)
    return out


def tables(rows, first):
    scores = []
    pairs = []
    for tag, n in SUPPORT.items():
        g = [r for r in rows if tag == "all" or r[tag]]
        if not first and len(g) != n:
            raise ValueError("Changed cohort")
        if not g:
            continue
        for s in ALL:
            selected = [v for r in g for v in r["runs"][s].values()]
            info = {"support": tag, "seed": s, "n": len(g)}
            scores.append(dict(**info, **summarize(selected)))
            for a, b in permutations(TYPES, 2):
                subset = [r for r in selected if [a, b] in r["errors"]]
                repair = [r for r in subset if r["vector"]]
                pairs.append(
                    dict(
                        **info,
                        truth=a,
                        pred=b,
                        wrong=len(subset),
                        exclusive=sum(len(r["errors"]) == 1 for r in subset),
                        recoverable=len(repair),
                        single_recoverable=sum(len(r["errors"]) == 1 for r in repair),
                        mode=sum(r["ok"]["mode"] for r in repair),
                        joint=sum(r["ok"]["joint"] for r in repair),
                    )
                )
    return {"panelkind_scores.csv": scores, "panelkind_pairs.csv": pairs}


def run(root, paired, refs, first, published):
    private(root)
    names = {
        "forest_patterns": "draw_forest_programs",
        "forest_verification": "grade_forest_programs",
        "interval_drawings": "draw_interval_programs",
        "panel_stars_v2": "audit_panel_stars",
        "panel_role_limits": "audit_panel_role_limits",
        "typed_draw": "plan_typed_links",
        "typed_repeat_draw": "repeat_typed_draw",
    }
    src = {k: inputs(root / k, "all", v) for k, v in names.items()}
    hashes = {k: digest(root / k / "all/done.json") for k in src}
    meta = src["panel_role_limits"][0]
    fit = root / "typed_fit/all/done.json"
    if not (
        hashes["panel_role_limits"] == PRIOR
        and tuple(hashes.values())[-2:] == FROZEN
        and digest(fit) == src["typed_draw"][0]["fit"]
        and meta["paired"] == digest(paired / "paired.json")
        and meta["refs"] == digest(refs)
        and all(meta["inputs"][k] == hashes[k] for k in list(names)[:4])
    ):
        raise ValueError("Wrong cohort")
    bank = read(fit)
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "fit": digest(fit),
        "helpers": signature(
            (
                *names.values(),
                "audit_realized_graphs",
                "predict_tied_bundles",
                "predict_bundle_axis",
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
        d, o, b, prev, old, a, c = [
            checked(root / k, f, i) for k, (_, f) in src.items()
        ]
        if (
            any(old["input"][k] != ids[k] for k in list(names)[:4])
            or c["input"] != ids["typed_draw"]
        ):
            raise ValueError("Changed inputs")
        rows.append(
            {
                "rank": i,
                "input": ids,
                "runs": evaluate(truth[i - 1], d, o, b, prev, old, a, c, bank),
                "unseen": prev["unseen"],
                "novel": prev["novel"],
            }
        )
    out = root / "panel_kind_errors"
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
