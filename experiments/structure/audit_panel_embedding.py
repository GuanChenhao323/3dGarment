"""Maximum panel-count-only repairs on the two complete 8B attempts and Joint."""

import argparse
import json
from pathlib import Path

from audit_sewn_order import levels, sewn
from paired8_transfer import load_sources
from predict_stitch_program import digest, read
from seam_fragments import signature
from select_by_draft import draft
from stitch_topology import structure

from experiments.structure import audit_occupancy as old
from experiments.structure import grade_occupancy as prior
from experiments.structure import panel_embedding as solver

STUDY = "panel_embedding"
SPEC = Path("docs/panel-embedding.md")
MODES = ("loose", "induced", "signed")
store = old.store
check = old.check


def signed(layout):
    return sewn(layout, True)


def measure(layout, target, hist):
    z = {k: hist[k] for k in ("t2", "procedure", "complete") if k in hist}
    z["graph"] = hist["incidence"]
    if layout is None:
        check(hist["witness"]["oriented"] == "reject" and not z["graph"])
        return {**z, "state": "reject"}
    verdict = levels(layout, target)
    check(all(verdict[k] == hist[k] for k in old.GRADES))
    delta = len(layout[0]) - len(target[0])
    check(bool(delta) == (hist["witness"]["oriented"] == "panels"))
    if not delta:
        return {**z, "state": "equal"}
    x, y = (layout, target) if delta < 0 else (target, layout)
    r = {
        **z,
        "state": "under" if delta < 0 else "over",
        "gap": abs(delta),
        "stitches": int(len(x[1]) <= len(y[1])),
    }
    last = r["stitches"]
    for m in MODES:
        a, w, n = solver.embed(x, y, m, signed) if last != 0 else (0, {}, 0)
        if a == 1 and m == "signed":
            # Verify existence on the retained subset with the independent ring matcher.
            from audit_ordered_instructions import annotated, match, rings

            u = solver.restrict(y, set(w.values()))

            def parts(v):
                return rings(annotated(v, ops=[0] * len(v[1])), True)

            check(match(parts(x), parts(u)) == 4)
        r[m] = a
        r[m + "_mapping"] = w
        r[m + "_visits"] = n
        last = a
    return r


def summarize(pop):
    result = {"n": len(pop)}
    result.update(
        {
            k: sum(r["state"] == k for r in pop)
            for k in ("reject", "equal", "under", "over")
        }
    )
    wrong = [r for r in pop if r["state"] in ("under", "over")]
    result.update(
        {
            "wrong": len(wrong),
            "graph": sum(v["graph"] for v in pop),
            "stitches": sum(v["stitches"] for v in wrong),
        }
    )
    for m in MODES:
        result[m] = sum(v[m] == 1 for v in wrong)
        result[m + "_unresolved"] = sum(v[m] == -1 for v in wrong)
        result[m + "_max"] = max((v[m + "_visits"] for v in wrong), default=0)
    return result


def tables(rows):
    counts = []
    links = []
    for g, n in old.GROUPS.items():
        sub = [r for r in rows if g == "all" or r[g]]
        check(len(sub) == n)
        for k in old.ARMS:
            data = [r["results"][k] for r in sub]
            for count in ("all", "under", "over", "one", "many"):
                pop = [
                    v
                    for v in data
                    if count in ("all", v["state"])
                    or (count == "one" and v.get("gap") == 1)
                    or (count == "many" and v.get("gap", 0) > 1)
                ]
                counts.append({"group": g, "arm": k, "range": count, **summarize(pop)})
            if k != "joint":
                for m in ("t2", "procedure", "complete"):
                    for value in (0, 1):
                        pop = [v for v in data if v[m] == value]
                        links.append(
                            {
                                "group": g,
                                "arm": k,
                                "metric": m,
                                "pass": value,
                                **summarize(pop),
                            }
                        )
    t = {(z["group"], z["arm"]): z for z in counts if z["range"] == "all"}
    decision = []
    for k in ("geometry", "program"):
        v = {}
        for mode in ("certain", "possible"):
            groups = [(t[g, k], factor) for g, factor in (("all", 4), ("novel", 2))]
            v[mode] = int(
                all(
                    (r["signed"] + int(mode == "possible") * r["signed_unresolved"]) * f
                    >= r["wrong"]
                    for r, f in groups
                )
            )
        decision.append({"arm": k, **v})
    return {
        "panel_embedding.csv": counts,
        "panel_embedding_checks.csv": links,
        "panel_embedding_gate.csv": decision,
    }


def run(root, val, adr, refs, full, published):
    store.old.private(root)
    cfg = read(root / old.STUDY / "protocol.json")
    hashes, get, _, cases, texts, ref = load_sources(val, adr, refs)
    check(
        cfg["drawings"] == hashes
        and cfg["refs"] == digest(refs)
        and cfg["code"] == digest(Path(old.__file__))
    )
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "archives": {old.STUDY: prior.SOURCE, old.BASE: old.ARCS[old.BASE]},
        "modules": [digest(Path(x.__file__)) for x in (old, old.level, solver, store)],
        "helpers": signature(
            (
                "paired8_transfer",
                "select_by_draft",
                "score_stitch_program",
                "paired_endpoint",
                "stitch_topology",
                "audit_sewn_order",
                "audit_ordered_instructions",
                "audit_realized_graphs",
                "score_anonymous_beam",
            )
        ),
        "refs": cfg["refs"],
        "validation": cfg["validation"],
        "drawings": hashes,
    }

    def calculate(i, items, sig):
        history, base = items
        _, _, q = get(i)
        j = i - 1
        check(
            q == history["source8"]
            and history["input"][old.BASE] == sig[old.BASE]
            and all(
                cases[j][k] == ref[j][k] for k in ("design_id", "garment_id", "images")
            )
        )
        target = structure(json.loads(ref[j]["geometry_text"]))
        out = {}
        for k in old.ARMS:
            layout = (
                old.level.named(base["plans"]["joint"])
                if k == "joint"
                else draft(texts[k][j], k)
            )
            out[k] = measure(layout, target, history["out"][k])
        return {**{k: history[k] for k in old.GROUPS if k != "all"}, "results": out}

    if full:
        store.old.base.check(root / STUDY, "first")
    store.stage(root, STUDY, tag, full, published, calculate, tables)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "val", "adr", "refs"):
        cli.add_argument(k, type=Path)
    for k in ("full", "published"):
        cli.add_argument("--" + k, action="store_true")
    run(**vars(cli.parse_args()))
