"""Post-hoc partition of the gap between finite witnesses and relaxed motion reach."""

import argparse
from pathlib import Path

from check_plan_evidence import render
from direct_gather_mode import finish
from guard_cut_geometry import failures
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from score_stitch_program import parse_output
from seam_reach import impossible

from experiments.structure import evaluate_walk as base
from experiments.structure import library_motion as motion
from experiments.structure import panel_compatibility as comp
from experiments.structure import panel_library as bank
from experiments.structure.augment_sewn import archive
from sewable.gen.stitch_program import compact, expand

MOVE = "3b78b99ece4cd27eb05d4f53a0fe756f8dbbc725b7f174dd71cc3fb06d1256ce"


def classify(obj, w, rec, before, r, library):
    prior = before["result"]
    solved = rec["result"]
    out = {}
    for arm in comp.ARMS:
        ops = expand(obj, w["rules"][arm])
        indices = prior[arm]["extended"]["picks"]
        panels = []
        for p, t in zip(obj["panels"], r["picks"], strict=True):
            j = indices[p["name"]]
            if j == max(1, len(t["ids"])) or not t["ids"]:
                panels.append(p)
            else:
                i, k, u = t["ids"][j]
                panels.append(bank.graft(p, ((i, k, u), library[i, k])))
        q = parse_output(compact({**obj, "panels": panels}), "geometry")[0]
        no = impossible(q, ops)
        a = solved[arm]["extended"]
        if (
            bool(failures(q)) != bool(a["initial_cut"])
            or not a["solved"] <= int(not no) <= a["possible"]
        ):
            raise ValueError("Changed witness or reach")
        d = {
            "all_blocked": 1 - a["possible"],
            "chosen_blocked": int(a["possible"] and bool(no)),
            "remaining": int(not no and not a["solved"]),
            "attained": a["solved"],
            "attained_clean": int(a["solved"] and not a["cut"]),
            "ruled_out_seams": len(no),
        }
        if (
            sum(
                d[k] for k in ("all_blocked", "chosen_blocked", "remaining", "attained")
            )
            != 1
        ):
            raise ValueError("Invalid gap partition")
        for m in ("start", "extended"):
            b = solved[arm][m]
            d[m + "_both"] = b["solved"] * b["independent"]
            d[m + "_own_only"] = b["solved"] * (1 - b["independent"])
            d[m + "_ref_only"] = b["independent"] * (1 - b["solved"])
            d[m + "_neither"] = (1 - b["independent"]) * (1 - b["solved"])
        out[arm] = d
    return out


def run(root, paired, first, published):
    private(root)
    if first and published:
        raise ValueError("Full reports only")
    src = root / "panel_library"
    cases = archive(root, "panel_library", comp.SEAL)
    prior = archive(root, "panel_compatibility", motion.ARCHIVE)
    solver = archive(root, "panel_move", MOVE)
    meta = read(src / "protocol.json")
    source = archive(root, "witness_closure", meta["sources"]["witness_closure"])
    pilot = read(src / "first/done.json")["files"]
    ix = pilot if first else read(src / "all/done.json")["files"]
    rows = [cases(int(k[5:-5])) for k in sorted(ix) if k.startswith("case_")]
    if digest(paired / "geometry.train.jsonl") != meta["training"] or len(rows) != (
        4 if first else 84
    ):
        raise ValueError("Changed cohort")
    need = set()
    for r in rows:
        i = r["rank"]
        a = prior(i)["result"]
        g = source(i)["drawings"]["predicted"]["geometry"]
        for p, v in zip(g["panels"], r["picks"], strict=True):
            for m in comp.ARMS:
                index = a[m]["extended"]["picks"][p["name"]]
                if index < len(v["ids"]):
                    need.add(tuple(v["ids"][index][:2]))
    library = {
        (i, j): p
        for i, _, g in base.rows(paired, "geometry", 0, 10000)
        for j, p in enumerate(g["panels"])
        if (i, j) in need
    }
    out = root / "panel_move_audit"
    part = "first" if first else "all"
    out.mkdir(exist_ok=True)
    stamp = {
        "code": digest(Path(__file__)),
        "source": [comp.SEAL, motion.ARCHIVE, MOVE],
        "reach": digest(Path("scripts/seam_reach.py")),
    }
    if first:
        record_json(out / "protocol.json", stamp)
    else:
        base.check(out, "first")
        if read(out / "protocol.json") != stamp:
            raise ValueError("Changed protocol")
    if published:
        base.check(out, "all")
    result = []
    saved = {}
    for r in rows:
        i = r["rank"]
        w = source(i)
        obj = w["drawings"]["predicted"]["geometry"]
        rec = classify(obj, w, solver(i), prior(i), r, library)
        row = {
            "source": digest(out / "protocol.json"),
            "rank": i,
            "novel": r["novel"],
            **rec,
        }
        result.append(row)
        f = out / f"case_{i:03d}.json"
        if published or not first and f.name in pilot:
            if row != read(f):
                raise ValueError("Changed result")
        else:
            record_json(f, row)
        saved[f.name] = digest(f)
    summary = {}
    if not first:
        totals = []
        for flag, tag in ((True, "novel"), (False, "familiar")):
            for m in comp.ARMS:
                sub = [r[m] for r in result if r["novel"] == flag]
                if len(sub) != 42:
                    raise ValueError("Changed denominator")
                totals.append(
                    {
                        "support": tag,
                        "arm": m,
                        "n": len(sub),
                        **{k: sum(v[k] for v in sub) for k in sub[0]},
                    }
                )
        summary["panelgap_partition.csv"] = totals
    if not published:
        finish(out, part, saved, summary)
    for k, v in summary.items():
        f = out / part / k
        if (
            render(v) != f.read_bytes()
            or published
            and f.read_bytes() != Path("reports", k).read_bytes()
        ):
            raise ValueError("Summary drift")
        print(k, digest(f))
    print(part, digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
