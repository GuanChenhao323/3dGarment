"""Test if residual gather violations admit a bounded solution without losing satisfied seams."""

import argparse
from pathlib import Path

from free_boundary_lengths import restore
from guard_cut_geometry import failures
from metric_policy_factorial import restrict
from predict_stitch_program import digest, read, record_json
from probe_free_boundary import radius
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_local_seam_graph import residual
from substitute_gather_amount import substitute
from summarize_visual_mates import write

from sewable.gen.stitch_program import compact, expand
from sewable.solver import SolverConfig
from sewable.solver.solve import _degenerate_edges

POLICIES = ("predicted", "reference", "both")


def merge(a, b):
    return list({compact(x): x for x in a + b}.values())


def witness(p, ops, initial):
    sol = radius(p, ops, True)
    if sol is None:
        return {"radius": None, "inside": 0, "clean": 0}
    value = float(sol["radius"])
    inside = int(value <= 10.00001)
    clean = 0
    if inside:
        q = restore(p, sol)
        clean = int(
            not (failures(q) - initial)
            and not _degenerate_edges(q, SolverConfig().min_edge_mm, p)
        )
    return {"radius": value, "inside": inside, "clean": clean}


def case(d, r, tr, old):
    if not d["rank"] == r["rank"] == old["rank"] or r["status"] != d["status"]:
        raise ValueError("Unpaired inputs")
    out = []
    if d["status"] != "ok":
        if not old["rejected"]:
            raise ValueError("Missing rejection")
        return out
    truth = tr["paths"]["trace"]["oracle"]
    rows = old["program"]["seams"]
    ids = [
        i
        for i, (_, stage, _, after, _) in enumerate(rows)
        if stage == "correct" and after
    ]
    if not ids:
        return out
    obj = d["geometry"]
    p = parse_output(compact(obj), "geometry")[0]
    ops, n = substitute(expand(obj, restrict(r["program"])), truth)
    if n != old["program"]["changed"] or not n:
        raise ValueError("Missing substituted path")
    step = old["paths"]["program"]["step"]
    q = restore(p, **step)
    initial = failures(p)
    if [int(residual(q, t) > 3) for t in truth] != [v[3] for v in rows]:
        raise ValueError("Replay mismatch")
    refs = [t for t in truth if residual(q, t) <= 3]
    protected = [t for t in ops if residual(q, t) <= 3]
    choices = {
        "predicted": protected,
        "reference": refs,
        "both": merge(protected, refs),
    }
    full = restore(p, step["solution"]) if step["solution"] else q
    for kind in ("mode", "other"):
        group = [i for i in ids if rows[i][0] == kind]
        for scope, subset in [("single", [i]) for i in group] + (
            [("all", group)] if group else []
        ):
            targets = [truth[i] for i in subset]
            if any(t not in ops for t in targets):
                raise ValueError("Unsubstituted target")
            item = {
                "kind": kind,
                "scope": scope,
                "ids": subset,
                "closed": int(any(rows[i][-1] for i in subset)),
                "backtracked": int(step["factor"] < 1),
                "full": int(all(residual(full, t) <= 3 for t in targets)),
            }
            cache = {}
            for k, active in choices.items():
                combined = merge(active, targets)
                key = compact(combined)
                if key not in cache:
                    cache[key] = witness(p, combined, initial)
                item[k] = cache[key]
            if item["both"]["inside"] > min(
                item["predicted"]["inside"], item["reference"]["inside"]
            ) or (item["closed"] and any(item[k]["inside"] for k in POLICIES)):
                raise ValueError("Nonmonotone feasibility")
            out.append(item)
    return out


def summarize(records):
    table = []
    for kind in ("mode", "other"):
        for scope in ("single", "all"):
            rows = [
                v
                for group in records
                for v in group
                if v["kind"] == kind and v["scope"] == scope
            ]
            for k in POLICIES:
                table.append(
                    {
                        "kind": kind,
                        "scope": scope,
                        "policy": k,
                        "n": len(rows),
                        "targets": sum(len(x["ids"]) for x in rows),
                        "closed": sum(x["closed"] for x in rows),
                        "backtracked": sum(x["backtracked"] for x in rows),
                        "full": sum(x["full"] for x in rows),
                        "inside": sum(x[k]["inside"] for x in rows),
                        "clean": sum(x[k]["clean"] for x in rows),
                        "covered": sum(len(x["ids"]) * x[k]["clean"] for x in rows),
                    }
                )
    return table


def run(pred, rules, base, archive, modal, grade, amount, out, first):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    proof = read(amount / "all/done.json")
    meta = read(amount / "protocol.json")
    old = read(archive / "solve/all/done.json")
    if (
        proof["source"] != digest(amount / "protocol.json")
        or meta["source"] != digest(grade / "solve/all/done.json")
        or meta["helpers"] != signature(meta["helpers"])
        or meta["controls"] != digest(archive / "solve/all/done.json")
        or old["source"] != digest(archive / "protocol.json")
        or read(archive / "protocol.json")["baseline"] != digest(base / "protocol.json")
        or read(grade / "protocol.json")["stamps"][3] != digest(modal / "protocol.json")
        or read(modal / "protocol.json")["source"] != digest(rules / "sealed.json")
        or read(rules / "sealed.json")["rules"] != digest(rules / "rules.json")
        or read(rules / "sealed.json")["source"] != digest(pred / "sealed.json")
        or read(pred / "sealed.json")["files"]["draw.json"]
        != digest(pred / "draw.json")
    ):
        raise ValueError("Different sources")
    ds, rs = read(pred / "draw.json"), read(rules / "rules.json")
    if len(ds) != 500 or len(rs) != 500:
        raise ValueError("Different split")
    records = []
    for i in range(8 if first else 500):
        name = f"case_{i+1:03d}.json"
        a, b, c = amount / name, archive / "solve" / name, base / name
        if (
            proof["files"][name] != digest(a)
            or old["files"][name] != digest(b)
            or read(b)["source"][0] != digest(c)
            or read(a)["rank"] != i + 1
        ):
            raise ValueError("Changed case")
        records.append(case(ds[i], rs[i], read(c), read(a)))
        if (i + 1) % 100 == 0:
            print(i + 1, flush=True)
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "source": digest(amount / "all/done.json"),
            "helpers": signature(
                (
                    "substitute_gather_amount",
                    "free_boundary_lengths",
                    "probe_free_boundary",
                    "guard_cut_geometry",
                )
            ),
            "records": records,
        },
    )
    write(out / "summary.csv", summarize(records))
    print("complete", len(records), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("pred", "rules", "base", "archive", "modal", "grade", "amount", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
