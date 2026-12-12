"""Privileged magnitude substitution on frozen free-form image predictions."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_modal_barriers import category
from compare_visible_repairs import pair
from free_pair_readout import project
from guard_cut_geometry import failures
from metric_policy_factorial import restrict
from minimum_seam_radius import isolated
from predict_stitch_program import digest, read, record_json
from probe_free_boundary import radius
from run_free_boundary import assess, grade, mapping_of
from score_modal_gather import split
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_local_seam_graph import residual
from solve_shared_lengths import groups
from summarize_visual_mates import interval, write

from sewable.gen.stitch_program import compact, expand

HEADS = ("program", "measured")


def substitute(ops, truth):
    refs = {pair(*t[1:3]): t for t in truth}
    if len(refs) != len(truth):
        raise ValueError("Repeated reference")
    out = {}
    changed = 0
    for t in ops:
        key = pair(*t[1:3])
        if key in out:
            raise ValueError("Repeated prediction")
        u = refs.get(key)
        if t[0] == "gather" and u and u[0] == "gather" and tuple(t[1]) == tuple(u[1]):
            changed += int(t[3] != u[3])
            t = [*t[:3], u[3]]
        out[key] = t
    if refs.keys() - out.keys():
        raise ValueError("Unknown stitch")
    return [out[k] for k in sorted(out)], changed


def partition(ops, truth):
    pred = {pair(*t[1:3]): t for t in ops}
    return [pred[pair(*t[1:3])] for t in truth]


def example(d, r, b, s, ref):
    if len({x["rank"] for x in (d, r, b, s)}) != 1 or d["status"] != r["status"]:
        raise ValueError("Different drawings")
    out = {
        "rank": d["rank"],
        "unseen": s["unseen"],
        "rejected": int(d["status"] != "ok"),
        "paths": {},
        "checks": {},
        "radii": {},
    }
    for m in HEADS:
        v = s[m]
        out[m] = {
            "changed": 0,
            "prior": v["verified"],
            "verified": v["verified"],
            "exact": v["exact_verified"],
            "before": v["exact_verified"],
            "seams": [],
        }
    if out["rejected"]:
        if s["labels"] or any(not s[m]["generation_rejected"] for m in HEADS):
            raise ValueError("Missing rejection")
        return out
    tr = b["paths"]["trace"]
    truth = tr["oracle"]
    if split(truth) != s["labels"]:
        raise ValueError("Changed classes")
    g = d["geometry"]
    edits = {}
    candidates = {}
    for m in HEADS:
        ops = expand(g, restrict(r[m]))
        plan, count = substitute(ops, truth)
        candidates[m] = partition(ops, truth)
        out[m]["changed"] = count
        if count:
            edits[m] = plan
    if "mode" not in s["labels"] and "other" not in s["labels"]:
        if edits:
            raise ValueError("Changed ordinary seam")
        for m in HEADS:
            bad = set(s["bad"][m])
            out[m]["seams"] = [
                ("ordinary", "ordinary", int(i in bad), int(i in bad), 0)
                for i in range(len(truth))
            ]
        return out
    p = parse_output(compact(g), "geometry")[0]
    mobile, blocked = map(set, isolated(p, truth))
    out["paths"] = project(edits, p)
    issues = failures(p)
    ctx = None
    for m in HEADS:
        w = out[m]
        bad = set(s["bad"][m])
        new = bad
        if m in edits:
            ev = out["paths"][m]
            if ev["status"] != "ok":
                raise ValueError("Solver failure, inspect separately")
            v, q = assess(p, ev, tr, b["plain"]["raw"], issues)
            new = {i for i, t in enumerate(truth) if residual(q, t) > 3}
            if v["cut_directed"]:
                if ctx is None:
                    ctx = mapping_of(p, ref, tr)
                values, proof = grade(q, ctx, tr, v)
                out["checks"][m] = {"values": values, "proof": proof}
                v["verified"] = values["verified"]
            w.update(
                verified=v["verified"], exact=v["verified"] * b["plain"]["raw"]["exact"]
            )
        if not blocked <= bad & new:
            raise ValueError("Violated isolated bound")
        for i, (kind, t, pred) in enumerate(
            zip(s["labels"], truth, candidates[m], strict=True)
        ):
            stage = (
                "ordinary"
                if kind == "ordinary"
                else category(i, t, pred, mobile, blocked)
            )
            closed = 0
            if stage == "correct" and i in new:
                key = str(i)
                if key not in out["radii"]:
                    solution = radius(p, [t], True)
                    out["radii"][key] = (
                        None if solution is None else float(solution["radius"])
                    )
                v = out["radii"][key]
                closed = int(v is None or v > 10.00001)
            w["seams"].append((kind, stage, int(i in bad), int(i in new), closed))
    return out


def summarize(rows):
    counts = []
    details = []
    for m in HEADS:
        for support, group in groups(rows):
            xs = [r[m] for r in group]
            v = np.array([x["verified"] - x["prior"] for x in xs])
            mean, lo, hi = interval(v[:, None])[0]
            counts.append(
                {
                    "method": m,
                    "support": support,
                    "n": len(xs),
                    "rejected": sum(r["rejected"] for r in group),
                    "designs": sum(x["changed"] > 0 for x in xs),
                    "changes": sum(x["changed"] for x in xs),
                    "previous": sum(x["prior"] for x in xs),
                    "verified": sum(x["verified"] for x in xs),
                    "prior_exact": sum(x["before"] for x in xs),
                    "exact_verified": sum(x["exact"] for x in xs),
                    "higher": sum(v > 0),
                    "lower": sum(v < 0),
                    "ppm": mean,
                    "lo_ppm": lo,
                    "hi_ppm": hi,
                }
            )
        for kind in ("mode", "other", "ordinary"):
            for scope in ("all",) if kind == "ordinary" else ("all", "correct"):
                data = []
                for r in rows:
                    matches = [
                        (a, b, c)
                        for k, t, a, b, c in r[m]["seams"]
                        if k == kind and (scope == "all" or t == scope)
                    ]
                    data.append(
                        (
                            len(matches),
                            sum(a for a, b, c in matches),
                            sum(b for a, b, c in matches),
                            sum(a > b for a, b, c in matches),
                            sum(a < b for a, b, c in matches),
                            sum(c for a, b, c in matches),
                        )
                    )
                v = np.array(data)
                n, old, new, f, h, closed = v.sum(0)
                delta = v[:, 3] - v[:, 4]
                mean, lo, hi = interval(delta[:, None])[0]
                details.append(
                    {
                        "method": m,
                        "kind": kind,
                        "scope": scope,
                        "n": len(rows),
                        "designs": sum(v[:, 0] > 0),
                        "matched": n,
                        "previous": old,
                        "over": new,
                        "fixed": f,
                        "harmed": h,
                        "closure": closed if scope == "correct" else "",
                        "higher": sum(delta > 0),
                        "lower": sum(delta < 0),
                        "ppm": mean,
                        "lo_ppm": lo,
                        "hi_ppm": hi,
                    }
                )
    return counts, details


def run(paired, refs, pred, rules, base, archive, modal, grade0, out, first):
    from score_coupled_images import cohort

    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    seal = read(grade0 / "solve/all/done.json")
    old = read(archive / "solve/all/done.json")
    cfg = read(grade0 / "protocol.json")
    stamps = [digest(p / "protocol.json") for p in (archive, modal)]
    if (
        seal["source"] != digest(grade0 / "protocol.json")
        or old["source"] != stamps[0]
        or [cfg["stamps"][i] for i in (0, 3)] != stamps
        or read(archive / "protocol.json")["baseline"] != digest(base / "protocol.json")
        or read(archive / "protocol.json")["refs"] != digest(refs)
        or read(modal / "protocol.json")["source"] != digest(rules / "sealed.json")
        or read(rules / "sealed.json")["rules"] != digest(rules / "rules.json")
        or read(rules / "sealed.json")["source"] != digest(pred / "sealed.json")
        or read(pred / "sealed.json")["paired"] != digest(paired / "paired.json")
        or read(pred / "sealed.json")["files"]["draw.json"]
        != digest(pred / "draw.json")
    ):
        raise ValueError("Changed archives")
    ds = read(pred / "draw.json")
    rs = read(rules / "rules.json")
    cases = cohort(paired, refs)
    if len(ds) != 500 or len(rs) != 500 or len(cases) != 500:
        raise ValueError("Changed cohort")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "audit_modal_barriers",
                    "minimum_seam_radius",
                    "score_modal_gather",
                    "metric_policy_factorial",
                    "probe_free_boundary",
                    "free_pair_readout",
                    "free_boundary_lengths",
                    "run_free_boundary",
                    "summarize_visual_mates",
                    "score_coupled_images",
                )
            ),
            "source": digest(grade0 / "solve/all/done.json"),
            "controls": digest(archive / "solve/all/done.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    records = []
    files = {}
    for i in range(8 if first else 500):
        name = f"case_{i+1:03d}.json"
        path = grade0 / "solve" / name
        prior = archive / "solve" / name
        row = read(path)
        if (
            row["rank"] != i + 1
            or seal["files"][name] != digest(path)
            or old["files"][name] != digest(prior)
            or row["source"][0] != old["files"][name]
            or read(prior)["source"][0] != digest(base / name)
        ):
            raise ValueError("Broken case seal")
        dest = out / name
        if not dest.exists():
            item = example(ds[i], rs[i], read(base / name), row, cases[i])
            record_json(dest, json.loads(compact(dict(**item, source=stamp))))
        data = read(dest)
        if data["rank"] != i + 1 or data["source"] != stamp:
            raise ValueError("Different output")
        for m in HEADS:
            x = data[m]
            if (
                len(x["seams"]) != row[m]["matched"]
                or sum(a for _, _, a, _, _ in x["seams"]) != row[m]["over"]
                or x["prior"] != row[m]["verified"]
            ):
                raise ValueError("Changed denominator")
        records.append(data)
        files[name] = digest(dest)
        if (i + 1) % 100 == 0:
            print(i + 1, flush=True)
    counts, details = summarize(records)
    folder = out / ("first" if first else "all")
    folder.mkdir(exist_ok=True)
    write(folder / "summary.csv", counts)
    write(folder / "seams.csv", details)
    record_json(folder / "done.json", {"source": stamp, "files": files})
    print("complete", len(records), len(counts), len(details), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "paired",
        "refs",
        "pred",
        "rules",
        "base",
        "archive",
        "modal",
        "grade0",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
