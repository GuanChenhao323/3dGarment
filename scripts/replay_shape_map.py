"""Reconstruct joint verdicts by exact command identity and necessary role failures."""

import argparse
import json
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from check_role_gains import LOCK
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_continued_roles import SYMMETRIC
from grade_cycle_options import OLD
from number_witness import LIMIT
from paired8_transfer import load_sources
from paired_program_peers import archive
from predict_cycle_amounts import METHODS
from predict_cycle_options import CROSS
from predict_stitch_program import digest
from score_rule_recovery import expected, score
from score_stitch_program import reference
from seam_fragments import signature

PLAN = Path("docs/shape-joint-replay.md")
FIELDS = ("complete", "donor", "full", "joint", "limit", "exact", "blocked", "room")
CONTROL = {
    "geometry": {"procedure": "G", "masked": "C"},
    "program": {"procedure": "P", "emitted": "E"},
}


def reconstruct(case, donor, full, ops=None):
    if case is None:
        if donor or full:
            raise ValueError("Role pass without complete map")
        return dict.fromkeys(FIELDS, 0)
    if full and not donor:
        raise ValueError("Full program without roles")
    if donor:
        if ops is not None and ops != case["operations"]["length"]["operations"]:
            raise ValueError("Different commands on role-perfect input")
        if full != case["roles"]["full_rule"]:
            raise ValueError("Different numerical recovery")
    joint = int(donor and case["roles"]["joint"])
    limit = int(donor and case["bounds"][0])
    exact = int(donor and case["all"]["joint"])
    if max(joint, exact) > limit or joint > full:
        raise ValueError("Contradiction of reference reach")
    return dict(
        zip(
            FIELDS,
            (
                1,
                int(donor),
                int(full),
                joint,
                limit,
                exact,
                int(donor) - limit,
                limit - joint,
            ),
            strict=True,
        )
    )


def evaluate(texts, i, labels, grade, pred, limits, ctrl, base):
    out = {}
    for arm, methods in METHODS.items():
        case = limits[arm]
        drawing = pred[arm]
        if bool(case) != bool(grade["results"][arm + "_equal"]["complete"]) or (
            drawing is None
        ) != bool(grade["results"][arm + "_equal"]["generation_rejected"]):
            raise ValueError("Map or acceptance drift")
        if case:
            stitches = json.loads(texts[arm][i - 1])["stitches"]
            links = grade["proof"][arm]["initial"]
            if links != case["proof"]["initial"] or not len(stitches) == len(
                links
            ) == len(labels):
                raise ValueError("Changed assignment")
        for m in (*methods, *(("masked",) if arm == "geometry" else ())):
            control = CONTROL[arm].get(m)
            v = ctrl["scores"][control] if control else None
            if v is not None:
                if v["complete"] != int(bool(case)):
                    raise ValueError("Control map changed")
                if control != "C" and v != base["scores"][control + "_contour_tight"]:
                    raise ValueError("Original symmetric outcome changed")
            if not case:
                verdict = reconstruct(None, 0, 0)
            elif m == "masked":
                if v != case["controls"]["model"]:
                    raise ValueError("Masked policy changed")
                verdict = reconstruct(case, v["side"] == len(labels), v["full_rule"])
            else:
                ops = drawing[m]["contour"]
                result = score(labels, stitches, ops, links)["all"]
                if not result["complete"]:
                    raise ValueError("Incomplete correspondence")
                verdict = reconstruct(
                    case, result["full_side"], result["full_rule"], ops
                )
            if v is not None and (
                verdict["joint"] != v["joint"]
                or verdict["full"] != v["full_rule"]
                or verdict["donor"] != int(v["complete"] and v["side"] == v["matched"])
            ):
                raise ValueError("Reconstructed verdict differs")
            out[arm + "_" + m] = verdict
    return out


def tables(rows):
    rng = np.random.default_rng(1212)
    counts = []
    paired = []
    flow = []
    for subset, n in (("all", 500), ("nonmodal", 303), ("unseen", 111)):
        g = [r for r in rows if subset == "all" or r[subset]]
        if len(g) != n:
            raise ValueError("Subset changed")
        w = rng.multinomial(n, np.full(n, 1 / n), size=10000).astype(float)
        for arm, controls in (
            ("geometry", ("procedure", "graph", "masked")),
            ("program", ("procedure", "graph", "emitted")),
        ):
            a = {
                m: {
                    k: np.array([r["scores"][arm + "_" + m][k] for r in g])
                    for k in FIELDS
                }
                for m in ("shape", *controls)
            }
            meta = {"subset": subset, "source": arm, "n": n}
            for m, z in a.items():
                counts.append(
                    {**meta, "method": m, **{k: int(arr.sum()) for k, arr in z.items()}}
                )
            z = a["shape"]
            for control in controls:
                b = a[control]
                for key in ("donor", "full", "joint", "limit", "exact"):
                    d = z[key] - b[key]
                    lo, hi = np.percentile(w @ d, [2.5, 97.5])
                    paired.append(
                        {
                            **meta,
                            "control": control,
                            "metric": key,
                            "gain": int(sum(d > 0)),
                            "loss": int(sum(d < 0)),
                            "delta": int(d.sum()),
                            "lo": round(float(lo), 4),
                            "hi": round(float(hi), 4),
                        }
                    )
                for label, keep, u in (
                    ("gain", z["donor"] > b["donor"], z),
                    ("loss", z["donor"] < b["donor"], b),
                ):
                    flow.append(
                        {
                            **meta,
                            "control": control,
                            "direction": label,
                            "roles": int(keep.sum()),
                            **{
                                k: int(u[k][keep].sum())
                                for k in ("full", "joint", "limit", "exact", "blocked")
                            },
                        }
                    )
                shared = z["donor"] == b["donor"]
                if any((z[k][shared] != b[k][shared]).any() for k in FIELDS):
                    raise ValueError("Different verdict on common roles")
    return {
        "shapemap_totals.csv": counts,
        "shapemap_pairs.csv": paired,
        "shapemap_flow.csv": flow,
    }


def run(val, adr, refs, out, root, first, published):
    hashes, source, _, cases, texts, truth = load_sources(val, adr, refs)
    paths = [
        (root / "cycle_amounts", "predict_cycle_amounts", CROSS),
        (root / "cross_scores", "grade_cycle_amounts", OLD),
        (out / "fixed_reader_limit", "fixed_reader_limit", LIMIT),
        (out / "symmetric", "grade_symmetric_execution", SYMMETRIC),
        (out / "continued_cross", "grade_continued_roles", LOCK),
    ]
    sources = []
    for d, script, ident in paths:
        if digest(d / "all/done.json") != ident:
            raise ValueError("Changed input archive")
        meta, idx = inputs(d, "all", script)
        if script in ("fixed_reader_limit", "grade_cycle_amounts") and meta[
            "refs"
        ] != digest(refs):
            raise ValueError("Reference drift")
        sources.append((d, idx))
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "plan": digest(PLAN),
        "sources": [h for _, _, h in paths],
        "drawings": hashes,
        "refs": digest(refs),
        "helpers": signature(
            (
                "grade_cycle_options",
                "grade_continued_roles",
                "grade_symmetric_execution",
                "check_role_gains",
                "number_witness",
                "predict_cycle_amounts",
                "predict_cycle_options",
                "paired8_transfer",
                "score_rule_recovery",
                "score_stitch_program",
                "paired_program_peers",
                "draw_port_stream",
                "fixed_reader_limit",
            )
        ),
    }
    path = root / "shape_map"

    def sig(name):
        return [idx[name] for _, idx in sources]

    def one(i, name):
        pred, prior, limits, base, ctrl = [checked(d, f, i) for d, f in sources]
        _, grade, keys = source(i)
        r = truth[i - 1]
        h = sig(name)
        if not (
            cases[i - 1]["design_id"] == r["design_id"]
            and prior["input"][0] == h[0]
            and pred["input"][0] == keys["draw8"]
            and limits["input"][:2]
            == base["input"][:2]
            == [keys["draw8"], keys["grade8"]]
            and limits["input"][3] == h[4]
            and ctrl["input"][0] == h[3]
            and ctrl["unseen"] == base["unseen"] == limits["unseen"]
        ):
            raise ValueError("Rank or provenance mismatch")
        labels = expected(*reference(r))
        nonmodal = any(
            k == "gather" and abs(t - 1.1) > 1e-6 for k, _, t, _ in labels.values()
        )
        return {
            "input": h,
            "unseen": limits["unseen"],
            "nonmodal": nonmodal,
            "scores": evaluate(texts, i, labels, grade, pred, limits, ctrl, base),
        }

    if published:
        record, idx = inputs(path, "all", Path(__file__).stem)
        if record != stamp:
            raise ValueError("Protocol drift")
        rows = []
        for i in range(1, 501):
            row = one(i, f"case_{i:03d}.json")
            saved = checked(path, idx, i)
            if any(saved[k] != v for k, v in row.items()):
                raise ValueError("Verdict drift")
            rows.append(row)
        for k, v in tables(rows).items():
            if (
                render(v) != (path / "all" / k).read_bytes()
                or render(v) != (Path("reports") / k).read_bytes()
            ):
                raise ValueError("Changed table")
        print("Reproduced geometric map verdicts")
        return
    archive(path, stamp, first, one, tables)
    folder = path / ("first" if first else "all")
    for f in sorted(folder.glob("*.csv")):
        print(f.name, digest(f))
    print(digest(folder / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "adr", "refs", "out", "root"):
        p.add_argument(k, type=Path)
    flags = p.add_mutually_exclusive_group()
    flags.add_argument("--first", action="store_true")
    flags.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
