"""Grade a recovered sleeve to its real paired release with and without source-edition geometry."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from archived_sleeve_ratio import joins
from edit_matched_cap_intents import read
from edit_saved_sleeve_request import pack, repair
from estimate_cap_fullness_from_surface import native_spec
from export_repair_spec import native_edges
from fit_whole_sleeve_opening import opening
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from probe_program_cap_ambiguity import canonical
from register_paired_sleeve_bodies import load_yaml
from test_shared_sleeve_reach_families import save
from trace_archived_sleeve_continuation import grade
from transfer_archived_sleeve_cells import ratio

from sewable.core.pattern import load_garmentcode


def same_panel(a, b):
    return np.array_equal(a.endpoints, b.endpoints) and [e.kind for e in a.edges] == [
        e.kind for e in b.edges
    ]


def comparable(a, b):
    def pairs(p):
        return {frozenset((s.a, s.b)) for s in p.stitches}

    return (
        a.panels.keys() == b.panels.keys()
        and pairs(a) == pairs(b)
        and len(a.stitches) == len(b.stitches)
        and all(same_panel(a.panels[k], b.panels[k]) for k in a.panels)
    )


def score(doc, target):
    empty = {
        "sleeve_mm": None,
        "other_mm": None,
        "sleeve_ok": 0,
        "other_ok": 0,
        "cap_mm": None,
        "lost": None,
        "full": 0,
    }
    if doc is None:
        return dict(status="unavailable", **empty)
    if not comparable(load_garmentcode(doc), target):
        return dict(status="different_topology", **empty)
    return dict(status="scored", **grade(doc, target))


def transfer(source, from_native, to_native):
    src, orig, dest = (load_garmentcode(x) for x in (source, from_native, to_native))
    cap = {s[0] for s, t in joins(orig)[1].values()}
    if len(cap) != 4 or not all(k in p.panels for k in cap for p in (src, dest)):
        return None
    for name in sorted(cap):
        a, b, c = (p.panels[name] for p in (src, orig, dest))
        if not same_panel(a, b) or not same_panel(b, c):
            return None
        c.vertices[:] += a.vertices - b.vertices
        for x, y, z in zip(a.edges, b.edges, c.edges, strict=True):
            if z.kind == "arc":
                return None
            for i in range(1, len(z.pts) - 1):
                z.pts[i] = z.pts[i] + x.pts[i] - y.pts[i]
        c.sync_edges()
    return native_edges(to_native, dest)[0]


def reaches(pat, arm):
    caps = joins(pat)[1]
    torso = {t[0] for _, t in caps.values()}
    measured = {}
    for name in sorted({s[0] for s, _ in caps.values()}):
        fit = opening(pat, name, torso, arm)
        if fit is not None:
            dx = abs(pat.panels[name].vertices[fit["near"], 0] - fit["hem_x"])
            measured[name] = (fit, float(dx))
    return measured


def shift_reach(reference, base, target, from_arm, to_arm):
    source, orig, dest = (load_garmentcode(x) for x in (reference, base, target))
    a, b, c = reaches(source, from_arm), reaches(orig, from_arm), reaches(dest, to_arm)
    used = 0
    for name in sorted(a.keys() & b.keys() & c.keys()):
        fit, reach = c[name]
        delta = fit["sign"] * (max(50.0, reach + a[name][1] - b[name][1]) - reach)
        if abs(delta) < 1.0e-9:
            continue
        panel = dest.panels[name]
        panel.vertices[fit["vertices"] + fit["ledge"], 0] += delta
        for i in fit["edges"]:
            for j in range(1, len(panel.edges[i].pts) - 1):
                panel.edges[i].pts[j][0] += delta
        panel.sync_edges()
        used += 1
    return (native_edges(target, dest)[0] if used else target), used


def case(n, c, p, dat, w, anchors):
    gid = c["gid"]
    gid_b = p["gid"]
    a, b = (dat.joinpath(*s.split("__")) for s in (gid, gid_b))
    sid = a.name
    if (
        b.name != sid
        or a.parent.name != "default_body"
        or b.parent.name != "random_body"
        or a.parent.parent != b.parent.parent
    ):
        raise ValueError("Mismatched body or design")
    spec = sid + "_specification.json"
    design = sid + "_design_params.yaml"
    body = sid + "_body_measurements.yaml"
    for path, record in [(a, c), (b, p)]:
        if (
            digest(path / spec) != record["spec"]
            or digest(path / design) != record["design"]
        ):
            raise ValueError("Registered release changed")
    if load_yaml(a / design) != load_yaml(b / design):
        raise ValueError("Program controls changed")
    released = read(a / spec)
    damaged = native_spec(gid, a, 1.0)
    inc = w / "receipt.json"
    inc.write_text(json.dumps(damaged))
    recovered = w / "recovered.json"
    msg = None
    try:
        msg = pack(a / spec)
        repair(inc, msg, 10 * load_yaml(a / body)["body"]["arm_length"], recovered)
    except ValueError as exc:
        if "cannot be represented" not in str(exc) and "Message length" not in str(exc):
            raise
    cuts = {
        "equalized": damaged,
        "code": read(recovered) if recovered.exists() else None,
        "intact": released,
        "author": released,
    }
    truth = load_garmentcode(released)
    arms = [10 * load_yaml(path / body)["body"]["arm_length"] for path in (a, b)]
    forecasts = {}
    native = {}
    for m, doc in cuts.items():
        q = (
            None
            if doc is None
            else (
                c["truth"] if m == "author" else ratio(canonical(load_garmentcode(doc)))
            )
        )
        if q is not None and q not in native:
            native[q] = native_spec(gid, a, q), native_spec(gid_b, b, q)
        one = score(doc, truth)
        shapes = [("unchanged", doc), ("redraft", None), ("displacement", None)]
        if doc is not None:
            oa, ob = native[q]
            shapes[1:] = [("redraft", ob), ("displacement", transfer(doc, oa, ob))]
        counts = {}
        if anchors:
            fallback = reach = None
            if doc is not None:
                fallback = shapes[-1][1] if shapes[-1][1] is not None else ob
                reach, counts["source_reach"] = shift_reach(doc, oa, ob, *arms)
            shapes.extend(
                [("displacement_fallback", fallback), ("source_reach", reach)]
            )
        forecasts[m] = q, one, shapes, counts
    # The destination release is opened for measurement only after every candidate has been built.
    target_doc = read(b / spec)
    target = load_garmentcode(target_doc)
    for m, (q, first, shapes, counts) in forecasts.items():
        if anchors:
            upper = None
            if q is not None:
                ob = native[q][1]
                upper, counts["target_reach_diagnostic"] = shift_reach(
                    target_doc, ob, ob, arms[1], arms[1]
                )
            shapes.append(("target_reach_diagnostic", upper))
        for rule, doc in shapes:
            grade_b = score(doc, target)
            yield dict(
                rank=n,
                source=m,
                rule=rule,
                source_bits=(len(msg) if msg else 0) if m == "code" else None,
                estimated_q=q,
                author_q=c["truth"],
                changed_reach_panels=counts.get(rule),
                source_status=first["status"],
                source_pass=first["full"],
                **grade_b,
                joint=int(grade_b["full"] and first["full"]),
            )


def run(a):
    src = a.study / "registration.json"
    pair = a.paired / "registration.json"
    orig = read(src)
    paired = read(pair)
    if paired["parent"] != digest(src) or len(orig["cases"]) != len(paired["cases"]):
        raise ValueError("Wrong paired registry")
    a.out.mkdir(exist_ok=True, parents=True)
    proto = a.out / "protocol.json"
    record_json(
        proto,
        {
            "anchors": a.anchors,
            "source": digest(src),
            "paired": digest(pair),
            "script": digest(Path(__file__)),
            "executor": digest(
                Path(__file__).with_name("edit_saved_sleeve_request.py")
            ),
            "primary": "passed on source and actual target body, all registered designs",
        },
    )
    sig = digest(proto)
    rows = []
    for n, (c, p) in enumerate(zip(orig["cases"], paired["cases"], strict=True), 1):
        if c["ordinal"] != p["ordinal"] or c["truth"] != p["truth"]:
            raise ValueError("Pair order changed")
        out = a.out / f"rank{n}.json"
        if not out.exists():
            with TemporaryDirectory(dir=a.out) as td:
                r = list(case(n, c, p, a.dataset, Path(td), a.anchors))
            record_json(out, {"protocol": sig, "rows": r})
        rec = read(out)
        if rec["protocol"] != sig or len(rec["rows"]) != (24 if a.anchors else 12):
            raise ValueError("Incomplete comparison")
        rows.extend(rec["rows"])
    save(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dataset", "study", "paired", "out"):
        p.add_argument(k, type=Path)
    p.add_argument(
        "--anchors",
        action="store_true",
        help="Transfer underarm-to-cuff discrepancies and score a target-measurement diagnostic",
    )
    run(p.parse_args())
