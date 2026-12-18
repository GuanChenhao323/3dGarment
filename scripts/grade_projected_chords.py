"""Verify locked drawings against the independent reference and retain every rank."""

import argparse
import json
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from drawing_context_identity import GRADE
from grade_panel_chord_transfer import CONTEXT
from grade_redraw import FAIL, METRICS, assess, cohort, reference, structure
from panel_chord_transfer import FILES, METHODS, retrieve
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from project_panel_chords import CANDIDATES, PLAN
from projected_chord_tables import tables
from seam_fragments import signature

from sewable.gen.stitch_program import compact

SOURCES = {
    **FILES,
    "single_draft_grade": "grade_single_draft",
    "drawing_context_identity": "drawing_context_identity",
    "project_panel_chords": "project_panel_chords",
}
PROJECTION = "e1dc115d2d6d76e8df59202f2534e0be7ecaa57bec5e4aa04d3480a2f729fd17"


def grade(i, data, sig, ref):
    *items, g, c, r = data
    s = sig["single_draft_projection"]
    if not (
        items[0]["design"] == ref["design_id"]
        and r["input"] == {k: sig[k] for k in FILES}
        and g["input"]["single_draft_projection"] == s
        and c["input"] == [s, sig["single_draft_grade"]]
        and set(r["owners"]) == set(METHODS)
    ):
        raise ValueError("Changed proposal inputs")
    original = retrieve(items, sig)
    base = g["scores"]["program"]
    scores = {
        "original": {
            k: base[k] for k in (*METRICS, *FAIL, "incidence", "incidence_verified")
        }
    }
    proofs = {"original": {"owner": "program"}}
    top = g["topology"]["program"]
    if i in PILOT or r["entries"]:
        target = structure(json.loads(ref["geometry_text"]))
        truth = reference(ref)
        if (
            i in PILOT
            and assess(original, ref, truth, target, top)["scores"]
            != scores["original"]
        ):
            raise ValueError("Original pilot changed")
    for k in METHODS[1:]:
        owner = r["owners"][k]
        if owner != k:
            if r["motion"][owner] != r["motion"][k]:
                raise ValueError("Changed duplicate")
            scores[k] = scores[owner]
            proofs[k] = {"owner": owner}
        else:
            entry = r["entries"][k]
            if compact(entry["rules"]) != compact(original["rules"]):
                raise ValueError("Changed instructions")
            ans = assess(entry, ref, truth, target, top)
            scores[k] = ans["scores"]
            proofs[k] = ans["proof"]
    ctx = c["results"]["program"]
    tags = list(ctx["tags"])
    if ctx["stage"] == "identical":
        tags.append("identical")
        if not base["complete"]:
            tags.append("identical_miss")
    if "graph_gain" in tags and not base["complete"]:
        tags.append("gain_miss")
    if r["entries"]:
        tags.append("exposed")
    return {
        "group": g["group"],
        "tags": tags,
        "scores": scores,
        "proof": proofs,
        "motion": r["motion"],
    }


def run(root, paired, refs, first, published):
    private(root)
    src = {k: inputs(root / k, "all", s) for k, s in SOURCES.items()}
    h = {k: digest(root / k / "all/done.json") for k in src}
    a = src["project_panel_chords"][0]
    if not (
        h["project_panel_chords"] == PROJECTION
        and h["single_draft_grade"] == GRADE
        and h["drawing_context_identity"] == CONTEXT
        and a["plan"] == digest(PLAN)
        and a["candidates"] == CANDIDATES
        and all(a["sources"][k] == h[k] for k in FILES)
        and src["drawing_context_identity"][0]["paired"]
        == digest(paired / "paired.json")
        and read(paired / "paired.json")["val"]["source_sha256"] == digest(refs)
    ):
        raise ValueError("Changed archive")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "sources": h,
        "plan": a["plan"],
        "refs": digest(refs),
        "helpers": {
            **a["helpers"],
            **src["single_draft_grade"][0]["helpers"],
            **signature(
                (
                    *SOURCES.values(),
                    "grade_panel_chord_transfer",
                    "projected_chord_tables",
                    "grade_redraw",
                    "grade_cone",
                    "cluster_plan_rules",
                    "summarize_visual_mates",
                )
            ),
        },
    }
    out = root / "projected_chord_grade"
    if published:
        prev, idx = inputs(out, "all", Path(__file__).stem)
        t = tables([checked(out, idx, i) for i in range(1, 501)])
        if prev != stamp or any(
            render(v) != p.read_bytes()
            for k, v in t.items()
            for p in (out / "all" / k, Path("reports") / k)
        ):
            raise ValueError("Different results")
        print("Verified projected chords")
        return
    truth = cohort(paired, refs)
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", stamp)
    protocol = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", Path(__file__).stem)[1]
    saved = {}
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        sig = {k: f[name] for k, (_, f) in src.items()}
        data = [checked(root / k, f, i) for k, (_, f) in src.items()]
        row = json.loads(
            compact(
                {
                    "rank": i,
                    "source": protocol,
                    "input": sig,
                    **grade(i, data, sig, truth[i - 1]),
                }
            )
        )
        if pilot and i in PILOT and row != checked(out, pilot, i):
            raise ValueError("Changed pilot")
        record_json(out / name, row)
        rows.append(row)
        saved[name] = digest(out / name)
        if i % 25 == 0 or first:
            print("graded", i, flush=True)
    finish(out, "first" if first else "all", saved, {} if first else tables(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
