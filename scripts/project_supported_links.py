"""Remove unseen named links in both generated streams and project unchanged requests."""

import argparse
import json
from pathlib import Path

from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from exempt_seams import DRAW, VALID, archive
from fit_stitch_address_table import addresses, load
from plan_conditional_links import private
from predict_stitch_program import digest, record_json
from project_stitch_addresses import ARMS, POLICIES, answers
from project_stitch_addresses import draw as project
from seam_fragments import signature

from sewable.gen.stitch_program import compact

PRED = "9fa557f1a0d11ef2b1471203fd87b3c1720896cf6cf3a38a5cf72ce8f3c6119e"
SPEC = Path("docs/supported-links.md")


def trim(obj, supported, proposal):
    edges = obj["stitches"]
    if len(edges) != len(supported) or not any(supported):
        raise ValueError("Empty or misaligned selection")
    keep = {pair(*x[:2]) for x, on in zip(edges, supported, strict=True) if on}
    if keep != {pair(*x) for x in proposal} or len(keep) != len(proposal):
        raise ValueError("Wrong link set")
    trimmed = obj.copy()
    trimmed["meta"] = {**obj["meta"], "n_stitches": len(keep)}
    for k in ("stitches", "relations"):
        if k in obj:
            trimmed[k] = [x for x, on in zip(obj[k], supported, strict=True) if on]
    return trimmed, keep


def policies(arm):
    return (*POLICIES, "emitted") if arm == "program" else POLICIES


def apply_filter(text, arm, base, candidate, tables):
    if candidate is None:
        if "invalid" not in base:
            raise ValueError("Changed generation failure")
        return None
    obj = json.loads(text)
    proposal = candidate["proposals"]["named"]
    supported = [keys[1] in tables[1] for _, keys, _, _ in addresses(obj)]
    trimmed, keep = trim(obj, supported, proposal)
    if all(supported):
        return None
    new = compact(trimmed)
    change = project(new, arm, tables)
    if "invalid" in change:
        raise ValueError("Deletion changed schema validity")
    for k in policies(arm):
        before = archive(base["variants"], k)["operations"]
        ops = [x for x in before if pair(*x[1:3]) in keep]
        after = change["variants"][k]
        if "owner" in after:
            after = change["variants"][after["owner"]]
        if compact(ops) != compact(after["operations"]) or len(ops) != len(keep):
            raise ValueError("Retained instruction changed")
    return {"text": new, "drawing": change}


def run(root, data, validation, draw, fit, first):
    private(root)
    pred = root / "stitch_candidates"
    out = root / "named8_plans"
    a, af = inputs(pred, "all", "propose_stitch_edits")
    d, df = inputs(draw, "all", "project_stitch_addresses")
    cases, txt, h = answers(data, validation, False)
    tables = load(data, fit, "all")
    if not (
        a["fit"] == d["fit"] == digest(fit / "all/done.json")
        and digest(pred / "all/done.json") == PRED
        and digest(draw / "all/done.json") == a["draw"] == DRAW
        and h == a["valid"] == VALID
    ):
        raise ValueError("Different source")
    out.mkdir(exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "code_name": Path(__file__).name,
            "spec": digest(SPEC),
            "pred": PRED,
            "draw": DRAW,
            "fit": a["fit"],
            "helpers": {
                **a["helpers"],
                **d["helpers"],
                **signature(
                    (
                        "propose_stitch_edits",
                        "solve_local_seam_graph",
                        "score_coupled_images",
                    )
                ),
            },
        },
    )
    stamp = digest(out / "protocol.json")
    if not first:
        _, prev = inputs(out, "first", Path(__file__).stem)
    files = {}
    counts = dict.fromkeys(ARMS, 0)
    for i in range(1, 9 if first else 501):
        name = f"case_{i:03d}.json"
        v = checked(pred, af, i)
        d = checked(draw, df, i)
        if v["input"] != df[name] or cases[i - 1]["design_id"] != d["design"]:
            raise ValueError("Wrong case")
        arms = {}
        for arm in ARMS:
            arms[arm] = apply_filter(
                txt[arm][i - 1], arm, d["drawings"][arm], v["arms"][arm], tables
            )
            counts[arm] += int(arms[arm] is not None)
        # Canonical JSON has arrays for both tuple and list edge references.
        r = {
            "rank": i,
            "source": stamp,
            "input": [af[name], df[name]],
            "arms": json.loads(compact(arms)),
        }
        if not first and i <= 8 and checked(out, prev, i) != r:
            raise ValueError("Changed pilot")
        record_json(out / name, r)
        files[name] = digest(out / name)
        if i % 100 == 0:
            print("projected", i, counts, flush=True)
    if not first and counts != {"program": 164, "geometry": 167}:
        raise ValueError("Changed subset")
    finish(out, "first" if first else "all", files)
    print(counts)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "data", "validation", "draw", "fit"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
