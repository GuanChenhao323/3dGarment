"""Combine internal and boundary targets without access to any evaluations."""

import argparse
import json
from pathlib import Path

from compare_vertex_transfer import inputs
from draw_port_stream import checked
from form_contact_contours import (
    BUDGET,
    EXEC,
    MODES,
    PLAN,
    PRED,
    displacement,
    draw,
    load,
)
from grade_contact_contours import FORM, verify_content
from paired_program_peers import archive
from predict_stitch_program import digest
from probe_internal_contacts import form
from score_stitch_program import parse_output
from seam_fragments import signature
from trace_paired_policy_disagreement import operations

from sewable.gen.stitch_program import compact

SPEC = Path("docs/contact-combined.md")


def construct(entry, item, b, table):
    text = entry["text"]
    p, mixed, _ = parse_output(text, "program")
    new = set(entry["new"])
    original = compact(json.loads(text))
    cache = {
        original: "free",
        **{r["text"]: "prior_" + k for k, r in b["results"].items()},
    }
    requests = {m: operations(item, m) for m in (*MODES, "procedure")}
    if mixed != requests["emitted"]:
        raise ValueError("Program drift")
    owners = {}
    results = {}
    for m in MODES:
        base = b["owners"][m]
        old = original if base == "free" else b["results"][base]["text"]
        if form(text, p, new, requests[m], "crossing") != old:
            raise ValueError("Crossing replay")
        raw = form(text, p, new, requests[m], "both")
        verify_content(text, raw, new)
        owners[m] = cache.setdefault(raw, m)
        if owners[m] != m:
            continue
        result = draw(raw, "program", table)
        motion = None
        if "invalid" not in result:
            q, _, _ = parse_output(raw, "program")
            motion = displacement(p, q)
            if motion > BUDGET + 1e-7:
                raise ValueError("Movement")
            for k, ops in requests.items():
                r = result["variants"][k]
                v = result["variants"][r.get("owner", k)]
                if compact(v.get("operations")) != compact(ops):
                    raise ValueError("Changed requests")
        results[m] = {"text": raw, "draw": result, "motion": motion}
    return {"owners": owners, "results": results}


def run(data, fit, root, first):
    paths = [
        (root / "contact_swap", "plan_contact_swap", PRED),
        (root / "contact_execute", "execute_contact_swap", EXEC),
        (root / "contact_contours", "form_contact_contours", FORM),
    ]
    files = []
    helpers = {}
    for path, code, h in paths:
        meta, f = inputs(path, "all", code)
        if (
            digest(path / "all/done.json") != h
            or (h == PRED and digest(fit / "all/done.json") != meta["lookup"])
            or (h == FORM and meta["plan"] != digest(PLAN))
        ):
            raise ValueError("Stale construction")
        helpers.update(meta["helpers"])
        files.append(f)
    table = load(data, fit, "all")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": digest(SPEC),
        "sources": [h for _, _, h in paths],
        "helpers": {
            **helpers,
            **signature(
                tuple(c for _, c, _ in paths)
                + (
                    "probe_internal_contacts",
                    "grade_contact_contours",
                    "fit_stitch_address_table",
                )
            ),
        },
    }

    def evaluate(i, name):
        a, e, b = [
            checked(path, f, i) for (path, _, _), f in zip(paths, files, strict=True)
        ]
        sig = [f[name] for f in files]
        if b["input"] != sig[:2] or e["input"] != sig[0]:
            raise ValueError("Different cases")
        x = a["hosts"]["program"]
        k = x["choices"]["free"]
        body = (
            construct(x["edits"][k], e["draws"][e["owners"]["free"]], b, table)
            if k != "host"
            else {"owners": dict.fromkeys(MODES, "free"), "results": {}}
        )
        return {"input": sig, **body}

    rows = archive(root / "combined_contacts", stamp, first, evaluate)
    print("New solves", sum(len(r["results"]) for r in rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "fit", "root"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
