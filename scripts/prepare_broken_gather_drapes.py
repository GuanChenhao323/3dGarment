"""Export feasible paired edits of truly broken gathers and independent clean reference edits."""

import argparse
import json
from pathlib import Path

from condition_gather_edit import dimension
from evaluate_contextual_seam_lengths import selected_rows
from export_repair_spec import native_edges
from measure_secondary_gather_edit import applied, decode
from native_stitch_indices import load_indexed_native
from prepare_recovered_drapes import record_json
from trace_broken_gather_chain import evaluate


def run(a):
    cases = json.loads(a.selection.read_text())
    ids = {r["id"] for r in cases}
    clean, noisy, gen, panel = (
        selected_rows(p, None, ids) for p in (a.clean, a.damaged, a.generator, a.panel)
    )
    if len(ids) != 24 or len(cases) != 24:
        raise ValueError("Expected the complete registered 24-garment chain")
    results, selected = [], []
    a.out.mkdir(exist_ok=True, parents=True)
    for case in cases:
        gid = case["id"]
        if clean[gid]["messages"][-1] != noisy[gid]["messages"][-1] or clean[gid][
            "meta"
        ].get("vocab") != noisy[gid]["meta"].get("vocab"):
            raise ValueError("Mismatched clean twin")
        truth = clean[gid]["messages"][-1]["content"][0]["text"]
        short, long = tuple(case["short"]), tuple(case["long"])
        controls = {}
        results.append({"id": gid, "arms": controls})
        drafts = {}
        for name, rows in (("generator", gen), ("panel", panel)):
            edits = {}
            try:
                row = evaluate(
                    noisy[gid],
                    case,
                    rows[gid]["text"],
                    truth,
                    target_only=a.target_only,
                    patterns=edits,
                )
            except (
                KeyError,
                TypeError,
                IndexError,
                ValueError,
                ArithmeticError,
                RuntimeError,
            ) as exc:
                controls[name] = {"repair": False, "edits": [], "failure": repr(exc)}
                continue
            controls[name] = {
                "repair": row["repair_accepted"],
                "edits": [
                    e["accepted"] and abs(e["short_mm"] - e["requested_mm"]) <= 0.1
                    for e in row["edit"].values()
                ],
                "joint": row["joint"],
            }
            for d, p in edits.items():
                drafts[name, d] = p
        if not all(c["repair"] and all(c["edits"]) for c in controls.values()):
            continue
        raw, _ = decode(truth, noisy[gid]["geometry_text"])
        p, oracle = decode(truth, clean[gid]["geometry_text"])
        initial = raw.edge(short).length()
        controls["reference"] = []
        for delta in (0, 5):
            request = dimension("observed_short_dimension", short, initial + delta)
            q, info = applied(p, oracle, oracle, request, None)
            controls["reference"].append(
                bool(
                    info["accepted"]
                    and abs(q.edge(short).length() - initial - delta) <= 0.1
                )
            )
            drafts["reference", delta] = q
        if not all(controls["reference"]) or len(selected) >= a.limit:
            continue
        stable = gid.split(":")[0]
        batch, body, sid = stable.split("__")
        spec = sid + "_specification.json"
        native = json.loads((a.dataset / batch / body / sid / spec).read_text())
        _, indexed = load_indexed_native(native)
        (stitch,) = [i for i, s in indexed.items() if {s.a, s.b} == {short, long}]
        for (method, delta), pattern in drafts.items():
            document, err = native_edges(native, pattern)
            out = a.out / sid / f"{method}_{delta}"
            out.mkdir(exist_ok=True, parents=True)
            record_json(out / spec, document)
            record_json(
                out / "export.json",
                {
                    "id": stable,
                    "method": method,
                    "delta_mm": delta,
                    "stitch": stitch,
                    "short": list(short),
                    "long": list(long),
                    "input_short_mm": initial,
                    "roundtrip_max_mm": err,
                },
            )
        selected.append(stable)
    record_json(
        a.out / "screen.json",
        {
            "source_cases": len(cases),
            "target_only": a.target_only,
            "limit": a.limit,
            "rows": results,
            "selected": selected,
        },
    )
    ids_file = a.out / "ids.txt"
    content = "".join(g + "\n" for g in selected)
    if ids_file.exists() and ids_file.read_text() != content:
        raise ValueError("Eligibility changed")
    if not ids_file.exists():
        ids_file.write_text(content)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("selection", "clean", "damaged", "generator", "panel", "dataset", "out"):
        p.add_argument("--" + k, required=True, type=Path)
    p.add_argument("--target-only", action="store_true")
    p.add_argument("--limit", type=int, default=3)
    run(p.parse_args())
