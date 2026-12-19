"""Check source patterns and their placements in exactly the same XPBD environment."""

import argparse
import json
from pathlib import Path

from audit_assembly_height import bottom, heights
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from discordant_assembly import prepare, trial
from discordant_seams import SOURCE
from paired8_transfer import load_sources, reference
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature

from sewable.gen.stitch_program import compact
from sewable.pipeline.body import procedural_body

PLAN = Path("docs/discordant-references.md")
HEIGHT = "381b7edce97ba857b7641632a344f09fb385ac5896ebbd740fd2905e5e8a644f"


def tables(rows):
    results = []
    for tag, g in (
        ("all", rows),
        ("additional", [r for r in rows if not r["previous"]]),
        ("previous", [r for r in rows if r["previous"]]),
    ):
        done = [r for r in g if r["state"]]
        metrics = [r["state"] for r in done]
        for stage in ("f40", "final"):
            flags = [r["source"][stage] for r in done]
            results.append(
                {
                    "cohort": tag,
                    "stage": stage,
                    "n": len(g),
                    "completed": len(done),
                    "converged_final": sum(v["converged"] for v in metrics),
                    "clear_final": sum(v["f239_remote"] == 0 for v in metrics),
                    "converged_clear_final": sum(
                        v["converged"] and v["f239_remote"] == 0 for v in metrics
                    ),
                    "generated_whole": sum(r["generated"][stage] == "whole" for r in g),
                    "source_whole": flags.count("whole"),
                    "source_partial": flags.count("partial"),
                    "source_neither": flags.count("neither"),
                    "shared_whole": sum(
                        r["generated"][stage] == r["source"][stage] == "whole"
                        for r in done
                    ),
                    "same": sum(
                        r["generated"][stage] == r["source"][stage] for r in done
                    ),
                }
            )
    return {"discordant_references.csv": results}


def run(val, adr, refs, root, first, published):
    meta, cfg, _ = prepare(val, adr, refs, root)
    path = root / "assembly_height"
    origin, idx = inputs(path, "all", "audit_assembly_height")
    if (
        digest(path / "all/done.json") != HEIGHT
        or any(digest(path / name) != h for name, h in idx.items())
        or origin["source"] != SOURCE
        or digest(root / "discordant_assembly/all/done.json") != SOURCE
    ):
        raise ValueError("Study drift")
    data = read(path / "results.json")
    if sorted(v["rank"] for v in data) != [i for i, k in meta["selected"]] or [
        v["rank"] for v in data if v["previous"]
    ] != [meta["example"]]:
        raise ValueError("Selection drift")
    truth = load_sources(val, adr, refs)[-1]
    body = procedural_body()
    floor = bottom(body)
    if floor != origin["floor_mm"]:
        raise ValueError("Body mismatch")
    out = root / "discordant_references"
    out.mkdir(exist_ok=True)
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "study": meta,
        "plan": digest(PLAN),
        "height": HEIGHT,
        "helpers": signature(
            (
                "audit_assembly_height",
                "discordant_assembly",
                "paired8_transfer",
                "trace_generated_assembly",
                "check_gain_assembly",
            )
        ),
    }
    if first:
        record_json(out / "protocol.json", stamp)
    else:
        prev, files = inputs(out, "all" if published else "first", Path(__file__).stem)
        if prev != stamp or any(digest(out / k) != v for k, v in files.items()):
            raise ValueError("Prior records changed")
    rows = []
    files = {}
    for j, v in enumerate(data[:1] if first else data):
        i = v["rank"]
        if any(v["verified"][k] != v["unverified"][k] for k in ("f40", "final")):
            raise ValueError("Projection outcomes differ")
        obj = reference(truth[i - 1])[0]
        key = f"source_{j:02d}"
        old = v["previous"]
        folder = root / "paired8_assembly/reference" if old else out / key
        checks, state = trial(folder, obj, body, cfg, published or old)
        if not old:
            files.update({key + "/" + k: h for k, h in checks.items()})
        rows.append(
            {
                "rank": i,
                "previous": old,
                "generated": v["verified"],
                "state": state,
                "source": heights(folder, obj, floor, state) if state else None,
            }
        )
        print(j + 1, "checked" if state else "incomplete", flush=True)
    rows = json.loads(compact(rows))
    path = out / ("pilot.json" if first else "results.json")
    if not first and rows[:1] != read(out / "pilot.json"):
        raise ValueError("Pilot drift")
    extra = {} if first else tables(rows)
    if published:
        if read(path) != rows:
            raise ValueError("Failed replay")
    else:
        record_json(path, rows)
        finish(
            out, "first" if first else "all", {**files, path.name: digest(path)}, extra
        )
    for k, values in extra.items():
        f = out / "all" / k
        if (
            f.read_bytes() != render(values)
            or published
            and f.read_bytes() != Path("reports", k).read_bytes()
        ):
            raise ValueError("Wrong table")
        print(k, digest(f))
    print(digest(out / ("first" if first else "all") / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "adr", "refs", "root"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    for opt in ("first", "published"):
        g.add_argument("--" + opt, action="store_true")
    run(**vars(p.parse_args()))
