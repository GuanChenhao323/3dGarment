"""Execute the public three-request handoff and verify each cut against its prespecified control."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from edit_matched_cap_intents import read
from edit_saved_sleeve_request import apply, pack, repair
from estimate_cap_fullness_from_surface import native_spec
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from test_archived_fullness_requests import goal
from test_shared_sleeve_reach_families import save
from trace_balanced_sleeve_edits import grade

from sewable.core.pattern import load_garmentcode


def case(c, n, dat, w, control):
    gid = c["gid"]
    folder = dat.joinpath(*gid.split("__"))
    sid = folder.name
    for key, ext in [
        ("spec", "_specification.json"),
        ("design", "_design_params.yaml"),
    ]:
        if digest(folder / (sid + ext)) != c[key]:
            raise ValueError("Different registered source")
    arm = (
        10
        * yaml.safe_load((folder / (sid + "_body_measurements.yaml")).read_text())[
            "body"
        ]["arm_length"]
    )
    papers = {}
    targets = {}
    for h, q in [("plain", 1.0), ("gather", c["truth"])]:
        doc = native_spec(gid, folder, q)
        path = w / (h + ".json")
        path.write_text(json.dumps(doc))
        papers[h] = path
        targets[h, "repair"] = load_garmentcode(doc)
        for e in ("plus10", "half_excess", "double_excess"):
            targets[h, e] = load_garmentcode(native_spec(gid, folder, goal(q, e)))
    for h, source in papers.items():
        msg = pack(source)
        for v, inc in papers.items():
            cut = w / (h + "_" + v + "_repair.json")
            repair(inc, msg, arm, cut)
            kept = int(inc.read_bytes() == cut.read_bytes())
            for e in ("repair", "plus10", "half_excess", "double_excess"):
                out = cut
                if e != "repair":
                    out = w / (h + "_" + v + "_" + e + ".json")
                    apply(cut, e, arm, out)
                g = grade(read(out), targets[h, e])
                m = "fixed_edit_floor" if e == "half_excess" else "floor"
                ref = control[n, h, v, e, m]
                if any(
                    abs(float(ref[k]) - float(value)) > 1.0e-6 for k, value in g.items()
                ):
                    raise ValueError("Frozen arm does not reproduce")
                yield dict(
                    rank=n, history=h, receipt=v, bits=len(msg), kept=kept, stage=e, **g
                )


def run(a):
    reg = a.study / "registration.json"
    cases = read(reg)["cases"]
    with a.scores.open(newline="") as f:
        ref = {
            (int(x["rank"]), x["history"], x["receipt"], x["stage"], x["method"]): x
            for x in csv.DictReader(f)
            if x["method"] in ("floor", "fixed_edit_floor")
        }
    if len(ref) != 32 * len(cases):
        raise ValueError("Missing control")
    a.out.mkdir(parents=True, exist_ok=True)
    p = a.out / "protocol.json"
    record_json(
        p,
        {
            "roster": digest(reg),
            "controls": digest(a.scores),
            "source": digest(Path(__file__)),
            "method": digest(Path(__file__).with_name("edit_saved_sleeve_request.py")),
        },
    )
    sig = digest(p)
    rows = []
    for n, c in enumerate(cases, 1):
        dest = a.out / f"rank{n}.json"
        if not dest.exists():
            with TemporaryDirectory(dir=a.out) as td:
                r = list(case(c, n, a.dataset, Path(td), ref))
            record_json(dest, {"protocol": sig, "rows": r})
        rec = read(dest)
        if rec["protocol"] != sig or len(rec["rows"]) != 16:
            raise ValueError("Incomplete trial")
        rows.extend(rec["rows"])
    save(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dataset", "study", "scores", "out"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
