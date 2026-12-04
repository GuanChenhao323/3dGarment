"""Test an archived right-front underarm length on localized damage to published plain sleeves."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from adaptive_sleeve_handoff import arcs, width
from edit_matched_cap_intents import read
from edit_received_sleeve_fullness import edit_file
from edit_saved_sleeve_request import repair
from estimate_cap_fullness_from_surface import native_spec
from localize_sleeve_damage import digest
from register_paired_sleeve_bodies import load_yaml
from resolve_plain_sleeve_reach import right_front
from semantic_sleeve_edit import emphasize
from test_archived_sleeve_reach import evidence
from test_paired_release_grading import score
from test_published_sleeves_frozen_v2 import roster
from test_shared_sleeve_reach_families import save
from test_source_relative_sleeve_substitution import relative

from sewable.core.pattern import load_garmentcode


def table(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def run(a):
    protocol = read(a.frozen / "protocol.json")
    if protocol["source"] != digest(a.study / "registration.json"):
        raise ValueError("Changed enrollment")
    mapping = {
        x["rank"]: x
        for x in protocol["cases"].values()
        if x["history"] == "plain" and x["condition"] == "substituted"
    }
    model = {
        int(x["rank"]): x
        for x in table(a.frozen / "ease_scores.csv")
        if x["history"] == "plain"
        and x["condition"] == "intact"
        and x["method"] == "model_upper"
    }
    reference = {
        (int(x["rank"]), x["stage"]): x
        for x in table(a.local_grades)
        if x["history"] == "plain" and x["variant"] == "source_model"
    }
    rows = []
    for n, h, c, _ in roster(a):
        if h != "plain":
            continue
        f = a.dataset.joinpath(*c["gid"].split("__"))
        sp = f / (f.name + "_specification.json")
        donor = Path(mapping[n]["receipt"])
        if (
            digest(sp) != c["spec"]
            or digest(donor) != mapping[n]["paper_digest"]
            or digest(f / (f.name + "_design_params.yaml")) != c["design"]
        ):
            raise ValueError("Mismatched source or donor")
        arm = (
            10
            * load_yaml(f / (f.name + "_body_measurements.yaml"))["body"]["arm_length"]
        )
        src = read(sp)
        target = load_garmentcode(src)
        local = relative(src, native_spec(c["gid"], f, None), read(donor))
        msg = model[n]["emitted_symbol"]
        prior = {k: reference[n, k] for k in ("repair", "edit")}
        measure = lo = hi = None
        with TemporaryDirectory(dir=a.output.parent) as td:
            w = Path(td)
            inc = w / "incoming.json"
            active = False
            if (
                local is not None
                and msg
                and model[n]["selected"] == "0"
                and int(msg, 2) == 0
                and len(msg) == width(arcs(load_garmentcode(local)))
            ):
                inc.write_text(json.dumps(local))
                cut = w / "base.json"
                result = repair(inc, msg, arm, cut, consistent=False)
                ed = w / "base_edit.json"
                emphasize(cut, arm, ed, False)
                for k, p in (("repair", cut), ("edit", ed)):
                    if score(read(p), target)["full"] != int(prior[k]["full"]):
                        raise ValueError("Different localized baseline")
                active = bool(result["floor"])
                if active:
                    dim = right_front(target, arm)
                    measure = dim[0] if dim is not None else None
                    details = edit_file(
                        inc,
                        w / "estimate.json",
                        arm,
                        1.0,
                        absolute=True,
                        program_bounds=True,
                    )
                    lo, hi = details["right_sleeve_f"]["interval_mm"]
            for name in ("default", "floor_bit", "residue3", "rounded_mm"):
                bounds = None
                bits = 0
                if active and name != "default":
                    bounds, bits, _ = evidence(name, measure, lo, hi)
                r, e = (int(prior[k]["full"]) for k in ("repair", "edit"))
                delta = prior["repair"]["sleeve_mm"] or None
                if bounds is not None:
                    cut = w / (name + ".json")
                    ed = w / (name + "_edit.json")
                    edit_file(
                        inc,
                        cut,
                        arm,
                        1.0,
                        absolute=True,
                        program_bounds=True,
                        plain_reach_range_mm=bounds,
                        project_evidence=True,
                    )
                    emphasize(cut, arm, ed, False)
                    q = score(read(cut), target)
                    r, e = q["full"], score(read(ed), target)["full"]
                    delta = q["sleeve_mm"]
                rows.append(
                    {
                        "rank": n,
                        "method": name,
                        "available": int(local is not None),
                        "source_selection": model[n]["selected"],
                        "eligible": int(active),
                        "source_reach_mm": measure,
                        "lo_mm": lo,
                        "hi_mm": hi,
                        "bits": bits,
                        "applied": int(bounds is not None),
                        "repair": r,
                        "edit": e,
                        "joint": r * e,
                        "sleeve_mm": delta,
                    }
                )
    with TemporaryDirectory(dir=a.output.parent) as td:
        p = Path(td) / "scores.csv"
        save(p, rows)
        p.replace(a.output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dataset", "study", "frozen", "local_grades", "output"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
