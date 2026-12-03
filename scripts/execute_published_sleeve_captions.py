"""Route independent source-caption decisions through the frozen repair and edit engine."""

import argparse
import csv
from pathlib import Path

from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import native_spec
from execute_published_sleeve_photo_decisions import execute
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from test_published_sleeves_frozen_v2 import roster
from test_shared_sleeve_reach_families import save

from sewable.core.pattern import load_garmentcode

FIELDS = ("selected", "supported", "input_pass", "repair", "edit", "joint")


def reads(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def run(a):
    decisions = a.out / "decisions.csv"
    captions = {
        (int(r["rank"]), r["history"]): r
        for r in reads(decisions)
        if r["group"] == "test"
    }
    frozen = read(a.frozen / "protocol.json")
    assert frozen["source"] == digest(a.study / "registration.json")
    protocol = read(a.previous / "protocol.json")
    assert protocol["paper"] == digest(a.frozen / "protocol.json")
    papers = {
        (r["rank"], r["history"], r["condition"]): r for r in frozen["cases"].values()
    }
    prev = {
        (int(r["rank"]), r["history"], r["condition"], r["method"]): r
        for r in reads(a.previous / "scores41.csv")
    }
    record_json(
        a.out / "execution.json",
        {
            "decisions": digest(decisions),
            "previous": digest(a.previous / "scores41.csv"),
            "paper": protocol["paper"],
            "code": digest(Path(__file__)),
        },
    )
    result = []
    for n, h, c, _ in roster(a):
        if n > a.ranks:
            continue
        caption = captions[n, h]
        matched = caption["reason"] == "unique"
        folder = a.dataset.joinpath(*c["gid"].split("__"))
        source = folder / (folder.name + "_specification.json")
        assert digest(source) == c["spec"]
        ref = target = arm = None
        for cond in ("intact", "substituted"):
            k = (n, h, cond)
            inc = Path(papers[k]["receipt"])
            assert digest(inc) == papers[k]["paper_digest"]
            ruler = prev[k + ("received_ruler",)]
            choices = {}
            for name in ("photo", "permuted_photo", "bit_received_ratio"):
                r = prev[k + (name,)]
                key = int(r["selected"])
                x = {f: int(r[f]) for f in FIELDS}
                if key in choices and choices[key] != x:
                    raise ValueError("Inconsistent prior class-conditioned execution")
                choices[key] = x
            calls = {
                m: (int(float(caption[m]) > 0) if matched else None)
                for m in (
                    "description",
                    "keywords",
                    "description_shuffle",
                    "keywords_shuffle",
                )
            }
            calls["cue"] = int(caption["cue"]) if matched else None
            calls["cue_ruler"] = 1 if matched and int(caption["cue"]) else None
            if {v for v in calls.values() if v is not None} - choices.keys():
                if ref is None:
                    ref = load_garmentcode(read(source))
                    target = (
                        load_garmentcode(
                            native_spec(c["gid"], folder, min(1.2, c["truth"] + 0.05))
                        )
                        if h == "gather"
                        else ref
                    )
                    arm = (
                        10
                        * load_yaml(folder / (folder.name + "_body_measurements.yaml"))[
                            "body"
                        ]["arm_length"]
                    )
                for r in execute(
                    inc, source, arm, ref, target, a.out, h == "gather", True, False
                ):
                    if r["method"] not in ("photo", "permuted_photo"):
                        continue
                    x = {f: int(r[f]) for f in FIELDS}
                    key = x["selected"]
                    if key in choices and choices[key] != x:
                        raise ValueError("Replay differs from the prior experiment")
                    choices[key] = x
            methods = {
                m: (choices[v] if v is not None else ruler) for m, v in calls.items()
            }
            for control in (
                "photo",
                "bit_received_ratio",
                "received_ruler",
                "archived_class",
            ):
                methods[control] = prev[k + (control,)]
            for m, r in methods.items():
                result.append(
                    dict(
                        rank=n,
                        history=h,
                        condition=cond,
                        method=m,
                        matched=int(matched),
                        **{f: int(r[f]) for f in FIELDS},
                    )
                )
    assert len(result) == 40 * a.ranks
    save(a.out / f"cad{a.ranks}.csv", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("dataset", "study", "frozen", "previous", "out"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--ranks", type=int, choices=(1, 41), default=41)
    run(parser.parse_args())
