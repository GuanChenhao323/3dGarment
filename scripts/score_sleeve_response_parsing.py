"""Measure the effect of recovering already-emitted sleeve relations from partial model responses."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from adaptive_sleeve_handoff import arcs, width
from edit_matched_cap_intents import read
from edit_saved_sleeve_request import repair
from estimate_cap_fullness_from_surface import native_spec
from grade_frozen_sleeve_profiles import decode, predictor
from localize_sleeve_damage import digest
from register_paired_sleeve_bodies import load_yaml
from semantic_sleeve_edit import emphasize
from test_published_sleeves_frozen_v2 import interpreted_messages, roster
from test_selective_sleeve_edit import score_cut
from test_shared_sleeve_reach_families import save

from sewable.core.pattern import load_garmentcode
from sewable.gen.schema import parse_json_tolerant


def table(path, method):
    with path.open() as f:
        return {
            (int(r["rank"]), r["history"], r["condition"]): r
            for r in csv.DictReader(f)
            if r["method"] == method
        }


def token(text, roles, size):
    names, interval = decode(
        text, roles, [roles[h]["torso_mm"] for h in ("f", "b")], 1.2
    )
    # The first policy takes only the model operators and the bit width.
    _, flag, msg = interpreted_messages(names, interval, None, False, size)[0]
    return flag, msg


def run(a):
    proto = read(a.out / "protocol.json")
    if proto["source"] != digest(a.study / "registration.json") or proto[
        "records"
    ] != digest(a.out / "queries.jsonl"):
        raise ValueError("Changed registered inputs")
    raw = predictor(a, proto)
    later = table(a.out / "ease_scores.csv", "model_upper")
    archive = table(a.out / "source_model_archive.csv", "archive_model")
    methods = {}
    for key, text in raw.items():
        result, _ = parse_json_tolerant(text)
        methods[key] = json.dumps(result) if isinstance(result, dict) else text
    if a.retry:
        registration = read(a.retry / "registration.json")
        if registration["original_outputs"] != digest(
            a.out / "pred/batches/0036/raw.jsonl"
        ):
            raise ValueError("Different original batch")
        with (a.retry / "long/raw.jsonl").open() as f:
            changed = {r["id"]: r["text"] for r in map(json.loads, f)}
        if list(changed) != registration["ids"]:
            raise ValueError("Incomplete retry")
        methods = {**raw, **changed}
    profiles = {}
    for key, r in proto["cases"].items():
        k = (r["rank"], r["history"], r["condition"])
        b = later[k]
        old = (
            bool(int(b["selected"])) if b["selected"] else None,
            b["emitted_symbol"] or None,
        )
        if token(raw[key], r["roles"], int(b["bits"])) != old:
            raise ValueError("Could not replicate frozen decision")
        profiles[k] = r, old, token(methods[key], r["roles"], int(b["bits"]))
    rows = []
    for n, h, c, _ in roster(a):
        folder = a.dataset.joinpath(*c["gid"].split("__"))
        body = folder / (folder.name + "_body_measurements.yaml")
        source = Path(profiles[n, h, "intact"][0]["receipt"])
        if digest(source) != c["spec"]:
            raise ValueError("Different source")
        for cond in ("intact", "substituted"):
            k = n, h, cond
            receipt = Path(profiles[k][0]["receipt"])
            if digest(receipt) != profiles[k][0]["paper_digest"]:
                raise ValueError("Different received paper")
            for timing, prior, when in (
                ("archive", archive, "intact"),
                ("receipt", later, cond),
            ):
                _, old, new = profiles[n, h, when]
                flag, msg = new
                b = prior[k]
                old_joint = int(b["joint"])
                rp, ep = int(b["repair"]), int(b["edit"])
                if new != old:
                    rp = ep = 0
                    if msg is not None and len(msg) == width(
                        arcs(load_garmentcode(read(receipt)))
                    ):
                        arm = 10 * load_yaml(body)["body"]["arm_length"]
                        ref = load_garmentcode(read(source))
                        target = (
                            ref
                            if h == "plain"
                            else load_garmentcode(
                                native_spec(
                                    c["gid"], folder, min(1.2, c["truth"] + 0.05)
                                )
                            )
                        )
                        with TemporaryDirectory(dir=a.out) as td:
                            cut = Path(td) / "cut.json"
                            ed = Path(td) / "edit.json"
                            repair(receipt, msg, arm, cut, consistent=False)
                            emphasize(cut, arm, ed, flag)
                            rp, ep = (
                                score_cut(cut, ref, True)[0],
                                score_cut(ed, target, True)[0],
                            )
                rows.append(
                    {
                        "rank": n,
                        "history": h,
                        "condition": cond,
                        "timing": timing,
                        "changed": int(new != old),
                        "original_joint": old_joint,
                        "selected": int(flag) if flag is not None else None,
                        "repair": rp,
                        "edit": ep,
                        "joint": rp * ep,
                        "training_seen": int(profiles[k][0]["training_design_overlap"]),
                    }
                )
    with TemporaryDirectory(dir=a.output.parent) as td:
        p = Path(td) / "scores.csv"
        save(p, rows)
        p.replace(a.output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dataset", "study", "baseline", "out", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--retry", type=Path)
    p.set_defaults(prefix_batches=None)
    run(p.parse_args())
