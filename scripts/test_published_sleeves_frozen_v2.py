"""Classify actual published sleeves before and after a plausible geometric substitution using the frozen model."""

import argparse
import hashlib
import json
from bisect import bisect_right
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from adaptive_sleeve_handoff import arcs, width
from archived_sleeve_ratio import bounds
from edit_matched_cap_intents import read
from edit_saved_sleeve_request import repair
from estimate_cap_fullness_from_surface import native_spec, registered_spec
from grade_frozen_sleeve_profiles import decode, predictor
from infer_shared_construction_factors import oriented_lengths
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from probe_program_cap_ambiguity import canonical
from register_paired_sleeve_bodies import load_yaml
from semantic_sleeve_edit import emphasize, pack_class
from sleeve_source_seam_measurements import calibrated_class
from test_selective_sleeve_edit import score_cut
from test_shared_sleeve_reach_families import save
from transfer_archived_sleeve_cells import ratio
from transfer_sleeve_witnesses import cap_edges

from sewable.core.pattern import load_garmentcode
from sewable.gen.schema import geometry_text


def roster(a):
    meta = read(a.study / "registration.json")
    if "parent" in meta:
        protocol_path = a.study / "protocol.json"
        protocol = read(protocol_path)
        counts = (len(meta["cases"]), len(meta["published_plain"]))
        exhausted = (
            "training_sha256" in protocol
            and meta["screened"] == meta["test_candidates"]
            and all(0 < n <= 12 for n in counts)
            and (meta["counts"].get("gather", 0), meta["counts"].get("plain", 0))
            == counts
        )
        if (
            digest(protocol_path) != meta["protocol"]
            or protocol["parent"] != meta["parent"]
            or meta["parent"] != digest(a.study.parent / "registration.json")
            or (counts != (12, 12) and not exhausted)
        ):
            raise ValueError("Unexpected external test roster")
        if exhausted:
            for i in range(max(counts)):
                if i < counts[0]:
                    yield i + 1, "gather", meta["cases"][i], 1.0
                if i < counts[1]:
                    yield (
                        i + 1,
                        "plain",
                        meta["published_plain"][i],
                        meta["cases"][i % counts[0]]["truth"],
                    )
            return
    elif (
        meta["start_after"] != 2699
        or len(meta["cases"]) != 41
        or len(meta["published_plain"]) != 159
    ):
        raise ValueError("Unexpected declared-window roster")
    for n, (g, p) in enumerate(
        zip(meta["cases"], meta["published_plain"][: len(meta["cases"])], strict=True),
        1,
    ):
        yield n, "gather", g, 1.0
        yield n, "plain", p, g["truth"]


def prepare(a):
    baseline = read(a.baseline)
    original = Path(baseline["records"])
    if digest(original) != baseline["records_sha256"]:
        raise ValueError("Prompt changed")
    with original.open() as f:
        example = json.loads(next(f))
    if (
        example["task"] != "geo2con"
        or example["compact_mirror"]
        or example["target_format"] != "constraints"
    ):
        raise ValueError("Unexpected prompt")
    a.out.mkdir(exist_ok=True, parents=True)
    registry = list(roster(a))
    wanted = {c["gid"].split("__")[-1] for _, _, c, _ in registry}
    if len(wanted) != len(registry):
        raise ValueError("Repeated design")
    overlap = set()
    sha = hashlib.sha256()
    with a.train.open("rb") as f:
        for b in f:
            sha.update(b)
            gid = json.loads(b)["garment_id"].split("__")[-1]
            if gid in wanted:
                overlap.add(gid)
    registration = read(a.study / "registration.json")
    if "parent" in registration:
        study_protocol = read(a.study / "protocol.json")
        if "training_sha256" in study_protocol and (
            overlap or study_protocol["training_sha256"] != sha.hexdigest()
        ):
            raise ValueError(
                "Independent check detected training overlap or changed training records"
            )
    cases = {}
    queries = []
    for n, h, c, substitute in registry:
        gid = c["gid"]
        folder = a.dataset.joinpath(*gid.split("__"))
        sid = folder.name
        source = folder / (sid + "_specification.json")
        if (
            digest(source) != c["spec"]
            or digest(folder / (sid + "_design_params.yaml")) != c["design"]
        ):
            raise ValueError("Source changed")
        photo = folder / (sid + "_render_front.png")
        ph = digest(photo)
        path = a.out / f"receipt_{n:02}_{h}.json"
        registered_spec(path, native_spec(gid, folder, substitute), create=True)
        for condition, receipt in (("intact", source), ("substituted", path)):
            key = f"q{len(queries):03}"
            text = geometry_text(
                load_garmentcode(read(receipt)),
                stitch_lengths=True,
                include_placement=True,
            )
            geo = json.loads(text)
            caps = cap_edges(geo)
            lengths = oriented_lengths(geo)
            roles = {}
            for half in ("f", "b"):
                s, t = caps["right", half]
                roles[half] = {"sleeve": s, "torso": t, "torso_mm": lengths[s, t][1]}
            row = deepcopy(example)
            msg = row["messages"][1]["content"]
            if msg[1]["text"].count(row["geometry_text"]) != 1:
                raise ValueError("Unexpected prompt layout")
            msg[1]["text"] = msg[1]["text"].replace(row["geometry_text"], text)
            msg[0]["image"] = str(photo)
            row["messages"][2]["content"][0]["text"] = '{"constraints":[]}'
            row.update(
                id=key,
                garment_id=key,
                design_id=key,
                body_id=key,
                meta={},
                images=[str(photo)],
                geometry_text=text,
            )
            queries.append(row)
            cases[key] = {
                "rank": n,
                "history": h,
                "condition": condition,
                "receipt": str(receipt),
                "paper_digest": digest(receipt),
                "photo": ph,
                "training_design_overlap": sid in overlap,
                "roles": roles,
            }
    output = a.out / "queries.jsonl"
    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in queries)
    if output.exists():
        if output.read_text() != payload:
            raise ValueError("Queries changed")
    else:
        output.write_text(payload)
    record_json(
        a.out / "protocol.json",
        {
            "source": digest(a.study / "registration.json"),
            "n": len(queries),
            "cases": cases,
            "records": digest(output),
            "frozen": baseline["records_sha256"],
            "training": sha.hexdigest(),
            "script": digest(Path(__file__)),
        },
    )


def interpreted_messages(names, interval, raw, declared_gather, bits):
    """Counterfactual readings of the same frozen prediction, with explicit source-bit controls."""
    cells = bounds(bits, reserve_plain=True)

    def symbol(positive, factor):
        index = (
            max(1, min(2**bits - 1, bisect_right(cells, factor) - 1)) if positive else 0
        )
        return format(index, f"0{bits}b")

    # Harvested bilateral ease stores the author's extra ratio as an upper bound.
    # Treating that bound as a point is an empirical policy, not its logical meaning.
    equal = bool(interval and names == ["seam_equal"] * 2)
    positive = bool(
        interval and all(n in ("gather", "ease") for n in names) and interval[1] > 1
    )
    upper = interval[1] if positive else 1.10
    measured = (
        ratio(canonical(raw))
        if declared_gather and calibrated_class(raw, 0.1)
        else 1.10
    )
    return [
        (
            "model_upper",
            True if positive else False if equal else None,
            symbol(positive, upper) if equal or positive else None,
        ),
        ("bit_midrange", declared_gather, symbol(declared_gather, 1.10)),
        ("bit_model_upper", declared_gather, symbol(declared_gather, upper)),
        ("bit_received_ratio", declared_gather, symbol(declared_gather, measured)),
    ]


def grade(a):
    proto = read(a.out / "protocol.json")
    if proto["source"] != digest(a.study / "registration.json") or proto[
        "records"
    ] != digest(a.out / "queries.jsonl"):
        raise ValueError("Different inputs")
    pred = predictor(a, proto)
    cases = {(n, h): c for n, h, c, _ in roster(a)}
    rows = []
    for key, r in proto["cases"].items():
        if key not in pred:
            if a.prefix_batches is None:
                raise ValueError(f"Missing frozen prediction for {key}")
            continue
        roles = r["roles"]
        n, h = r["rank"], r["history"]
        c = cases[n, h]
        inc = Path(r["receipt"])
        folder = a.dataset.joinpath(*c["gid"].split("__"))
        sid = folder.name
        src = folder / (sid + "_specification.json")
        if (
            digest(src) != c["spec"]
            or digest(inc) != r["paper_digest"]
            or digest(folder / (sid + "_render_front.png")) != r["photo"]
        ):
            raise ValueError("Registered handoff changed")
        ref = load_garmentcode(read(src))
        target = (
            ref
            if h == "plain"
            else load_garmentcode(
                native_spec(c["gid"], folder, min(1.2, c["truth"] + 0.05))
            )
        )
        raw = load_garmentcode(read(inc))
        input_pass, input_status = score_cut(inc, ref, True)
        arm = (
            10
            * load_yaml(folder / (sid + "_body_measurements.yaml"))["body"][
                "arm_length"
            ]
        )
        names, interval = decode(
            pred[key], roles, [roles[t]["torso_mm"] for t in ("f", "b")], 1.2
        )
        flag = None
        fm = None
        bits = width(arcs(raw))
        if interval and names == ["seam_equal"] * 2:
            flag = False
            fm = format(0, f"0{bits}b")
        elif interval and names == ["gather"] * 2:
            flag = True
            cells = bounds(bits, reserve_plain=True)
            cell = max(1, min(2**bits - 1, bisect_right(cells, sum(interval) / 2) - 1))
            fm = format(cell, f"0{bits}b")
        if a.interpret_ease:
            methods = interpreted_messages(names, interval, raw, h == "gather", bits)
        else:
            methods = [("model", flag, fm)]
            for name, src_path, select in (
                ("received_ruler", inc, calibrated_class(raw, 0.1)),
                ("archived_class", src, h == "gather"),
            ):
                try:
                    msg = pack_class(src_path, select)
                except ValueError as ex:
                    if "do not share a feasible cell" not in str(ex):
                        raise
                    msg = None
                methods.append((name, select, msg))
        for method, selected, msg in methods:
            rp = ed = 0
            kept = None
            if msg is not None and len(msg) == bits:
                with TemporaryDirectory(dir=a.out) as td:
                    cut = Path(td) / "cut.json"
                    edit = Path(td) / "edit.json"
                    repair(inc, msg, arm, cut, consistent=False)
                    emphasize(cut, arm, edit, selected)
                    rp = score_cut(cut, ref, True)[0]
                    ed = score_cut(edit, target, True)[0]
                    kept = int(cut.read_bytes() == inc.read_bytes())
            rows.append(
                {
                    "rank": n,
                    "history": h,
                    "condition": r["condition"],
                    **(
                        {
                            "bits": bits,
                            "emitted_symbol": msg,
                            "decoded_hi": interval[1] if interval else None,
                        }
                        if a.interpret_ease
                        else {}
                    ),
                    "training_design_overlap": int(r["training_design_overlap"]),
                    "method": method,
                    "front_op": names[0]
                    if method == "model" or a.interpret_ease
                    else None,
                    "back_op": names[1]
                    if method == "model" or a.interpret_ease
                    else None,
                    "selected": int(selected) if selected is not None else None,
                    "correct": int(
                        selected is not None and selected == (h == "gather")
                    ),
                    "supported": int(msg is not None and len(msg) == bits),
                    "input_pass": input_pass,
                    "input_status": input_status,
                    "repair": rp,
                    "edit": ed,
                    "joint": rp * ed,
                    "kept": kept,
                }
            )
    if len(rows) != (4 if a.interpret_ease else 3) * len(pred):
        raise ValueError("Incomplete matched comparison")
    dest = (
        "scores.csv"
        if a.prefix_batches is None
        else f"scores_prefix{a.prefix_batches}.csv"
    )
    save(a.out / ("ease_" + dest if a.interpret_ease else dest), rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prepare", "grade"))
    for k in ("dataset", "study", "baseline", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--train", type=Path)
    p.add_argument("--interpret-ease", action="store_true")
    p.add_argument("--prefix-batches", type=int, choices=range(1, 42), metavar="1..41")
    a = p.parse_args()
    if a.stage == "prepare":
        if a.prefix_batches is not None or a.interpret_ease:
            p.error("Batch prefixes apply only to grading")
        if not a.train:
            p.error("Provide the actual v2 training JSONL")
        prepare(a)
    else:
        grade(a)
