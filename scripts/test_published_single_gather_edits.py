"""Execute frozen side decisions on all validation designs with one authored gathered sleeve."""

import argparse
import json
from copy import deepcopy
from functools import cache
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from audit_frozen_native_side_intents import SIDES, interpret, measure, samples
from check_unilateral_source_collisions import replace_side
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import draft_design, registered_spec
from infer_shared_construction_factors import oriented_lengths
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from run_chunked_validation import verified_predictions
from summarize_complete_published_frozen import read as table
from test_paired_release_grading import score
from test_shared_sleeve_reach_families import save
from test_source_relative_sleeve_substitution import relative, valid_stitch_addresses
from transfer_sleeve_witnesses import cap_edges

from sewable.core.pattern import load_garmentcode
from sewable.gen.schema import geometry_text

MASKS = tuple(product((0, 1), repeat=2))


def label(flags):
    return "".join(str(int(v)) for v in flags)


def identifier(row):
    return tuple(
        None if row[s + "_flag"] == "" else int(row[s + "_flag"]) for s in SIDES
    )


def metric(doc, target):
    if target is None or (doc is not None and not valid_stitch_addresses(doc)):
        return {
            "status": "target_unavailable" if target is None else "invalid_stitch_address",
            "other_mm": None,
            "lost": None,
            "sleeve_ok": 0,
            "other_ok": 0,
            "full": 0,
            "sleeve_mm": None,
            "cap_mm": None,
        }
    return score(doc, load_garmentcode(target))


def atomic_table(path, rows):
    with TemporaryDirectory(dir=path.parent) as t:
        tmp = Path(t) / "data.csv"
        save(tmp, rows)
        tmp.replace(path)


def one(a, rank, gid, example, decisions, *, collect_cuts=None):
    f = a.dataset.joinpath(*gid.split("__"))
    cfg = f / (f.name + "_design_params.yaml")
    src = f / (f.name + "_specification.json")
    base = load_yaml(cfg)["design"]
    if not base["left"]["enable_asym"]["v"]:
        raise ValueError("Expected independently authored sides")
    leaves = [
        (base["left"] if s == "left" else base)["sleeve"]["connect_ruffle"]
        for s in SIDES
    ]
    original = tuple(p["v"] for p in leaves)
    truth = tuple(int(q > 1.0) for q in original)
    amount = max(original)
    if sum(truth) != 1:
        raise ValueError("Expected one authored gather")
    for row in decisions:
        if any(
            float(row[s + "_source_q"]) != q
            for s, q in zip(SIDES, original, strict=True)
        ):
            raise ValueError("Changed source amount")

    @cache
    def draft(qs):
        d = deepcopy(base)
        for s, q in zip(SIDES, qs, strict=True):
            leaf = (d["left"] if s == "left" else d)["sleeve"]["connect_ruffle"]
            if not leaf["range"][0] <= q <= leaf["range"][1]:
                return None
            leaf["v"] = q
        return draft_design(gid, f, d)

    def increase(qs, mask):
        return tuple(
            min(p["range"][1], v + 0.05 * b)
            for v, b, p in zip(qs, mask, leaves, strict=True)
        )

    source = read(src)
    native = draft(original)

    def delta(doc, ref, alt):
        return (
            None
            if doc is None or ref is None or alt is None
            else relative(doc, ref, alt)
        )

    native_target = draft(increase(original, truth))
    target = delta(source, native, native_target)
    native_target_pat = load_garmentcode(native_target)
    rows = []
    bank = []
    queries = []
    cases = {}
    for mask in MASKS:
        action = draft(increase(original, mask))
        native_grade = score(action, native_target_pat)
        paper_grade = metric(delta(source, native, action), target)
        for row in decisions:
            if identifier(row) != mask:
                continue
            for kind, g in (("native", native_grade), ("release", paper_grade)):
                rows.append(
                    {
                        "rank": rank,
                        "arm": row["arm"],
                        "method": row["method"],
                        "view": kind,
                        "source": label(truth),
                        "selected": label(mask),
                        "available": int(g["status"] == "scored"),
                        "passed": g["full"],
                        "sleeve_mm": g["sleeve_mm"],
                        "cap_mm": g["cap_mm"],
                    }
                )
    for row in decisions:
        if None in identifier(row):
            for kind in ("native", "release"):
                rows.append(
                    {
                        "rank": rank,
                        "arm": row["arm"],
                        "method": row["method"],
                        "view": kind,
                        "source": label(truth),
                        "selected": "",
                        "available": 0,
                        "passed": 0,
                        "sleeve_mm": None,
                        "cap_mm": None,
                    }
                )
    for side in SIDES:
        i = SIDES.index(side)
        change = list(original)
        change[i] = 1.0 if truth[i] else amount
        alt = draft(tuple(change))
        counter = delta(source, native, alt)
        inc = replace_side(source, counter, side) if counter is not None else None
        key = f"r{rank:03}_{side}"
        eligible = inc is not None and target is not None
        cases[key] = {
            "rank": rank,
            "side": side,
            "source": label(truth),
            "available": int(eligible),
            "source_digest": digest(src),
            "design_digest": digest(cfg),
            "original_image": digest(Path(example["images"][0])),
        }
        measured = None
        if eligible:
            inc = registered_spec(a.out / (key + ".json"), inc, create=True)
            repeated = metric(inc, source)
            txt = geometry_text(
                load_garmentcode(inc), stitch_lengths=True, include_placement=True
            )
            geom = json.loads(txt)
            roles = cap_edges(geom)
            lengths = oriented_lengths(geom)
            ratios = []
            for s in SIDES:
                arcs = [lengths[roles[s, t]] for t in ("f", "b")]
                ratios.append(sum(x for x, y in arcs) / sum(y for x, y in arcs))
            measured = tuple(amount if q > (1 + amount) / 2 else 1.0 for q in ratios)
            row = deepcopy(example)
            msg = row["messages"][1]["content"]
            if msg[1]["text"].count(row["geometry_text"]) != 1:
                raise ValueError("Unknown frozen prompt")
            msg[1]["text"] = msg[1]["text"].replace(row["geometry_text"], txt)
            row["messages"][2]["content"][0]["text"] = '{"constraints":[]}'
            row.update(
                id=key,
                garment_id=key,
                design_id=key,
                body_id=key,
                geometry_text=txt,
                meta={},
            )
            queries.append(row)
            cases[key].update(
                received=label(q > 1 for q in measured),
                changed=int(not repeated["full"]),
                changed_sleeve_mm=repeated["sleeve_mm"],
            )
        for mask in MASKS:
            desired = tuple(amount if flag else 1.0 for flag in mask)
            fixed = delta(inc, draft(measured), draft(desired)) if eligible else None
            edited = (
                delta(fixed, draft(desired), draft(increase(desired, mask)))
                if fixed is not None
                else None
            )
            if collect_cuts is not None:
                collect_cuts(side, label(mask), source, target, fixed, edited)
            rp, ep = metric(fixed, source), metric(edited, target)
            bank.append(
                {
                    "rank": rank,
                    "damage": side,
                    "mask": label(mask),
                    "source": label(truth),
                    "available": int(eligible),
                    "incoming_changed": cases[key].get("changed"),
                    "repair": rp["full"],
                    "edit": ep["full"],
                    "joint": rp["full"] * ep["full"],
                    "repair_sleeve_mm": rp["sleeve_mm"],
                    "edit_sleeve_mm": ep["sleeve_mm"],
                }
            )
    return rows, bank, queries, cases


def prepare(a):
    protocol = read(a.audit / "protocol.json")
    original, records = samples(a.clean)
    if protocol["arms"]["clean"]["protocol"] != digest(a.clean / "batch_protocol.json"):
        raise ValueError("Audit uses different predictions")
    all_decisions = table(a.audit / "scores.csv")
    by_rank = {}
    for r in all_decisions:
        if r["different_class"] == "1" and (
            a.only_rank is None or a.only_rank == int(r["rank"])
        ):
            if int(r["trained"]):
                raise ValueError("Expected training-unseen design")
            by_rank.setdefault(int(r["rank"]), []).append(r)
    a.out.mkdir(parents=True, exist_ok=True)
    rows = []
    bank = []
    queries = []
    cases = {}
    for rank, (gid, (row, _)) in enumerate(records.items(), 1):
        if rank not in by_rank:
            continue
        f = a.dataset.joinpath(*gid.split("__"))
        if (
            digest(f / (f.name + "_design_params.yaml"))
            != protocol["source_digests"][gid]
        ):
            raise ValueError("Changed audit source")
        g, b, q, c = one(a, rank, gid, row, by_rank[rank])
        rows.extend(g)
        bank.extend(b)
        queries.extend(q)
        cases.update(c)
    if len(cases) != 2 * len(by_rank):
        raise ValueError("Incomplete registered source designs")
    atomic_table(a.out / "original_actions.csv", rows)
    atomic_table(a.out / "damage_action_bank.csv", bank)
    path = a.out / "queries.jsonl"
    with TemporaryDirectory(dir=a.out) as td:
        tmp = Path(td) / "queries.jsonl"
        tmp.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in queries)
        )
        if path.exists() and digest(tmp) != digest(path):
            raise ValueError("Changed model prompts")
        tmp.replace(path)
    record_json(
        a.out / "protocol.json",
        {
            "audit": digest(a.audit / "protocol.json"),
            "decisions": digest(a.audit / "scores.csv"),
            "source": digest(Path(__file__)),
            "cases": cases,
            "records": digest(path),
            "n": len(queries),
            "adapter_sha256": original["adapter_sha256"],
        },
    )


def grade(a):
    protocol = read(a.out / "protocol.json")
    batch = read(a.out / "pred/batch_protocol.json")
    original = read(a.clean / "batch_protocol.json")
    if batch["records_sha256"] != protocol["records"] or any(
        batch[k] != original[k]
        for k in (
            "revision",
            "adapter_sha256",
            "adapter_config_sha256",
            "config_sha256",
        )
    ):
        raise ValueError("Incorrect model or records")
    pred = {
        r["id"]: r["text"]
        for r in verified_predictions(a.out / "pred/raw.jsonl", batch["ids"])
    }
    queries = {
        r["id"]: r
        for r in (
            json.loads(s) for s in (a.out / "queries.jsonl").read_text().splitlines()
        )
    }
    bank = {
        (int(r["rank"]), r["damage"], r["mask"]): r
        for r in table(a.out / "damage_action_bank.csv")
    }
    source = {
        (int(r["rank"]), r["method"]): identifier(r)
        for r in table(a.audit / "scores.csv")
        if r["arm"] == "clean"
    }
    out = []
    for key, c in protocol["cases"].items():
        n, s = c["rank"], c["side"]
        flags = dict.fromkeys(("receipt_model", "receipt_ruler"), (None, None))
        if c["available"]:
            geom = json.loads(queries[key]["geometry_text"])
            roles = cap_edges(geom)
            flags["receipt_model"] = tuple(
                interpret(geom, pred[key], z, roles, float("inf"))[0] for z in SIDES
            )
            flags["receipt_ruler"] = tuple(measure(geom, z, roles)[0] for z in SIDES)
        flags.update(
            source_model=source[n, "operator_only"],
            source_ruler=source[n, "paper_ruler"],
            declared=tuple(map(int, c["source"])),
        )
        for m, obs in flags.items():
            selected = "" if None in obs else label(obs)
            row = bank.get((n, s, selected), {})
            out.append(
                {
                    "rank": n,
                    "damaged_side": s,
                    "source": c["source"],
                    "method": m,
                    "available": c["available"],
                    "incoming_changed": c.get("changed"),
                    "selected": selected,
                    "correct": int(selected == c["source"] and c["available"]),
                    "repair": int(row.get("repair", 0)),
                    "edit": int(row.get("edit", 0)),
                    "joint": int(row.get("joint", 0)),
                }
            )
    atomic_table(a.out / "local_results.csv", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prepare", "grade"))
    for key in ("clean", "audit", "dataset", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--only-rank", type=int)
    a = p.parse_args()
    (prepare if a.stage == "prepare" else grade)(a)
