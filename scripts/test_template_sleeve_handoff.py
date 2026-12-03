"""Diagnose template access separately for repair and selective editing on the released-paper roster."""

import argparse
import csv
import json
from functools import lru_cache
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from calibrate_sleeve_redraft_on_source import candidate
from edit_matched_cap_intents import read
from edit_saved_sleeve_request import repair
from estimate_cap_fullness_from_surface import native_spec
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from probe_program_cap_ambiguity import canonical
from register_paired_sleeve_bodies import load_yaml
from semantic_sleeve_edit import pack_class
from test_selective_sleeve_edit import score_cut
from test_shared_sleeve_reach_families import save
from transfer_archived_sleeve_cells import ratio

from sewable.core.pattern import load_garmentcode


def evaluate(n, c, dat, root, prior):
    exact, release = candidate(c, dat)
    folder = release.parent
    arm = (
        10
        * load_yaml(folder / (folder.name + "_body_measurements.yaml"))["body"][
            "arm_length"
        ]
    )

    @lru_cache(None)
    def draft(q):
        out = root / f"native_{q.hex()}.json"
        out.write_text(json.dumps(native_spec(c["gid"], folder, q)))
        return out

    papers = {"plain": draft(1.0), "gather": release}
    refs = {k: load_garmentcode(read(p)) for k, p in papers.items()}
    future = {
        "plain": refs["plain"],
        "gather": load_garmentcode(read(draft(min(1.2, c["truth"] + 0.05)))),
    }
    exact_file = root / "exact.json"
    exact_file.write_text(json.dumps(exact))
    exact_source = score_cut(exact_file, refs["gather"], True)[0]
    for view, h in product(papers, repeat=2):
        base = prior[n, view, h]
        if base["supported"] != "1":
            raise ValueError(
                "This diagnostic requires the registered fully encodable roster"
            )
        msg = pack_class(papers[h], h == "gather")
        if base["symbol"] != msg:
            raise ValueError("Archive changed")
        cut = root / f"repair_{view}_{h}.json"
        info = repair(papers[view], msg, arm, cut, consistent=False)
        repair_ok = score_cut(cut, refs[h], True)[0]
        if str(repair_ok) != base["repair"]:
            raise ValueError("Original repair did not replay")
        q = ratio(canonical(load_garmentcode(read(cut)))) if int(msg, 2) else 1.0
        regenerated = draft(q) if info["action_q"] is not None else cut
        re_ok = score_cut(regenerated, refs[h], True)[0]
        edit_ok = (
            score_cut(draft(min(1.2, q + 0.05)), future[h], True)[0]
            if int(msg, 2)
            else repair_ok
        )
        full_edit = edit_ok if int(msg, 2) else re_ok
        yield {
            "rank": n,
            "receipt": view,
            "history": h,
            "q_recovered": q,
            "native_exact_source_pass": exact_source,
            "triggered": int(info["action_q"] is not None),
            "base_repair": repair_ok,
            "base_edit": int(base["edit"]),
            "base_joint": int(base["joint"]),
            "template_edit": edit_ok,
            "template_edit_joint": repair_ok * edit_ok,
            "template_repair": re_ok,
            "template_both_edit": full_edit,
            "template_both_joint": re_ok * full_edit,
            "intact_unchanged": int(
                regenerated.read_bytes() == papers[view].read_bytes()
            )
            if view == h
            else None,
        }


def run(a):
    reg = a.study / "registration.json"
    cfg = read(a.baseline.parent / "protocol.json")
    if not (
        cfg["roster"] == digest(reg)
        and cfg["released_gather"]
        and cfg["declared_window"]
    ):
        raise ValueError("Use the registered release crossover")
    with a.baseline.open(newline="") as f:
        prior = {
            (int(x["rank"]), x["receipt"], x["history"]): x
            for x in csv.DictReader(f)
            if x["method"] == "declared"
        }
    a.out.mkdir(parents=True, exist_ok=True)
    protocol = a.out / "protocol.json"
    record_json(
        protocol,
        {
            "registration": digest(reg),
            "baseline": digest(a.baseline),
            "script": digest(Path(__file__)),
            "extra_inputs": "full native template, all non-fullness parameters and source body; native template also defines the future reference",
        },
    )
    sig = digest(protocol)
    results = []
    for n, c in enumerate(read(reg)["cases"], 1):
        path = a.out / f"rank{n}.json"
        if not path.exists():
            with TemporaryDirectory(dir=a.out) as td:
                rows = list(evaluate(n, c, a.dataset, Path(td), prior))
            record_json(path, {"protocol": sig, "rows": rows})
        rec = read(path)
        if rec["protocol"] != sig or len(rec["rows"]) != 4:
            raise ValueError("Incomplete diagnostic")
        results.extend(rec["rows"])
    save(a.out / "scores.csv", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dataset", "study", "baseline", "out"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
