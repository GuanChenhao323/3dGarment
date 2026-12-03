"""Apply each frozen prediction to the exact received paper used in its model prompt."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from edit_matched_cap_intents import read
from edit_received_sleeve_fullness import edit_file
from estimate_cap_fullness_from_surface import native_spec
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from probe_program_cap_ambiguity import canonical
from resolve_plain_sleeve_reach import table
from sewable.core.pattern import load_garmentcode
from sewable.gen.schema import geometry_text
from test_shared_sleeve_reach_families import save
from test_transverse_sleeve_tape import passes_cut
from transfer_sleeve_witnesses import cap_edges


def run(a):
    proto = read(a.study / "protocol.json")
    src = a.study / "queries.jsonl"
    if digest(src) != proto["records"]:
        raise ValueError("Different model geometry")
    queries = {r["id"]: r for r in map(json.loads, src.read_text().splitlines())}
    data = table(a.inferences)
    expected = {"strict", "width_constrained", "width", "keep", "geometry_ratio"}
    a.out.mkdir(exist_ok=True, parents=True)
    stamp = dict(
        protocol=digest(a.study / "protocol.json"),
        inferences=digest(a.inferences),
        script=digest(Path(__file__)),
    )
    record_json(a.out / "protocol.json", stamp)
    results = []
    for key, rec in proto["cases"].items():
        rows = [
            r
            for r in data
            if r["block"] == rec["block"] and int(r["rank"]) == rec["rank"]
        ]
        if not rows:
            continue
        dest = a.out / (key + ".json")
        if not dest.exists():
            folder = a.dataset.joinpath(*rec["gid"].split("__"))
            sid = folder.name
            published = folder / (sid + "_specification.json")
            truth = yaml.safe_load(
                (folder / (sid + "_design_params.yaml")).read_text()
            )["design"]["sleeve"]["connect_ruffle"]["v"]
            if any(
                abs(float(r["truth"]) - truth) > 1e-10 or r["source"] != "model"
                for r in rows
            ):
                raise ValueError("Wrong authored coefficient or model")
            arm = (
                10
                * yaml.safe_load(
                    (folder / (sid + "_body_measurements.yaml")).read_text()
                )["body"]["arm_length"]
            )
            actual = load_garmentcode(read(published))
            future = load_garmentcode(native_spec(rec["gid"], folder, 1.1 * truth))
            scored = []
            for view in dict.fromkeys(r["view"] for r in rows):
                group = [r for r in rows if r["view"] == view]
                if len(group) != 5 or {r["method"] for r in group} != expected:
                    raise ValueError("Incomplete methods for a receipt")
                with TemporaryDirectory(dir=a.out) as tmp:
                    w = Path(tmp)
                    receipt = published
                    if view != "archived":
                        factor = {"received": 1.2, "redraft": None, "equalized": 1.0}[
                            view
                        ]
                        receipt = w / "receipt.json"
                        receipt.write_text(
                            json.dumps(native_spec(rec["gid"], folder, factor))
                        )
                    pat = load_garmentcode(read(receipt))
                    emitted = geometry_text(
                        pat, stitch_lengths=True, include_placement=True
                    )
                    prompt = queries[key + "_" + view]["geometry_text"]
                    # Archived records can retain exporter metadata. Confirm identical numeric panels and sewing table.
                    u, v = json.loads(emitted), json.loads(prompt)
                    if u["panels"] != v["panels"] or [s[:3] for s in u["stitches"]] != [
                        s[:3] for s in v["stitches"]
                    ]:
                        raise ValueError(
                            f"Cut, pose or stitch correspondence changed: {key} {view}"
                        )
                    length_delta = max(
                        abs(x - y)
                        for l, r in zip(u["stitches"], v["stitches"], strict=True)
                        for x, y in zip(l[3:], r[3:], strict=True)
                    )
                    if length_delta > (0.100001 if view == "archived" else 1e-8):
                        raise ValueError(
                            f"Different prompt seam measurements: {key} {view} {length_delta}"
                        )
                    caps = list(cap_edges(canonical(pat)).values())
                    if len(caps) != 4:
                        raise ValueError("Missing sleeve cap")
                    lengths = [
                        (pat.edge(s).length(), pat.edge(t).length()) for s, t in caps
                    ]
                    cache = {}
                    for row in group + [dict(method="supplied", choice=truth)]:
                        q = float(row["choice"]) if row["choice"] != "" else None
                        for gate in ("set", "three_mm"):
                            use_original = row["method"] == "keep" or (
                                q is not None
                                and (
                                    (view == "received" and q == 1.2)
                                    or (
                                        gate == "three_mm"
                                        and max(abs(x - q * y) for x, y in lengths) <= 3
                                    )
                                )
                            )
                            action = "keep" if use_original else q
                            if action not in cache:
                                if action is None:
                                    cache[action] = (0, 0)
                                else:
                                    cut = receipt
                                    if not use_original:
                                        cut = w / f"cut_{len(cache)}.json"
                                        edit_file(
                                            receipt,
                                            cut,
                                            arm,
                                            q,
                                            absolute=True,
                                            program_bounds=True,
                                        )
                                    edit = w / f"edit_{len(cache)}.json"
                                    edit_file(cut, edit, arm, 1.1)
                                    cache[action] = (
                                        passes_cut(read(cut), actual),
                                        passes_cut(read(edit), future),
                                    )
                            rep, ed = cache[action]
                            if (
                                view == "received"
                                and gate == "set"
                                and row["method"] != "supplied"
                                and (rep, ed) != (int(row["repair"]), int(row["edit"]))
                            ):
                                raise ValueError(
                                    "Common received-paper grade failed replay"
                                )
                            scored.append(
                                dict(
                                    block=rec["block"],
                                    rank=rec["rank"],
                                    view=view,
                                    method=row["method"],
                                    gate=gate,
                                    choice=q,
                                    kept=int(use_original),
                                    available=int(q is not None),
                                    prompt_length_delta_mm=length_delta,
                                    repair=rep,
                                    edit=ed,
                                    joint=rep * ed,
                                )
                            )
            record_json(dest, dict(**stamp, rows=scored))
        obj = read(dest)
        if any(obj[k] != v for k, v in stamp.items()):
            raise ValueError("Scoring protocol changed")
        results.extend(obj["rows"])
    if not results:
        raise ValueError("No scores")
    save(a.out / "scores.csv", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dataset", "study", "inferences", "out"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
