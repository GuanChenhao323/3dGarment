"""Hold the received paper fixed and change only the target sleeve photograph."""

import argparse
import csv
import json
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from edit_matched_cap_intents import read
from edit_received_sleeve_fullness import edit_file
from estimate_cap_fullness_from_surface import native_spec, registered_spec
from grade_frozen_sleeve_profiles import decode, predictor
from infer_shared_construction_factors import oriented_lengths
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from test_transverse_sleeve_tape import passes_cut
from transfer_sleeve_witnesses import cap_edges

from sewable.core.pattern import load_garmentcode
from sewable.gen.schema import geometry_text


def prepare(a):
    base = read(a.base / "protocol.json")
    if len(base["cases"]) != 8 or digest(a.base / "queries.jsonl") != base["records"]:
        raise ValueError("Wrong frozen eight-design roster")
    template = {
        r["id"]: r
        for r in map(json.loads, (a.base / "queries.jsonl").read_text().splitlines())
    }
    im = a.root / "images"
    receipt = read(im / "protocol.json")
    for k, sub in (("candidate", "candidates"), ("reference", "references")):
        if digest(a.root / sub / "summary.json") != receipt[k]:
            raise ValueError("Different rendered candidates or target simulations")
    table = read(im / "summary.json")
    a.out.mkdir(parents=True, exist_ok=True)
    cases = {}
    rows = []
    for i, (key, record) in enumerate(base["cases"].items()):
        gid = record["gid"]
        sid = gid.split("__")[-1]
        folder = a.dataset.joinpath(*gid.split("__"))
        name = sid + "_specification.json"
        papers = {}
        for kind in ("keep", "repair", "plain", "gather"):
            sub = "candidates" if kind in ("keep", "repair") else "references"
            root = a.root / sub / sid / kind
            p = root / name
            if kind in ("plain", "gather"):
                registered_spec(
                    p, native_spec(gid, folder, 1.0 if kind == "plain" else 1.2)
                )
            rep = 1 if sub == "candidates" else 0
            run = read(root / str(rep) / "result.json")
            ref = table[gid]["renders"][kind + str(rep)]
            if (
                run["protocol"]["id"] != gid
                or run["protocol"]["spec_sha256"] != digest(p)
                or digest(Path(run["drape"]["final_mesh"])) != ref["mesh"]
            ):
                raise ValueError("Changed simulated paper or observed surface")
            papers[kind] = digest(p)
        incoming = read(a.root / "candidates" / sid / "keep" / name)
        geom = geometry_text(
            load_garmentcode(incoming), stitch_lengths=True, include_placement=True
        )
        obj = json.loads(geom)
        caps = cap_edges(obj)
        lengths = oriented_lengths(obj)
        roles = {}
        for half in ("f", "b"):
            s, t = caps["right", half]
            roles[half] = {"sleeve": s, "torso": t, "torso_mm": lengths[s, t][1]}
        cases[key] = {
            "gid": gid,
            "block": record["block"],
            "rank": record["rank"],
            "papers": papers,
            "roles": roles,
            "images": {},
            "margins": {},
        }
        for j, kind in enumerate(("plain", "gather")):
            image_path = im / sid / (kind + "0.png")
            if digest(image_path) != table[gid]["renders"][kind + "0"]["image"]:
                raise ValueError("Changed target image")
            tag = f"panel_{2 * i + j:03d}"
            r = deepcopy(template[key + "_received"])
            user = r["messages"][1]["content"]
            old = r["geometry_text"]
            if user[1]["text"].count(old) != 1:
                raise ValueError("Unmatched paper in model prompt")
            user[1]["text"] = user[1]["text"].replace(old, geom)
            user[0]["image"] = str(image_path)
            r.update(
                id=tag, garment_id=tag, geometry_text=geom, images=[str(image_path)]
            )
            rows.append(r)
            cases[key]["images"][kind] = {"id": tag, "sha": digest(image_path)}
            cases[key]["margins"][kind] = table[gid]["margins"][kind + "0_vs_1"]
        l, r = rows[-2:]
        if (
            l["messages"][1]["content"][1] != r["messages"][1]["content"][1]
            or l["messages"][0] != r["messages"][0]
            or l["geometry_text"] != r["geometry_text"]
        ):
            raise ValueError("Paired prompts contain different text")
        if (
            cases[key]["images"]["plain"]["sha"]
            == cases[key]["images"]["gather"]["sha"]
        ):
            raise ValueError("Identical target photographs")
    path = a.out / "queries.jsonl"
    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    if path.exists() and path.read_text() != payload:
        raise ValueError("Changed queries")
    if not path.exists():
        path.write_text(payload)
    record_json(
        a.out / "protocol.json",
        {
            "n": len(rows),
            "frozen": base["frozen"],
            "records": digest(path),
            "cases": cases,
            "render": digest(im / "protocol.json"),
            "base": digest(a.base / "protocol.json"),
        },
    )


def grade(a):
    proto = read(a.out / "protocol.json")
    if proto["records"] != digest(a.out / "queries.jsonl") or proto["render"] != digest(
        a.root / "images" / "protocol.json"
    ):
        raise ValueError("Image-query protocol changed")
    p = None if a.controls else predictor(a, proto)
    rows = []
    for rec in proto["cases"].values():
        gid = rec["gid"]
        sid = gid.split("__")[-1]
        folder = a.dataset.joinpath(*gid.split("__"))
        name = sid + "_specification.json"
        arm = (
            10
            * yaml.safe_load((folder / (sid + "_body_measurements.yaml")).read_text())[
                "body"
            ]["arm_length"]
        )
        with TemporaryDirectory(dir=a.out) as td:
            cuts = {}
            for action in ("repair", "keep"):
                path = a.root / "candidates" / sid / action / name
                if digest(path) != rec["papers"][action]:
                    raise ValueError("Changed action")
                if action == "repair" and a.connected:
                    received = a.root / "candidates" / sid / "keep" / name
                    if digest(received) != rec["papers"]["keep"]:
                        raise ValueError("Changed source paper for connected repair")
                    path = Path(td) / "plain_connected.json"
                    edit_file(
                        received, path, arm, 1.0, absolute=True, program_bounds=True
                    )
                dest = Path(td) / (action + ".json")
                edit_file(path, dest, arm, 1.1)
                cuts[action] = (read(path), read(dest))
            for kind, truth in (("plain", 1.0), ("gather", 1.2)):
                target = a.root / "references" / sid / kind / name
                image = a.root / "images" / sid / (kind + "0.png")
                if (
                    digest(target) != rec["papers"][kind]
                    or digest(image) != rec["images"][kind]["sha"]
                ):
                    raise ValueError("Changed source target")
                clean = load_garmentcode(read(target))
                edited = load_garmentcode(native_spec(gid, folder, 1.1 * truth))
                good, bad = (
                    ("repair", "keep") if kind == "plain" else ("keep", "repair")
                )
                margins = rec["margins"][kind]
                actions = {"keep": "keep", "repair": "repair", "supplied": good}
                for m in ("visible_cloth", "luminance", "gradient"):
                    actions[m] = (
                        good if margins[m] > 0 else bad if margins[m] < 0 else "keep"
                    )
                bounds = None
                if p is not None:
                    roles = rec["roles"]
                    _, bounds = decode(
                        p[rec["images"][kind]["id"]],
                        roles,
                        [roles[k]["torso_mm"] for k in ("f", "b")],
                        2.0,
                    )
                    confident = bounds is not None and (
                        bounds[1] < 1.1 or bounds[0] > 1.1
                    )
                    actions["model_interval"] = (
                        ("repair" if bounds[1] < 1.1 else "keep")
                        if confident
                        else "unresolved"
                    )
                    actions["model_keep_fallback"] = (
                        "keep"
                        if actions["model_interval"] == "unresolved"
                        else actions["model_interval"]
                    )
                for method, choice in actions.items():
                    rep, ed = (
                        (
                            passes_cut(cuts[choice][0], clean),
                            passes_cut(cuts[choice][1], edited),
                        )
                        if choice in cuts
                        else (0, 0)
                    )
                    rows.append(
                        {
                            "block": rec["block"],
                            "rank": rec["rank"],
                            "history": kind,
                            "method": method,
                            "action": choice,
                            "lo": bounds[0]
                            if bounds and method.startswith("model")
                            else None,
                            "hi": bounds[1]
                            if bounds and method.startswith("model")
                            else None,
                            "correct": int(choice == good),
                            "repair": rep,
                            "edit": ed,
                            "joint": rep * ed,
                        }
                    )
    with a.output.open("x", newline="") as f:
        wr = csv.DictWriter(f, rows[0])
        wr.writeheader()
        wr.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="phase", required=True)
    for op in ("prepare", "grade"):
        q = sub.add_parser(op)
        for k in (
            ("base", "root", "dataset", "out")
            if op == "prepare"
            else ("root", "dataset", "out", "baseline", "output")
        ):
            q.add_argument(k, type=Path)
        if op == "grade":
            q.add_argument("--controls", action="store_true")
            q.add_argument("--connected", action="store_true")
            q.set_defaults(prefix_batches=None)
    a = p.parse_args()
    (prepare if a.phase == "prepare" else grade)(a)
