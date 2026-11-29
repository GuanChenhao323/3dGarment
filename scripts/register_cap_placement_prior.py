"""Register a sleeve-placement test without inspecting alternative repairs or outcomes."""

import argparse
from collections import Counter
from pathlib import Path

import yaml
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from probe_program_cap_ambiguity import canonical
from sewable.core.pattern import load_garmentcode
from transfer_sleeve_witnesses import cap_edges


def classify(dataset, gid):
    folder = dataset.joinpath(*gid.split("__"))
    sid = folder.name
    spec = folder / (sid + "_specification.json")
    cut = load_garmentcode(read(spec))
    caps = list(cap_edges(canonical(cut)).values())
    if len(caps) != 4:
        return "missing_four_interfaces", {}
    if any(cut.edge(s).kind not in ("line", "quadratic", "cubic") for s, _ in caps):
        return "unsupported_cap_curve", {}
    if any(cut.edge(t).length() <= 0 or cut.edge(s).length() <= cut.edge(t).length() + 1e-6 for s, t in caps):
        return "no_bilateral_geometric_excess", {}
    params = folder / (sid + "_design_params.yaml")
    design = yaml.safe_load(params.read_text())["design"]
    left = design["left"] if design["left"]["enable_asym"]["v"] else design
    declared = [d["sleeve"]["connect_ruffle"]["v"] for d in (left, design)]
    if min(declared) <= 1:
        return "no_declared_bilateral_gather", {}
    return "eligible", {"spec_hash": digest(spec), "design_hash": digest(params),
                        "declared_left_right": declared,
                        "ratios": [cut.edge(s).length() / cut.edge(t).length() for s, t in caps]}


def run(a):
    prior = set()
    for path in a.exclude:
        old = read(path)
        prior.update(old["exploratory"] + old["heldout"])
    ids = [item.split(":")[0] for item in read(a.source)["ids"]]
    if len(ids) != len(set(ids)):
        raise ValueError("Non-unique source designs")
    status, native = {}, {}
    for gid in ids:
        if gid in prior:
            status[gid] = "prior_anchor_case"
            continue
        status[gid], details = classify(a.dataset, gid)
        if status[gid] == "eligible":
            native[gid] = details
    a.out.parent.mkdir(parents=True, exist_ok=True)
    record_json(a.out, {"source": digest(a.source), "exclude_protocols": [digest(x) for x in a.exclude],
                        "prior_count": len(prior), "pool": len(ids), "counts": dict(Counter(status.values())),
                        "status": status, "cases": list(native), "native": native,
                        "primary": "both fault histories recover the native source; count missing exact pairs as failures",
                        "contrast": "guide score alone versus guide then adjacent seam then upper; round to 8 decimals",
                        "secondary": "correct individual histories on donors with both exact pairs"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "dataset", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--exclude", required=True, nargs="+", type=Path)
    run(parser.parse_args())
