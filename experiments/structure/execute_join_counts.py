"""Decode all four cardinality treatments before accessing evaluation labels."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from audit_bundle_counts import vocabulary
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature

from experiments.structure import atomic_edges as atom
from experiments.structure import decode_atomic as old
from experiments.structure import decode_join_counts as decoder
from experiments.structure import evaluate_atomic as prev
from experiments.structure import evaluate_walk as base
from experiments.structure import join_counts as model
from sewable.gen.stitch_program import compact

FIT = "15814b33568e1c0d8540a931d3f68a97abe6dbfd1c0a608a59dbde2edefdd9f8"
FREE = "000618e3cb411de3d57a3f15f24917ec801e624b8431d0e603879ae74a0550be"
PREV = "d67f07828e366cdc58edf09256dc6003f6dd931b4c7900b3336aafaec7ec77ac"
STUDY = "join_test"
BASES = ("typed", "coupled", "bundles", "free")
NEW = ("support", "frequency", "predicted", "shift")


def load_model(net, path, sha, x):
    if digest(path) != sha:
        raise ValueError("Model drift")
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return net.eval()(x)


def menu(root):
    d = root / model.STUDY
    path = d / "all"
    fit = read(path / "done.json")
    if (
        digest(path / "done.json") != FIT
        or fit["source"] != digest(d / "protocol.json")
        or fit["menu"] != digest(path / "menu.json")
        or read(d / "protocol.json")["code"] != digest(Path(model.__file__))
    ):
        raise ValueError("Changed fit")
    return model.Contact(read(path / "menu.json")), fit


@torch.no_grad()
def execute(features, data, serial, plain, root, paired, ids):
    x, files, meta, fits, search = prev.workspace(
        features, data, serial, plain, root, paired
    )
    path = root / atom.STUDY / "all"
    if digest(path / "done.json") != FREE or digest(path / "book.json") != fits["book"]:
        raise ValueError("Different vocabulary")
    a = atom.Vocabulary(read(path / "book.json"))
    c, fit = menu(root)
    keys, vocab = vocabulary(meta)
    program = decoder.Program(a, c, dict(zip(keys, vocab, strict=True)))
    state, z = load_model(
        atom.Edges(x.size(1), a), path / "free.pt", fits["fits"]["free"]["weights"], x
    )
    raw = z.numpy()
    links = a.scores(z)[0].numpy().astype(float)
    result = load_model(
        c.net(x.size(1)), root / model.STUDY / "all/model.pt", fit["weights"], x
    )
    u, v = (r.numpy().astype(float) for r in c.split(result))
    if not np.isfinite(result.numpy()).all():
        raise ValueError("Invalid scores")
    offset = u[:, program.groups] - program.normalizers(links)
    terms = {
        "predicted": v,
        "frequency": np.broadcast_to(c.prior, v.shape),
        "shift": np.roll(v, 250, axis=0),
    }
    modes = {m: program.modes(t) for m, t in terms.items()}
    archive = root / prev.STUDY / "execute"
    if digest(archive / "all/done.json") != PREV:
        raise ValueError("Unknown previous generation")
    oldfiles = read(archive / "all/done.json")["files"]
    # The catalog is from the same 10,000 training labels, used only for membership.
    yfolder = root / "normalization_fit"
    catalog = read(yfolder / "all/done.json")
    if (
        digest(yfolder / "all/done.json") != prev.CATALOG
        or catalog["source"] != digest(yfolder / "protocol.json")
        or catalog["keys"] != meta["keys"]
        or catalog["vocab"] != meta["vocab"]
        or len(catalog["catalog"]) != 2357
    ):
        raise ValueError("Catalog mismatch")
    bank = set(map(tuple, catalog["catalog"]))

    code = {
        (keys[g], t): int(z)
        for g, t, z in zip(search.groups, search.classes, search.codes, strict=True)
    }
    for i in ids:
        j = i - 1
        prevrow = checked(archive, oldfiles, i)
        if prevrow["input"] != files[f"case_{i:03d}.json"]:
            raise ValueError("Wrong comparison image")
        plans = {m: prevrow["plans"][m] for m in BASES}
        outside = {m: prevrow["outside"][m] for m in plans}
        for m in NEW:
            bonus = offset[j] + terms[m][j] if m in terms else np.zeros_like(offset[j])
            solved = program.solve(state[j].numpy(), links[j], bonus, plans["bundles"])
            outside[m] = 0
            if "actions" in solved:
                choice = solved.pop("choice")
                solved.update(
                    old.attach(
                        a, choice, solved["actions"], solved["ids"], raw[j], False
                    )
                )
                graph = tuple(
                    code.get(
                        (
                            k,
                            int(k in choice) if len(k) == 1 else len(choice.get(k, ())),
                        ),
                        -1,
                    )
                    for k in keys
                )
                outside[m] = int(graph not in bank)
            plans[m] = solved
        if "score" in plans["support"] and not (
            plans["bundles"]["score"] - 1e-5
            <= plans["support"]["score"]
            <= plans["free"]["score"] + 1e-5
        ):
            raise ValueError("Non-nested score")
        yield {
            "rank": i,
            "input": prevrow["input"],
            "plans": plans,
            "outside": outside,
            "modes": {m: t[j].tolist() for m, t in modes.items()},
            "contact": (u[j] > 0).astype(int).tolist(),
        }


def protocol(paired):
    return {
        "code": digest(Path(__file__)),
        "model": digest(Path(model.__file__)),
        "decoder": digest(Path(decoder.__file__)),
        "previous": PREV,
        "fit": FIT,
        "free": FREE,
        "parent": digest(Path(prev.__file__)),
        "core": digest(Path(old.__file__)),
        "atom": digest(Path(atom.__file__)),
        "spec": digest(model.SPEC),
        "paired": digest(paired / "paired.json"),
        "catalog": prev.CATALOG,
        "helpers": signature(
            (
                "plan_typed_links",
                "audit_bundle_counts",
                "boundary_bundles",
                "read_bundle_roles",
                "anonymous_pattern",
                "train_typed_links",
                "grade_typed_links",
                "grade_conditional_links",
                "propose_bundle_graphs",
                "decode_boundary_bundles",
                "audit_ordered_instructions",
                "score_coupled_images",
                "stitch_topology",
                "score_stitch_program",
                "score_rule_recovery",
                "cluster_plan_rules",
                "audit_realized_graphs",
            )
        ),
    }


def run(features, data, serial, plain, root, paired, first):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out = root / STUDY / "execute"
    out.mkdir(exist_ok=True, parents=True)
    ids = PILOT if first else range(1, 501)
    part = "first" if first else "all"
    stamp = protocol(paired)
    stream = execute(features, data, serial, plain, root, paired, ids)
    if first:
        record_json(out / "protocol.json", stamp)
    else:
        base.check(out, "first")
        if read(out / "protocol.json") != stamp:
            raise ValueError("Protocol drift")

    source = digest(out / "protocol.json")
    saved = {}

    for i, r in zip(ids, stream, strict=True):
        if i != r["rank"]:
            raise ValueError("Missing rank")
        if i % 100 == 0:
            print("execute", i, flush=True)
        obj = json.loads(compact({**r, "source": source}))
        p = out / f"case_{i:03d}.json"
        if not first and i in PILOT:
            if read(p) != obj:
                raise ValueError("Drift at rank " + str(i))
        else:
            record_json(p, obj)
        saved[p.name] = digest(p)
    finish(out, part, saved, {})
    print("execute", part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "root", "paired"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
