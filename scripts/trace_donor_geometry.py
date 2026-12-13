"""Trace original gather dimensions with and without supplied topology."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from anonymous_pattern import SCALE, decode_rule, draw, supervision
from audit_stitch_novelty import records
from compare_donor_fidelity import addresses
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_anonymous import trajectory
from predict_inverse_gather import prior
from predict_pair_readout import heads
from predict_receiver import load
from predict_stitch_program import digest, read, record_json
from probe_mate_length import curve
from score_stitch_program import parse_output
from seam_fragments import signature
from train_pair_readout import backbone, encode
from train_stitch_vertex import combine, features, links

from sewable.gen.stitch_program import compact, expand
from sewable.gen.train import target_of


@torch.no_grad()
def given(tokens, net, x, models, decoder):
    h, k, v = encode(net, x, trajectory(tokens)[None], torch.tensor([len(tokens)]))
    (feat, sides), logits, mask = features(h[0], k[0], v[0], tokens, models)
    idx, nxt, *_ = links(tokens)
    a = idx[:, :2].flatten()
    edges = (mask.long().cumsum(0) - 1)[torch.stack([a, nxt[a]], 1)]
    z = combine(feat, sides, "paired")
    xy, _, amount = decoder(z, edges, logits["program"], False)
    out = v[0].clone()
    out[mask, :2] = xy
    g, _ = draw(
        tokens, k[0].argmax(1).tolist(), np.sinh(out.numpy().astype(float)) * SCALE
    )
    return g, [decode_rule(t) for t in logits["program"].numpy()], amount.tolist()


def dimensions(edge):
    return [float(edge.length()), float(np.linalg.norm(edge.pts[-1] - edge.pts[0]))]


def size(g):
    return [(p["name"], len(p["edges"])) for p in g["panels"]]


def free(base, old, anon, orig):
    d = base["independent"]["drawing"]
    if d["status"] != "ok":
        return {}, False
    obj = d["geometry"]
    p = parse_output(compact(obj), "geometry")[0]
    tr = old["proof"]["independent"]["initial"]
    targets = {tuple(v[1]): v for v in tr["ops"] if v[0] == "gather"}
    mapping = addresses(p, tr)
    exact = size(obj) == size(anon) and obj["stitches"] == anon["stitches"]
    lut = {
        x["name"]: y["name"]
        for x, y in zip(anon["panels"], orig["panels"], strict=True)
    }
    found = {}
    for v in expand(obj, base["rules"]["independent"]):
        a, b = map(tuple, v[1:3])
        if v[0] != "gather" or a not in targets:
            continue
        t = targets[a]
        if tuple(t[2]) != b:
            raise ValueError("Changed receiver")
        key = (mapping[a], mapping[b])
        if key in found:
            raise ValueError("Duplicate match")
        stable = exact and key == ((lut[a[0]], a[1]), (lut[b[0]], b[1]))
        found[key] = {
            "stable": stable,
            "free": [dimensions(p.edge(a)), dimensions(p.edge(b))],
            "ratio": t[3],
        }
    return found, exact


def case(obj, base, old, probe, archived, net, x, models, decoder):
    g, t, _, _, _, order, codes = supervision(obj)
    known, roles, amount = given(t, net, x, models, decoder)
    if (
        roles != probe["pred"]["aligned"]["roles"]
        or amount != probe["pred"]["aligned"]["independent"]
    ):
        raise ValueError("Action replay differs")
    found, exact = free(base, old, g, obj)
    if exact and known != base["independent"]["drawing"]["geometry"]:
        raise ValueError("Equal topology but different generated geometry")
    lut = {
        x["name"]: y["name"] for x, y in zip(g["panels"], obj["panels"], strict=True)
    }
    panels = [{p["name"]: p for p in r["panels"]} for r in (g, known)]
    items = []
    for i, (j, (a, b, _)) in enumerate(zip(order, g["stitches"], strict=True)):
        c = codes[j]
        if not c or c[0] != "gather":
            continue
        ends = (a, b) if c[1] == 0 else (b, a)
        key = tuple((lut[k], e) for k, e in ends)
        ref, drawn = [[dimensions(curve(p[k], e)) for k, e in ends] for p in panels]
        item = {
            "slot": i,
            "modal": round(c[2], 5) == 1.1,
            "role": bool(roles[i] and roles[i][:2] == c[:2]),
            "ref": ref,
            "given": drawn,
        }
        if key in found:
            item.update(found.pop(key))
            if item["ratio"] != c[2] or (
                item["stable"]
                and (
                    not item["role"]
                    or not np.allclose(drawn, item["free"], atol=1e-5, rtol=0)
                )
            ):
                raise ValueError("Directed match failed")
        items.append(item)
    # The earlier table used the generated stitch order. Compare as multisets.
    observed = sorted(
        (
            r["modal"],
            *[round(e[0] - f[0], 5) for e, f in zip(r["free"], r["ref"], strict=True)],
        )
        for r in items
        if "free" in r
    )
    expected = sorted(
        (r["modal"], *[round(v, 5) for v in r["error"][0]]) for r in archived["items"]
    )
    if found or observed != expected:
        raise ValueError("Different donor cohort")
    return items


def summary(rows):
    table = []
    delta = []
    for modal in (False, True):
        blocks = [
            (r["rank"], t) for r in rows for t in r["items"] if t["modal"] == modal
        ]
        matched = [v for v in blocks if "free" in v[1]]
        for scope, chunk in (
            ("all", blocks),
            ("role", [v for v in blocks if v[1]["role"]]),
            ("matched", matched),
            ("stable", [v for v in matched if v[1]["stable"]]),
            ("remaining", [v for v in matched if not v[1]["stable"]]),
        ):
            if not chunk:
                continue
            ids = np.unique([i for i, t in chunk], return_inverse=True)[1]
            n = int(ids.max()) + 1
            weights = (
                np.random.default_rng(1212)
                .multinomial(n, np.ones(n) / n, 10000)
                .astype(float)
            )
            den = weights @ np.bincount(ids)
            meta = {
                "n": len(rows),
                "scope": scope,
                "subset": "modal" if modal else "other",
                "designs": n,
                "seams": len(chunk),
            }

            def boot(x, weights=weights, ids=ids, den=den):
                return (weights @ np.bincount(ids, weights=x)) / den

            for j, side in enumerate(("donor", "receiver")):
                known = None
                for method in (
                    ("given", "free") if scope not in ("all", "role") else ("given",)
                ):
                    ref = np.array([t["ref"][j] for _, t in chunk])
                    pred = np.array([t[method][j] for _, t in chunk])
                    error, chord = (pred - ref).T
                    lo, hi = np.percentile(boot(error), [2.5, 97.5])
                    table.append(
                        {
                            **meta,
                            "metric": side,
                            "method": method,
                            "target_um": round(ref[:, 0].mean() * 1000),
                            "bias_um": round(error.mean() * 1000),
                            "lo": round(1000 * lo),
                            "hi": round(1000 * hi),
                            "mae_um": round(abs(error).mean() * 1000),
                            "chord_um": round(chord.mean() * 1000),
                            "bend_um": round((error - chord).mean() * 1000),
                            "short": int((error < -3).sum()),
                            "long": int((error > 3).sum()),
                        }
                    )
                    if known is None:
                        known = error
                    else:
                        for k, d in (
                            ("bias", error - known),
                            ("mae", abs(error) - abs(known)),
                        ):
                            lo, hi = np.percentile(boot(d), [2.5, 97.5])
                            delta.append(
                                {
                                    **meta,
                                    "metric": side,
                                    "method": k,
                                    "free_minus_given_um": round(1000 * d.mean()),
                                    "lo": round(1000 * lo),
                                    "hi": round(1000 * hi),
                                }
                            )
    if len(rows) == 500:
        x = {
            (v["subset"], v["scope"], v["method"]): v
            for v in table
            if v["metric"] == "donor"
        }
        r = x["other", "matched", "free"]
        if (
            r["seams"],
            r["bias_um"],
            r["mae_um"],
            x["other", "all", "given"]["seams"],
            x["modal", "matched", "free"]["seams"],
        ) != (711, -35357, 51261, 2463, 117):
            raise ValueError("Wrong replay")
    return {"summary.csv": table, "pairs.csv": delta}


def run(
    features_path,
    data,
    serial,
    plain,
    relations,
    paired,
    fit,
    probe,
    base,
    grade,
    fidelity,
    out,
    first,
):
    part = "first" if first else "all"
    n = 8 if first else 500
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features_path, data, serial, plain, "val")
    models = heads(relations, plain, cfg)
    heads_, tiny = load(fit, cfg, plain, relations, first)
    _, bf = prior(base)
    pm, pf = inputs(probe, "all", "probe_receiver_context")
    _, gf = inputs(grade, "all", "grade_receiver")
    fm, ff = inputs(fidelity, part, "compare_donor_fidelity")
    src = paired / "program.val.jsonl"
    if (
        tiny
        or not cfg["paired"] == pm["paired"] == digest(paired / "paired.json")
        or read(paired / "paired.json")["val"]["program"]["sha256"] != digest(src)
        or fm["baseline"] != digest(grade / "all/done.json")
        or pm["fit"] != digest(fit / "done.json")
        or not out.resolve().is_relative_to(Path.home().resolve())
    ):
        raise ValueError("Changed source")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "probe_receiver_context",
                    "compare_donor_fidelity",
                    "anonymous_pattern",
                    "predict_receiver",
                    "probe_mate_length",
                    "train_stitch_vertex",
                )
            ),
            "paired": cfg["paired"],
            "fit": pm["fit"],
            "probe": digest(probe / "all/done.json"),
            "base": digest(base / "all/done.json"),
            "fidelity": digest(fidelity / "protocol.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    record_json(
        out / f"input_{part}.json",
        {"source": stamp, "input": digest(fidelity / part / "done.json")},
    )
    rows = []
    files = {}
    for i, v in enumerate(records(src), 1):
        if i > n:
            break
        path = out / f"case_{i:03d}.json"
        b, o, r, s = [
            checked(root, seal, i)
            for root, seal in ((base, bf), (grade, gf), (probe, pf), (fidelity, ff))
        ]
        if o["input"] != bf[path.name]:
            raise ValueError("Unpaired")
        items = case(
            json.loads(target_of(v)),
            b,
            o,
            r,
            s,
            net,
            x[i - 1 : i],
            models,
            heads_["independent"],
        )
        row = {"source": stamp, "rank": i, "input": ff[path.name], "items": items}
        record_json(path, row)
        rows.append(row)
        files[path.name] = digest(path)
        if i % 100 == 0:
            print(i, flush=True)
    if len(rows) != n:
        raise ValueError("Lost design")
    finish(out, part, files, summary(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features_path",
        "data",
        "serial",
        "plain",
        "relations",
        "paired",
        "fit",
        "probe",
        "base",
        "grade",
        "fidelity",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
