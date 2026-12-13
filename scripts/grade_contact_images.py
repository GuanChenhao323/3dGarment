"""Use verified reference graphs and independent prefix replay to audit each proposal."""

import argparse
from collections import Counter
from pathlib import Path

from audit_external_search import linear
from contact_vocabulary import contacts
from direct_gather_mode import finish
from draw_external_fronts import FAMILIES, SAMPLE, N
from fit_contact_images import METHODS
from predict_contact_order import SOURCES
from predict_stitch_program import digest, read, record_json
from propose_contact_images import fitted
from score_anonymous_beam import shape
from seam_fragments import signature
from trace_panel_search import survival

LIMITS = (1, 8, 64)


def metrics(idx, hits, limit):
    if len(idx) != 64 or len(set(idx)) != 64:
        raise ValueError("Incorrect budget")
    picked = set(idx[:limit])
    seen = picked.intersection(hits)
    return {
        "hit": int(bool(seen)),
        "unique": len(seen),
        "instances": sum(hits[k] for k in seen),
        "all_types": int(len(seen) == len(hits) and len(hits) > 0),
    }


def tables(rows):
    summary = []
    changes = []
    for arm in SOURCES:
        for group in ("all",) if arm == "internal" else ("all", *FAMILIES):
            part = [
                r
                for r in rows
                if r["input"] == arm and (group == "all" or r["family"] == group)
            ]
            base = {"support": group, "input": arm, "n": len(part)}
            for limit in LIMITS:
                for m in METHODS:
                    vals = [v["scores"][m][str(limit)] for v in part]
                    summary.append(
                        {
                            **base,
                            "method": m,
                            "budget": limit,
                            **{
                                k: sum(r["capacity"][k] for r in part)
                                for k in part[0]["capacity"]
                            },
                            **{k: sum(x[k] for x in vals) for k in vals[0]},
                        }
                    )
                    if m != "image":
                        for k in ("hit", "unique"):
                            d = [
                                v["scores"]["image"][str(limit)][k] - u[k]
                                for v, u in zip(part, vals, strict=True)
                            ]
                            changes.append(
                                {
                                    **base,
                                    "control": m,
                                    "budget": limit,
                                    "metric": k,
                                    "gain": sum(z > 0 for z in d),
                                    "loss": sum(z < 0 for z in d),
                                    "tie": d.count(0),
                                    "total": sum(d),
                                }
                            )
    return {"scores.csv": summary, "moves.csv": changes}


def run(fit, audit, pred, out, first):
    part = "first" if first else "all"
    _, _, v = fitted(fit)
    keys = {bytes.fromhex(k): i for i, k in enumerate(v["keys"])}
    a, b = [read(d / "protocol.json") for d in (audit, pred)]
    pa = read(audit / "all/done.json")
    pb = read(pred / part / "done.json")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or a["source"][1:3] != b["external"]
        or b["fit"] != digest(fit / "all/done.json")
        or a["paired"] != b["paired"]
        or pa["source"] != digest(audit / "protocol.json")
        or pb["source"] != digest(pred / "protocol.json")
        or b["code"] != digest(Path(__file__).with_name("propose_contact_images.py"))
        or a["helpers"] != signature(a["helpers"])
        or b["helpers"] != signature(b["helpers"])
    ):
        raise ValueError("Study changed")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "contact_vocabulary",
                    "trace_panel_search",
                    "audit_external_search",
                    "score_anonymous_beam",
                )
            ),
            "audit": digest(audit / "all/done.json"),
            "pred": pb["source"],
        },
    )
    stamp = digest(out / "protocol.json")
    if not first:
        pilot = read(out / "first/done.json")
        if pilot["source"] != stamp:
            raise ValueError("Pilot required")
    records = []
    files = {}
    for arm in SOURCES:
        width = 8 if arm == "internal" else N
        for j in range(width if first else N * SAMPLE):
            name = f"{arm}_{j + 1:03d}.json"
            if (
                digest(audit / name) != pa["files"][name]
                or digest(pred / name) != pb["files"][name]
            ):
                raise ValueError("Changed prediction")
            u, p = [read(d / name) for d in (audit, pred)]
            if (
                u["arm"] != arm
                or p["input"] != arm
                or not u["rank"] == p["rank"] == j + 1
                or u["source"] != pa["source"]
                or p["source"] != pb["source"]
            ):
                raise ValueError("Unpaired")
            g = shape([z[0] for z in u["steps"]])
            actual = Counter(k for k, w in contacts(g))
            hits = {keys.get(k, -1 - i): n for i, (k, n) in enumerate(actual.items())}
            for k in hits:
                if (
                    k >= 0
                    and not survival(g, linear(bytes.fromhex(v["prefix"][k])))["panel2"]
                ):
                    raise ValueError("Witness did not replay")
            if any(i < 0 or i >= len(keys) for m in METHODS for i in p["picks"][m]):
                raise ValueError("Unknown class")
            known = [k for k in hits if k >= 0]
            row = {
                "source": stamp,
                "input": arm,
                "family": u["family"],
                "target": pa["files"][name],
                "blind": pb["files"][name],
                "capacity": {
                    "types": len(hits),
                    "contacts": sum(hits.values()),
                    "supported": len(known),
                    "available": sum(hits[k] for k in known),
                    "possible": int(bool(known)),
                },
                "scores": {
                    m: {str(n): metrics(p["picks"][m], hits, n) for n in LIMITS}
                    for m in METHODS
                },
            }
            dest = out / name
            if not first and j < width:
                if digest(dest) != pilot["files"][name] or read(dest) != row:
                    raise ValueError("Pilot changed")
            else:
                record_json(dest, row)
            records.append(row)
            files[name] = digest(dest)
        print(arm, len(records), flush=True)
    if len(files) != len(pb["files"]):
        raise ValueError("Dropped designs")
    finish(out, part, files, tables(records))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("fit", "audit", "pred", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
