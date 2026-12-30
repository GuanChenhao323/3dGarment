"""Trace representation ceilings separately from prediction on unseen contacts."""

import argparse
from pathlib import Path

import audit_dictionary_limit as limit
import audit_dictionary_numbers as numbers
import audit_dictionary_scale as scale
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from predict_stitch_program import digest, read

from experiments.structure import boundary_command_support as menu
from experiments.structure import connectivity_geometry as geo
from experiments.structure import grade_linked_layouts as lists

store = geo.store
SPEC = Path("docs/contact-dictionary.md")
STUDY = "contact_dictionary"
CONTACT = geo.base.STUDY
SOURCE = geo.ARCHIVES[CONTACT]
MENU = "cded370bc7968e379062b125f56315a72ceda6555f462291b5889532e03ffdd0"
DICTIONARY = {
    "typed_vocabulary_limit": (limit, numbers.PARENT),
    "typed_dictionary_numbers": (numbers, scale.PARENT),
    "dictionary_scale": (
        scale,
        "6bdc488ab5c82a3702fa99efc5b2f016373ac1066e9782e54d489ad3ec589530",
    ),
}


def levels(directed, observed, grid):
    if any(x not in range(5) for x in (directed, observed, grid)):
        raise ValueError("Unresolved search")
    if (
        len({x == 4 for x in (directed, observed, grid)}) > 1
        or (grid and directed < 3)
        or (observed >= 3 and not grid)
        or (grid and not observed)
    ):
        raise ValueError("Inconsistent numerical support")
    return {
        "order": int(directed >= 1),
        "kind": int(directed >= 2),
        "donor": int(directed >= 3),
        "median": int(grid >= 4),
        "bits3": int(grid >= 3),
        "bits5": int(grid >= 2),
        "shared": int(grid >= 1),
        "range": int(observed >= 1),
    }


def checks(q, scores, mode):
    exact = mode == "exact"
    ordered = scores["exact" if exact else "oriented"]
    full = scores["exact_full" if exact else "full"]
    if full > min(ordered, q["median"]) or ordered > q["order"]:
        raise ValueError("Exceeded dictionary")
    return {"signed": ordered, "emitted": full, "eligible": ordered * q["median"]}


def evaluate(i, items, sig, archives):
    s, b, *later = items
    key = menu.pred.STUDY
    if s["input"][key] != b["input"][key]:
        raise ValueError("Different Joint")
    name = f"case_{i:03d}.json"
    link = {k: v[1][name] for k, v in archives.items()}
    d, n, c = [checked(*v, i) for v in archives.values()]
    if (
        n["input"] != link["typed_vocabulary_limit"]
        or c["input"] != link["typed_dictionary_numbers"]
    ):
        raise ValueError("Changed dictionary pairing")
    if any(s[t] != row[t] for row in (b, d, n, c, *later) for t in ("novel", "unseen")):
        raise ValueError("Changed row")
    category = geo.subset(s["results"]["training"])
    if later:
        (g,) = later
        if g["input"][key] != s["input"][key]:
            raise ValueError("List mismatch")
    caps = {}
    preds = {}
    for mode in ("exact", "sewn"):
        a, x, y = [r["result"][mode]["level"] for r in (d, n, c)]
        if c["parent"][mode] != x or n["roles"][mode] != int(a >= 3):
            raise ValueError("Parent level drift")
        q = caps[mode] = levels(a, x, y)
        if later:
            preds[mode] = {k: checks(q, g["results"][k], mode) for k in lists.ARMS}
    initial, bundle, _ = b["levels"]
    if not 0 <= initial <= bundle <= d["result"]["sewn"]["level"] or bool(
        initial
    ) != bool(s["results"]["joint"]["oriented"]):
        raise ValueError("Wrong menu")
    if later and int(initial == 4) != preds["sewn"]["joint"]["emitted"]:
        raise ValueError("Joint changed")
    fixed = {
        f"{label}_{field}": int(v >= j)
        for label, v in (("joint", initial), ("bundle", bundle))
        for j, field in enumerate(("order", "kind", "donor", "full"), 1)
    }
    return {
        "category": category,
        "novel": s["novel"],
        "unseen": s["unseen"],
        "ancestors": link,
        "caps": caps,
        "fixed": fixed,
        "lists": preds,
    }


def tables(rows):
    out = []
    fixed = []
    covers = []
    for g, n in {**geo.GROUPS, "unseen": 111}.items():
        sub = [r for r in rows if g == "all" or r["category"] == g or r.get(g, False)]
        if len(sub) != n:
            raise ValueError("Wrong cohort")
        fixed.append(
            {
                "group": g,
                "n": n,
                **{k: sum(r["fixed"][k] for r in sub) for k in sub[0]["fixed"]},
            }
        )
        for mode in ("sewn", "exact"):
            out.append(
                {
                    "group": g,
                    "mode": mode,
                    "n": n,
                    **{
                        m: sum(r["caps"][mode][m] for r in sub)
                        for m in sub[0]["caps"][mode]
                    },
                }
            )
            if rows[0]["lists"]:
                for k in lists.ARMS:
                    covers.append(
                        {
                            "group": g,
                            "mode": mode,
                            "arm": k,
                            "n": n,
                            **{
                                m: sum(r["lists"][mode][k][m] for r in sub)
                                for m in ("signed", "eligible", "emitted")
                            },
                        }
                    )
    return (
        {"contact_dictionary_lists.csv": covers}
        if covers
        else {"contact_dictionary.csv": out, "contact_fixed_menu.csv": fixed}
    )


def run(root, paired, refs, receipt, full, published):
    cfg, m = menu.check(root, paired, refs)
    bank = root / "typed_fit/all/done.json"
    a = read(bank)
    if digest(bank) != scale.ORIGINAL or any(
        m[k] != a[k] for k in ("keys", "vocab", "bank", "parent", "width")
    ):
        raise ValueError("Different bank")
    files = {}
    for k, (script, h) in DICTIONARY.items():
        path = root / k
        info, index = inputs(path, "all", Path(script.__file__).stem)
        if digest(path / "all/done.json") != h or info["sources"][-1] != scale.ORIGINAL:
            raise ValueError("Stale parent")
        if k == "typed_vocabulary_limit" and any(
            info[t] != cfg[t] for t in ("paired", "refs")
        ):
            raise ValueError("Population mismatch")
        files[k] = (path, index)
    arc = {CONTACT: SOURCE, menu.STUDY: MENU}
    study = STUDY
    if receipt:
        study += "_lists"
        src = read(root / lists.STUDY / "protocol.json")
        if src["code"] != digest(Path(lists.__file__)) or any(
            src[t] != cfg[t] for t in ("paired", "refs")
        ):
            raise ValueError("Different list study")
        arc[lists.STUDY] = receipt
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "archives": arc,
        "dictionary": {k: h for k, (_, h) in DICTIONARY.items()},
        "bank": menu.pred.dec.FIT,
        "modules": [digest(Path(m.__file__)) for m in (geo, store, lists, menu)],
        "refs": cfg["refs"],
        "paired": cfg["paired"],
    }
    if full:
        store.old.base.check(root / study, "first")
    store.stage(
        root,
        study,
        tag,
        full,
        published,
        lambda i, items, sig: evaluate(i, items, sig, files),
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("--receipt")
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
