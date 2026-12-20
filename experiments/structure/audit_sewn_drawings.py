"""Decompose sealed losses by address fallback and correspondence completeness."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from check_plan_evidence import render
from compare_visible_repairs import pair
from direct_gather_mode import finish
from fit_stitch_address_table import config
from paired8_transfer import load_sources, reference
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from project_agreed_values import get
from project_stitch_addresses import ARMS
from score_rule_recovery import agreement, expected

from experiments.structure import evaluate_walk as base
from experiments.structure import paired_walk
from experiments.structure import sewn_addresses as core
from experiments.structure.augment_sewn import archive
from sewable.gen.stitch_program import expand

EXEC = "77691e0231df8d004b24ba679c8395c3bf527565c3bf87f6109d675d4590500f"
GRADE = "e84c02124d2eb2e40778715b7d6df51aee416e9a6bf26b49d347e71ed66610af"
SPEC = Path("docs/sewn-address-failures.md")
LEVELS = ("sized", "named", "word", "default")
FIELDS = (
    "changed",
    "unmatched",
    "role_gain",
    "role_loss",
    "gain",
    "loss",
    "add_non_equal",
    "drop_non_equal",
)
ENDPOINTS = ("joint", "harm", "repair", "t1_fail", "correct", "full_rule")


def level(choices, bank):
    return next(
        (LEVELS[j] for j, key, _, tie in choices if not tie and key in bank[j]),
        "default",
    )


def inspect_case(text, item, pred, initial, y, target, banks):
    if pred is None:
        if "invalid" not in item or not y["named"]["generation_rejected"]:
            raise ValueError("Rejection drift")
        return {"stratum": "rejected", "changes": []}
    g = paired_walk.shell(json.loads(text))
    result = core.decisions(g, banks)["votes"]
    g["meta"] = {"n_stitches": len(g["stitches"]), "n_panels": len(g["panels"])}
    levels = {}
    ops = {}
    for m, context in core.contexts(g).items():
        levels[m] = [level(keys, banks[m]) for keys in paired_walk.named_keys(context)]
        if [levels[m].count(x) for x in LEVELS] != result[m]["levels"]:
            raise ValueError("Address drift")
        ops[m] = sorted(expand(g, result[m]["ops"]), key=lambda op: pair(*op[1:3]))
    if (
        ops["named"] != get(item, "procedure")["operations"]
        or ops["ordinal"] != pred["root"]["ops"]
    ):
        raise ValueError("Vote drift")
    lookup = {m: {pair(*op[1:3]): op for op in vals} for m, vals in ops.items()}
    changes = []
    check = Counter()
    for i, ((x, w, _), link) in enumerate(zip(g["stitches"], initial, strict=True)):
        key = pair(x, w)
        a, b = (lookup[m][key] for m in core.READERS)
        s = {
            "from": levels["named"][i],
            "to": levels["ordinal"][i],
            "changed": 1,
            "add_non_equal": int(a[0] == "seam_equal" and b[0] != "seam_equal"),
            "drop_non_equal": int(b[0] == "seam_equal" and a[0] != "seam_equal"),
        }
        if link["source"] == "gt_match":
            u, v = link["gt"]
            kind, donor, value, length = target[pair(u, v)]
            side = tuple(x if tuple(u) == donor else w)
            aa, bb = [agreement(kind, value, length, op, side) for op in (a, b)]
            for k, prefix in (("side", "role_"), ("three", "")):
                delta = bb.get(k, 0) - aa.get(k, 0)
                s[prefix + "gain"] = int(delta > 0)
                s[prefix + "loss"] = int(delta < 0)
                check["named", k] += aa.get(k, 0)
                check["ordinal", k] += bb.get(k, 0)
        elif link["source"] == "unmatched":
            s["unmatched"] = 1
        else:
            raise ValueError("Unexpected source")
        if a != b:
            changes.append(s)
    for m in core.READERS:
        if (check[m, "side"], check[m, "three"]) != (y[m]["side"], y[m]["correct"]):
            raise ValueError("Different correspondence or grade")
    return {
        "stratum": "complete" if y["named"]["complete"] else "incomplete",
        "changes": changes,
    }


def tables(rows):
    counts = []
    effects = []
    for a in ARMS:
        kinds = defaultdict(Counter)
        for rec in rows:
            for x in rec[a]["changes"]:
                kinds[x["from"], x["to"]].update({k: x.get(k, 0) for k in FIELDS})
        for (before, after), c in sorted(kinds.items()):
            counts.append({"arm": a, "before": before, "after": after, **c})
        for key in ("complete", "incomplete", "rejected"):
            sub = [r[a] for r in rows if r[a]["stratum"] == key]
            s = Counter()
            for rec in sub:
                for x in rec["changes"]:
                    s.update({k: x.get(k, 0) for k in FIELDS})
            z = {
                m + "_" + k: sum(r["scores"][m][k] for r in sub)
                for m in core.READERS
                for k in ENDPOINTS
            }
            if z["ordinal_correct"] - z["named_correct"] != s["gain"] - s["loss"]:
                raise ValueError("Missing losses")
            effects.append(
                {
                    "arm": a,
                    "stratum": key,
                    "n": len(sub),
                    **{k: s[k] for k in FIELDS},
                    **z,
                }
            )
    return {"slotloss_levels.csv": counts, "slotloss_maps.csv": effects}


def run(val, adr, root, paired, refs, first, published):
    private(root)
    if first and published:
        raise ValueError("No pilot export")
    pred = archive(root, "slot_drawings/execute", EXEC)
    grade = archive(root, "slot_drawings/grade", GRADE)
    hashes, source, _, _, texts, truth = load_sources(val, adr, refs)
    stamp = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "execute": EXEC,
        "grade": GRADE,
        "inputs": hashes,
        "training": config(paired),
        "refs": digest(refs),
        "modules": [digest(Path(m.__file__)) for m in (base, core, paired_walk)],
    }
    out = root / "slot_losses"
    out.mkdir(exist_ok=True)
    if first:
        record_json(out / "protocol.json", stamp)
    else:
        base.check(out, "first")
        if stamp != read(out / "protocol.json"):
            raise ValueError("Protocol drift")
    if published:
        base.check(out, "all")
    banks, _ = core.fit(g for _, _, g in base.rows(paired, "program", 0, 10000))
    h = digest(out / "protocol.json")
    saved = {}
    rows = []
    for i in range(1, 9 if first else 501):
        d, g, sig = source(i)
        p = pred(i)
        b = grade(i)
        if p["input"] != sig["draw8"] or b["input"] != sig:
            raise ValueError("Wrong draft")
        target = expected(*reference(truth[i - 1]))
        row = {"rank": i, "source": h}
        for a in ARMS:
            y = b[a]["scores"]
            audit = inspect_case(
                texts[a][i - 1],
                d["drawings"][a],
                p[a]["reader"],
                g["proof"][a].get("initial", []),
                y,
                target,
                banks,
            )
            row[a] = {
                **audit,
                "scores": {m: {k: y[m][k] for k in ENDPOINTS} for m in core.READERS},
            }
        f = out / f"case_{i:03d}.json"
        if published or not first and i <= 8:
            if read(f) != row:
                raise ValueError("Changed cases")
        else:
            record_json(f, row)
        saved[f.name] = digest(f)
        rows.append(row)
    summary = {} if first else tables(rows)
    part = "first" if first else "all"
    if not published:
        finish(out, part, saved, summary)
    for k, v in summary.items():
        f = out / part / k
        if (
            render(v) != f.read_bytes()
            or published
            and f.read_bytes() != Path("reports", k).read_bytes()
        ):
            raise ValueError("Table drift")
        print(k, digest(f))
    print(part, digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "adr", "root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
