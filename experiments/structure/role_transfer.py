"""Cross geometric transfers with the signed preconstruction gather mask."""

import argparse
from collections import Counter
from pathlib import Path

from experiments.structure import plan_matched_exchange as masks
from experiments.structure import predict_paired_roles as ce
from experiments.structure import projected_match_cross as cross

model = cross.model
old = cross.old
prev = cross.prev
audit = cross.audit
STUDY = "role_transfer"
SPEC = Path("docs/role-transfer.md")
ARCHIVES = {
    cross.STUDY: "92c139b4a8ad414a3e650cc48c242344b9d901bcf2c9b74d30d3f3900e356e32",
    prev.STUDY: cross.SOURCE,
    masks.STUDY: "0fbb8bb76dcd8ff0dbaa7d21a038b1bb469cb32b739b7d304ac53a2d093ee927",
    ce.STUDY: "f29f7ffe125b9e91cfbe9d9fd60a67d78ea5fb3a4d24fd865155e31de6bc26fa",
}
KINDS = ("extra_plain", "extra_ease", "useful")
ROLES = ("missing", "non_gather", "same_donor", "opposite")
ERRORS = ("correct", "false", "miss", "reverse")


def role(code):
    if not code:
        return 0
    if code[0] != "gather" or code[1] not in (0, 1):
        raise ValueError("Unexpected role")
    return code[1] + 1


def target(op, x, y):
    if op[0] != "gather":
        return 0
    return 1 + [tuple(x), tuple(y)].index(tuple(op[1]))


def error(t, r):
    if t == r:
        return "correct"
    if not t:
        return "false"
    return "miss" if not r else "reverse"


def compare(kind, original, changed, wanted, mask):
    if kind != "useful" and (wanted or not original):
        raise ValueError("Not a false gather")
    if kind == "useful" and not wanted:
        raise ValueError("Not a required gather")
    ref = (
        "missing"
        if mask is None
        else "non_gather"
        if mask == 0
        else "same_donor"
        if mask == original
        else "opposite"
    )
    return {
        "kind": kind,
        "mask": ref,
        "original_ok": int(wanted == original),
        "ce_ok": int(wanted == changed),
        "removed": int(bool(original) and not changed),
        "switched": int(bool(original and changed) and changed != original),
    }


def evaluate(items, sig):
    before, fallback, mask, learned, graded, *rest = items
    if (
        before["input"] != sig[1]
        or fallback["input"] != sig[4:]
        or mask["input"][2] != sig[7]
        or learned["input"] != mask["input"][1]
    ):
        raise ValueError("Incompatible archives")
    entries = prev.grade.screen.reconstruct(rest[:4], sig[5:9])
    own = entries["predicted"]
    rules = learned["decisions"]
    if own["rules"] != rules["original"] or len(rules["ce"]) != len(own["rules"]):
        raise ValueError("Reader drift")
    seams = own["drawing"]["geometry"]["stitches"]
    tr = rest[-1]["proof"]["separate"]["initial"]
    eq = graded["proof"]["equal"]
    et = tr if "owner" in eq else eq["initial"]
    same = [v.get("gt") for v in tr["correspondence"]] == [
        v.get("gt") for v in et["correspondence"]
    ]
    if (
        same != bool(before["same"])
        or same != bool(fallback["same"])
        or bool(mask["order"]) != (mask["target"] is not None)
    ):
        raise ValueError("Changed matching")
    signed = {j: d + 1 for j, d, _, _ in mask["target"] or []}
    failed = before["failed"]
    bad = set()
    detail = []
    if failed != "tie":
        if (
            cross.crossing(graded, entries, rest[-1], fallback, failed)
            != before["seams"]
        ):
            raise ValueError("Different failure")
        _, _, bad, failed_ops = cross.restore(
            entries[failed], tr if failed == "predicted" else et, fallback[failed]
        )
    indices = [j for j, (x, y, _) in enumerate(seams) if audit.pair(x, y) in bad]
    marked = dict(zip(indices, before["seams"], strict=True))
    ops = {audit.pair(*op[1:3]): op for op in tr["ops"]}
    totals = Counter(
        dict.fromkeys(
            (
                "matched",
                "unmatched",
                "fixed",
                "damaged",
                "gathers",
                "unmatched_original",
                "unmatched_ce",
            ),
            0,
        )
    )
    for name in ("original", "ce"):
        totals.update(dict.fromkeys((name + "_" + e for e in ERRORS), 0))
    for j, ((x, y, _), base, update, link) in enumerate(
        zip(seams, rules["original"], rules["ce"], tr["correspondence"], strict=True)
    ):
        key = audit.pair(x, y)
        a, b = role(base), role(update)
        if (key in ops) != (link["source"] == "gt_match"):
            raise ValueError("Changed coverage")
        if key in ops:
            r = target(ops[key], x, y)
            totals["matched"] += 1
            totals["gathers"] += int(bool(r))
            totals["original_" + error(r, a)] += 1
            totals["ce_" + error(r, b)] += 1
            totals["fixed"] += int(a != r and b == r)
            totals["damaged"] += int(a == r and b != r)
        else:
            totals["unmatched"] += 1
            totals["unmatched_original"] += int(bool(a))
            totals["unmatched_ce"] += int(bool(b))
        if j in marked:
            kind = marked[j]["kind"] if failed == "predicted" else "useful"
            if kind in KINDS:
                wanted = target(failed_ops[key], x, y)
                detail.append(
                    compare(
                        kind, a, b, wanted, signed.get(j, 0) if mask["order"] else None
                    )
                )
    for name in ("original", "ce"):
        totals[name + "_full"] = int(
            totals["unmatched"] == 0
            and totals["matched"] == totals[name + "_correct"] > 0
        )
    return {
        "same": int(same),
        "order": mask["order"],
        "detail": detail,
        "totals": dict(totals),
    }


def gate(extra, good, allrow):
    n = extra["n"] - extra["missing"]
    policy = (
        "unresolved"
        if not n
        else "assignment"
        if extra["non_gather"] * 2 < n
        else "operation"
    )
    z = {
        "half": int(2 * extra["removed"] >= extra["n"]),
        "preserve": int(100 * good["ce_ok"] >= 95 * good["n"]),
        "false": int(allrow["ce_false"] < allrow["original_false"]),
        "full": int(allrow["ce_full"] >= allrow["original_full"]),
    }
    return {
        "priority": policy,
        **z,
        "advance": int(all(z.values()) and policy == "operation"),
    }


def tables(rows):
    counts = []
    reports = []
    for g, s in (("all", rows), ("same", [r for r in rows if r["same"]])):
        for kind in (*KINDS, "extra"):
            v = [
                t
                for r in s
                for t in r["detail"]
                if t["kind"] == kind or (kind == "extra" and t["kind"] != "useful")
            ]
            counts.append(
                {
                    "group": g,
                    "kind": kind,
                    "n": len(v),
                    **{k: sum(x["mask"] == k for x in v) for k in ROLES},
                    **{
                        k: sum(x[k] for x in v)
                        for k in ("original_ok", "ce_ok", "removed", "switched")
                    },
                }
            )
    if [x["n"] for x in counts] != [21, 52, 66, 73, 9, 32, 66, 41]:
        raise ValueError("S221 drift")
    for name, seq in (
        ("all", rows),
        ("order", [r for r in rows if r["order"]]),
        ("incompatible", [r for r in rows if not r["order"]]),
    ):
        reports.append(
            {
                "group": name,
                "n": len(seq),
                **{k: sum(r["totals"][k] for r in seq) for k in rows[0]["totals"]},
            }
        )
    if [r["n"] for r in reports] != [500, 301, 199]:
        raise ValueError("Order drift")
    return {
        "role_transfer_sites.csv": counts,
        "role_transfer_totals.csv": reports,
        "role_transfer_gate.csv": [gate(counts[3], counts[2], reports[0])],
    }


def run(root, published):
    old.private(root)
    tag = old.read(root / prev.STUDY / "protocol.json")
    if tag["code"] != old.digest(Path(prev.__file__)):
        raise ValueError("Prior audit changed")
    archives = {**ARCHIVES, **tag["archives"]}
    arc = [(root / k, old.bind(root / k, h)) for k, h in archives.items()]
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": old.digest(SPEC),
        "archives": archives,
        "modules": [
            old.digest(Path(m.__file__))
            for m in (cross, prev, masks, ce, model, audit, old, prev.grade.screen)
        ],
        "helpers": model.signature(("score_stitch_program", "free_boundary_lengths")),
    }
    out = root / STUDY
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", stamp)
    if old.read(out / "protocol.json") != stamp:
        raise ValueError("Inconsistent conditions")
    rows = []
    for i in range(1, 501):
        sig = [idx[f"case_{i:03d}.json"] for _, idx in arc]
        items = [old.checked(p, idx, i) for p, idx in arc]
        rows.append({"rank": i, "input": sig, **evaluate(items, sig)})
        if i == 8:
            model.save(out, "first", rows, published)
        if i % 100 == 0:
            print(i, flush=True)
    model.save(out, "all", rows, published, tables(rows))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--published", action="store_true")
    run(**vars(cli.parse_args()))
