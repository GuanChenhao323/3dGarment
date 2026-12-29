"""Partition signed command failures by discrete numerical coverage."""

import argparse
from collections import Counter
from pathlib import Path

from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import grade_mixture_windows as windows
from experiments.structure import grade_program_mixture as base

store = base.store
signed = base.signed
old = signed.old
SPEC = Path("docs/mixture-support.md")
STUDY = "mixture_support"
FIT = "17eb1ddca70cf155111dcea8c481d198a0eb341fe5a326a6fe44c3e3415e065f"
ARCHIVES = {
    windows.STUDY: "d7327b8f09defa30b8af58db9fc442d7ab7cbc719442945dc373ff795a05657b",
    windows.pred.STUDY: "e93975f6d65ef8048b7891f7a9cbc3f15c71ae76766de499135a8ea2f24cf3c6",
    base.pred.STUDY: windows.pred.ARCHIVES[base.pred.STUDY],
    **base.pred.ARCHIVES,
}
READERS = ("shared", "independent")
STAGES = ("missing", "roles", "unsupported", "selection", "pass")
CHANGES = (
    "lost_role",
    "lost_number",
    "gained_role",
    "gained_number",
    "both",
    "neither",
)


def support(truth, lut):
    choices = {}
    for k in ("ease", "gather"):
        rows = [[z[2] for z in lut if z and z[0] == k and z[1] == i] for i in (0, 1)]
        if not rows[0] or rows[0] != rows[1]:
            raise ValueError("Asymmetric vocabulary")
        choices[k] = rows[0]
    out = {}
    for link, (k, d, v, length) in truth.items():
        if k == "seam_equal":
            continue
        x = min(choices[k], key=lambda t: abs(t - v))
        error = abs(x - v) * length / (int(k == "ease") + v)
        b = link[1 - link.index(d)]
        if (error <= 3) != bool(old.agreement(k, v, length, [k, d, b, x], d)["three"]):
            raise ValueError("Threshold drift")
        out[link] = (k, x, error)
    return out


def replay(data, codes, witness, truth, amounts):
    m = {tuple(a): tuple(b) for a, b in witness["map"]}
    seen = set()
    correct = []
    for (u, v, _), p in zip(data[1], codes, strict=True):
        dst = m[u], m[v]
        link = old.pair(*dst)
        if link in seen:
            raise ValueError("Reused target")
        seen.add(link)
        k, d, _, _ = truth[link]
        if k == "seam_equal":
            if p != 0:
                raise ValueError("Lost equality")
            correct.append(0)
        else:
            if not p or p[:2] != [k, dst.index(d)]:
                raise ValueError("Wrong direction")
            correct.append([k, p[1], amounts[link][1]])
    if seen != set(truth):
        raise ValueError("Missing target")
    return correct


def transition(a, b, ar, br):
    if a and b:
        return "both"
    if a:
        return "lost_number" if br else "lost_role"
    if b:
        return "gained_number" if ar else "gained_role"
    return "neither"


def evaluate(items, sig, ref, lut):
    grades, local, src, new, previous = items
    if any(grades["input"][k] != sig[k] for k in list(ARCHIVES)[1:]):
        raise ValueError("Pair mismatch")
    truth = old.expected(*old.reference(ref))
    amounts = support(truth, lut)
    bad = Counter(k for k, _, error in amounts.values() if error > 3)
    rows = {}
    for arm in signed.ARMS:
        plan = (previous if arm == "height" else new)["plans"][arm]
        z = grades["results"].get(arm)
        data = base.layout(plan)
        pred = src["predictions"][arm]
        alt = local["predictions"][arm]
        states = {}
        proof = {}

        def passed(k, level="full", z=z):
            return z is not None and z[k][level]["cost"] == 0

        for k in READERS:
            if any(p not in lut for p in pred[k]):
                raise ValueError("Not an atom")
            if not z:
                states[k] = "missing"
            elif not passed(k, "role"):
                states[k] = "roles"
            else:
                proof[k] = replay(data, pred[k], z[k]["role"], truth, amounts)
                states[k] = (
                    "unsupported" if bad else "pass" if passed(k) else "selection"
                )
            if passed(k) != (states[k] == "pass"):
                raise ValueError("Impossible full pass")
        change = transition(
            passed("shared"),
            passed("local"),
            passed("shared", "role"),
            passed("local", "role"),
        )
        if passed("numbers", "role") != passed("shared", "role"):
            raise ValueError("Changed donor")
        rows[arm] = {
            "states": states,
            "proof": proof,
            "change": change,
            "numbers": int(passed("numbers")),
            "offgrid": int(passed("local") and bool(bad)),
            "identical": int(pred["shared"] == alt["local"]),
        }
    return {
        **{k: grades[k] for k in ("group", "unseen", "novel")},
        "amounts": [[link, *v] for link, v in sorted(amounts.items())],
        "bad": {k: bad[k] for k in ("ease", "gather")},
        "arms": rows,
    }


def tables(rows):
    scores = []
    flows = []
    for g, n in old.SUPPORT.items():
        seq = [r for r in rows if g == "all" or r[g]]
        if len(seq) != n:
            raise ValueError("Support")
        for arm in signed.ARMS:
            for reader in READERS:
                states = Counter(r["arms"][arm]["states"][reader] for r in seq)
                failed = [
                    r["bad"]
                    for r in seq
                    if r["arms"][arm]["states"][reader] == "unsupported"
                ]
                scores.append(
                    {
                        "group": g,
                        "arm": arm,
                        "reader": reader,
                        "n": n,
                        **{k: states[k] for k in STAGES},
                        "ease": sum(v["ease"] > 0 for v in failed),
                        "gather": sum(v["gather"] > 0 for v in failed),
                        "both": sum(min(v.values()) > 0 for v in failed),
                        "bad_ease": sum(v["ease"] for v in failed),
                        "bad_gather": sum(v["gather"] for v in failed),
                    }
                )
            for name in CHANGES:
                block = [
                    r["arms"][arm] for r in seq if r["arms"][arm]["change"] == name
                ]
                flows.append(
                    {
                        "group": g,
                        "arm": arm,
                        "transition": name,
                        "n": len(block),
                        **{
                            k: sum(v[k] for v in block)
                            for k in ("numbers", "offgrid", "identical")
                        },
                    }
                )
    s = scores[0]
    if (s["group"], s["arm"], s["reader"]) != ("all", "height", "shared"):
        raise ValueError("Primary order")
    return {
        "mixture_support.csv": scores,
        "mixture_transitions.csv": flows,
        "mixture_resolution_gate.csv": [
            {"resolution": int(s["unsupported"] >= s["selection"])}
        ],
    }


def run(root, paired, refs, full, published):
    cfg = read(root / windows.STUDY / "protocol.json")
    path = root / base.pred.train.STUDY / "all/done.json"
    if (
        cfg["code"] != digest(Path(windows.__file__))
        or cfg["refs"] != digest(refs)
        or cfg["paired"] != digest(paired / "paired.json")
        or digest(path) != FIT
    ):
        raise ValueError("Wrong inputs")
    lut = base.pred.model.commands(read(path)["centers"])
    tag = {
        "archives": ARCHIVES,
        "spec": digest(SPEC),
        "code": digest(Path(__file__)),
        "fit": FIT,
        "paired": cfg["paired"],
        "refs": cfg["refs"],
        "modules": [
            digest(Path(m.__file__)) for m in (base, windows, base.pred.model, store)
        ],
        "helpers": signature(
            ("score_rule_recovery", "score_stitch_program", "anonymous_pattern")
        ),
    }
    if full:
        store.old.base.check(root / STUDY, "first")
    pop = store.old.cohort(paired, refs)
    store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: evaluate(items, sig, pop[i - 1], lut),
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
