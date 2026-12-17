"""Test which joint panel decisions transfer from training to reachable graphs."""

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
from anonymous_cover import bind, check
from boundary_bundles import train_rows
from check_plan_evidence import render
from check_slot_incidence import signature_key
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from measure_recombination import menus
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from profile_conditioning import profile
from propose_bundle_graphs import Search
from required_choices import SOURCE
from scipy.optimize import Bounds, LinearConstraint, milp
from score_coupled_images import cohort
from seam_fragments import signature
from stitch_topology import structure

LEVELS = ("presence", "mask", "full")


class Context:
    def __init__(self, s, y, level):
        self.s = s
        if level == "full":
            self.code = s.ind
        elif level == "mask":
            self.code = np.where(s.is_panel, s.ind, s.classes)
        elif level == "presence":
            self.code = s.classes
        else:
            raise ValueError(level)
        if not np.all(s.groups[y] == np.arange(len(s.keys))):
            raise ValueError("Wrong choice order")
        z = self.code[y]
        self.patterns = []
        for k in s.keys:
            if len(k) != 1:
                continue
            ix = np.array([j for j, g in enumerate(s.keys) if k[0] in g])
            self.patterns.append((ix, np.unique(z[:, ix], axis=0)))

    def misses(self, ids):
        z = self.code[ids]
        return sum(int(not (a == z[ix]).all(axis=1).any()) for ix, a in self.patterns)

    def attach(self, rows, keep):
        # Each panel chooses one training neighborhood, tied to the shared
        # decision variables for its mask and every pair (including loops).
        group = self.s.groups[keep]
        code = self.code[keep]
        options = [np.flatnonzero(group == i) for i in range(len(self.s.keys))]
        for ix, pat in self.patterns:
            for j, g in enumerate(ix):
                pat = pat[np.isin(pat[:, j], code[options[g]])]
            if not len(pat):
                return False
            choices = np.array([rows.variable() for _ in pat])
            rows.add(choices, lo=1, hi=1)
            for j, g in enumerate(ix):
                local = options[g]
                for val in np.unique(code[local]):
                    rows.add(local[code[local] == val], choices[pat[:, j] == val])
        return True


def solve(ctx, keep, target):
    s = ctx.s
    rows = bind(s, keep, target, False)
    if rows is None or not ctx.attach(rows, keep):
        return {"status": "infeasible"}
    model = profile(s, signature_key(target))
    a, lo, hi = rows.stack(model.A[:, keep], model.lo, model.hi)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="Unrecognized options detected.*threads.*"
        )
        sol = milp(
            np.zeros(a.shape[1]),
            integrality=1,
            bounds=Bounds(0, 1),
            constraints=LinearConstraint(a, lo, hi),
            options={"threads": 1, "node_limit": 2000, "mip_rel_gap": 0.0},
        )
    if sol.status == 2:
        return {"status": "infeasible"}
    if sol.status == 1 or "Solution limit reached" in str(sol.message):
        return {"status": "unknown"}
    if not sol.success:
        raise ValueError(sol.message)
    x = np.rint(sol.x)
    if np.any(a @ x < lo) or np.any(a @ x > hi) or not np.isin(x, [0, 1]).all():
        raise ValueError("Invalid solution")
    ids = keep[x[: len(keep)] == 1]
    if ctx.misses(ids):
        raise ValueError("Absent combination")
    zero = np.zeros_like(s.ind)
    item = s.unpack(ids, zero, zero)
    check(item["actions"], target, "incidence")
    return {"status": "feasible", "picks": item["picks"]}


def table(rows):
    result = []
    for k in ("all", "added", "prior"):
        sub = [r for r in rows if k == "all" or (k == "added") == r["added"]]
        for level in LEVELS:
            g = [r["checks"][level] for r in sub]
            counts = {
                t: sum(v["status"] == t for v in g)
                for t in ("feasible", "infeasible", "unknown")
            }
            result.append(
                dict(
                    support=k,
                    level=level,
                    n=len(g),
                    **counts,
                    blind_allowed=sum(v["misses"] == 0 for v in g),
                    possible_rescue=sum(
                        v["status"] == "feasible" and v["misses"] > 0 for v in g
                    ),
                    unsupported_slots=sum(v["misses"] for v in g),
                )
            )
    return result


def run(data, root, paired, refs, first, published):
    private(root)
    a, b, c = [
        root / k for k in ("local_choices", "local_recombination", "second_choice")
    ]
    am, ai = inputs(a, "all", "local_choices")
    bm, bi = inputs(b, "all", "measure_recombination")
    cm, ci = inputs(c, "all", "second_choice")
    fit = root / "typed_fit/all/done.json"
    if not (
        am["paired"] == digest(paired / "paired.json") == cm["paired"]
        and am["fit"] == digest(fit)
        and bm["inputs"] == digest(a / "all/done.json") == cm["sources"][-1]
        and bm["refs"] == digest(refs)
        and digest(b / "all/done.json") == SOURCE
        and digest(c / "all/done.json")
        == "2efb016609a047637542d6c5b4d7a38d0998a0f18c857dc8d4f84fa4ec74c59f"
    ):
        raise ValueError("Changed sources")
    meta = {
        "code": digest(Path(__file__)),
        "plan": digest(Path("docs/incident-groups.md")),
        "helpers": {
            **bm["helpers"],
            **cm["helpers"],
            **signature(
                ("measure_recombination", "boundary_bundles", "required_choices")
            ),
        },
        "source": SOURCE,
        "training": digest(data / "protocol.json"),
        "images": digest(c / "all/done.json"),
    }
    out = root / "incident_groups_v2"
    ranks = []
    for name in sorted(bi):
        if name.startswith("case_"):
            i = int(name[5:8])
            q = checked(b, bi, i)["summary"]
            if q["top_two"]["incidence"] == 1:
                ranks.append((q["top_one"]["incidence"] == 0, i))
    ranks.sort(key=lambda t: (not t[0], t[1]))
    if len(ranks) != 23 or sum(x for x, _ in ranks) != 12:
        raise ValueError("Changed opportunities")
    if published:
        prev, idx = inputs(out, "all", Path(__file__).stem)
        buf = render(table([checked(out, idx, i) for _, i in ranks]))
        if (
            prev != meta
            or buf != (out / "all/incident_groups.csv").read_bytes()
            or buf != Path("reports/incident_groups.csv").read_bytes()
        ):
            raise ValueError("Changed counts")
        print("Verified incident groups")
        return
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", meta)
    keys, vocab, y, _ = train_rows(data, paired, am, 10000)
    m = read(fit)
    if json.loads(json.dumps([keys, vocab])) != [m["keys"], m["vocab"]]:
        raise ValueError("Different training dictionary")
    s = Search(keys, vocab)
    ctx = {k: Context(s, y.numpy(), k) for k in LEVELS}
    truth = cohort(paired, refs)
    pilot = None if first else inputs(out, "first", Path(__file__).stem)[1]
    saved = {}
    rows = []
    for added, i in ranks[:2] if first else ranks:
        name = f"case_{i:03d}.json"
        old = checked(c, ci, i)
        if old["input"][-1] != ai[name] or checked(b, bi, i)["input"][0] != ai[name]:
            raise ValueError("Changed menu")
        keep = dict(menus(s, checked(a, ai, i)["choices"]))["top_two"]
        raw = old["plans"]["sum"]
        ids = s.offsets[:-1] + np.array(raw["picks"])
        if (
            not np.isin(ids, keep).all()
            or s.unpack(ids, s.ind, s.ind)["actions"] != raw["actions"]
        ):
            raise ValueError("Invalid blind selection")
        target = structure(json.loads(truth[i - 1]["geometry_text"]))
        checks = {}
        fails = False
        last = 0
        for k, obj in ctx.items():
            v = solve(obj, keep, target)
            v["misses"] = obj.misses(ids)
            if last > v["misses"] or (fails and v["status"] == "feasible"):
                raise ValueError("Non-nested support")
            last = v["misses"]
            fails |= v["status"] == "infeasible"
            checks[k] = v
        row = {
            "rank": i,
            "source": digest(out / "protocol.json"),
            "added": added,
            "input": [ai[name], bi[name], ci[name]],
            "checks": checks,
        }
        if pilot and len(rows) < 2 and checked(out, pilot, i) != row:
            raise ValueError("Changed pilot")
        record_json(out / name, row)
        saved[name] = digest(out / name)
        rows.append(row)
    t = table(rows)
    finish(out, "first" if first else "all", saved, {"incident_groups.csv": t})
    print(render(t).decode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
