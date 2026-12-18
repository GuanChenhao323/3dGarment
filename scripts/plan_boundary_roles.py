"""Choose complete plans under ordinary or directed endpoint coverage. Image inputs only."""

import argparse
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
from anonymous_pattern import plan
from compare_vertex_transfer import inputs
from decode_boundary_bundles import covered
from draw_port_stream import checked
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read
from propose_bundle_graphs import Search
from read_bundle_roles import emit, flip, named_keys
from scipy.sparse import coo_matrix, vstack
from seam_fragments import signature
from train_boundary_roles import ARMS, FIT, Slots, aliases, backbone, stamp
from train_typed_links import pool


def incidence(key, option, roles):
    ports = covered(key, option)
    if len(key) == 1:
        return list(zip(ports, roles, strict=True))
    labels = [
        flip(role, side ^ (flag // 2))
        for (_, _, flag), role in zip(option, roles, strict=True)
        for side in range(2)
    ]
    return list(zip(ports, labels, strict=True))


class RoleSearch(Search):
    def __init__(self, keys, vocab, menu):
        starts = np.cumsum([0] + list(map(len, vocab)))
        parents = np.asarray([e[0] for e in menu])
        if not np.array_equal(np.unique(parents), np.arange(starts[-1])) or np.any(
            np.diff(parents) < 0
        ):
            raise ValueError("Changed parents")
        bounds = np.searchsorted(parents, starts)
        groups = []
        triples = []
        rows = {}
        self.menu = menu
        self.starts = starts
        self.mode = {}
        for g, (a, b) in enumerate(pairwise(bounds)):
            choices = []
            key = keys[g]
            for j in range(a, b):
                p, roles, _, n = menu[j]
                if p not in self.mode or n > menu[self.mode[p]][3]:
                    self.mode[p] = j
                opt = vocab[g][p - starts[g]]
                choices.append(opt)
                for endpoint, r in incidence(key, opt, roles):
                    if r:
                        addr = (endpoint, r)
                        triples.append(
                            (
                                rows.setdefault(addr, len(rows)),
                                j,
                                1 if len(key) == 1 else -1,
                            )
                        )
            groups.append(choices)
        super().__init__(keys, groups)
        self.ordinary = (self.A, self.lo, self.hi)
        if triples:
            i, j, x = zip(*triples, strict=True)
            extra = coo_matrix((x, (i, j)), shape=(len(rows), len(menu)))
            self.A = vstack([self.A, extra], format="csc")
            self.lo = np.r_[self.lo, np.zeros(len(rows))]
            self.hi = np.r_[self.hi, np.zeros(len(rows))]
        self.strict = (self.A, self.lo, self.hi)

    def describe(self, ids, fine, broad):
        v = self.unpack(ids, fine, broad)
        masks = {}
        links = {}
        ops = {}
        local = {}
        external = {}
        roles = []
        for g, (key, j) in enumerate(zip(self.keys, ids, strict=True)):
            p, t, r, _ = self.menu[j]
            opt = self.vocab[g][v["picks"][g]]
            v["picks"][g] = int(p - self.starts[g])
            if not opt:
                continue
            roles.append([g, t])
            port = incidence(key, opt, t)
            if len(key) == 1:
                masks[key] = opt
                local.update(port)
            else:
                links[key] = tuple(map(tuple, opt))
                external.update(port)
                _, mt, mr, _ = self.menu[self.mode[p]]
                for (a, b, _), c, w, d, f in zip(opt, t, r, mt, mr, strict=True):
                    ops[key[0], key[1], a, b] = [emit((c, w), 0), emit((d, f), 0)]
        _, stitches, _ = plan(v["actions"])
        tags = named_keys(masks, links, stitches)
        ordered = [ops[p, q, i, j] for p, q, _, i, j in tags]
        if (
            len(ops) != len(ordered)
            or set(local) != set(external)
            or len(local) != 2 * len(ops)
        ):
            raise ValueError("Lost address")
        return {
            **v,
            "slots": [k[0] for k in sorted(masks)],
            "stitches": stitches,
            "roles": roles,
            "operations": [v[0] for v in ordered],
            "mode": [v[1] for v in ordered],
            "conflicts": sum(local[k] != external[k] for k in local),
        }

    def solve(self, z, strict):
        self.A, self.lo, self.hi = self.strict if strict else self.ordinary
        fine, broad = self.costs(z)
        ids, err = self.next_plan(fine, np.empty((0, len(fine))), 0.0)
        if err:
            return {"failure": err}
        v = self.describe(ids, fine, broad)
        if strict and v["conflicts"]:
            raise ValueError("Role mismatch")
        return v


def latent(search, z):
    fine, broad = search.costs(z)
    ids, err = search.next_plan(fine, np.empty((0, len(fine))), 0.0)
    return {"failure": err} if err else search.unpack(ids, fine, broad)


@torch.no_grad()
def run(features, data, serial, plain, root, first):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, x, cfg = backbone(features, data, serial, plain, "val")
    base, files = inputs(root / "plans", "all", "plan_conditional_links")
    src = root / "boundary_role_fit/all"
    m = read(src / "done.json")
    proto = stamp(data, plain, cfg)
    if not (
        proto == read(src.parent / "protocol.json")
        and m["source"] == digest(src.parent / "protocol.json")
        and m["n"] == 10000
        and m["orders"] == cfg["orders"]
        and base["fit"] == FIT
        and len(x) == 500
        and all(
            m[k] == read(root.parent / "fit/all/done.json")[k]
            for k in ("keys", "vocab")
        )
    ):
        raise ValueError("Wrong training run")
    keys = list(map(tuple, m["keys"]))
    vocab = m["vocab"]
    width, alias = aliases(list(map(len, vocab)), m["menus"])
    if width != m["width"]:
        raise ValueError("Changed model")
    solvers = {"latent": Search(keys, vocab)}
    scores = {}
    for arm in ARMS:
        file = src / (arm + ".pt")
        if digest(file) != m["fits"][arm]["weights"]:
            raise ValueError("Stale weights")
        model = Slots(x.size(1), [range(w) for w in width])
        model.load_state_dict(torch.load(file, weights_only=True, map_location="cpu"))
        model.eval()
        z = torch.cat([model.net(x[:112]), model.net(x[112:])])
        if arm != "latent":
            solvers[arm] = RoleSearch(keys, vocab, m["menus"][arm])
        scores[arm] = pool(z, alias[arm], len(solvers[arm].groups)).numpy()
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "helpers": {
            **base["helpers"],
            **proto["helpers"],
            **signature(
                (
                    "train_boundary_roles",
                    "plan_conditional_links",
                    "decode_boundary_bundles",
                    "marginal_draw",
                    "anonymous_pattern",
                    "edge_program",
                )
            ),
        },
        "fit": digest(src / "done.json"),
        "plans": digest(root / "plans/all/done.json"),
        "spec": proto["spec"],
        "paired": cfg["paired"],
    }
    rows = []
    for i in PILOT if first else range(1, 501):
        b = checked(root / "plans", files, i)
        plans = {
            "joint": b["plans"]["joint"],
            "latent": latent(solvers["latent"], scores["latent"][i - 1]),
        }
        for arm in ("program", "measured"):
            solver = solvers[arm]
            z = scores[arm][i - 1]
            loose = solver.solve(z, False)
            plans[arm + "_loose"] = loose
            if loose.get("conflicts") == 0:
                plans[arm] = loose
            else:
                chosen = solver.solve(z, True)
                if (
                    "fine" in loose
                    and "fine" in chosen
                    and chosen["fine"] < loose["fine"] - 1e-5
                ):
                    raise ValueError("Relaxation reversed")
                plans[arm] = chosen
        rows.append({"rank": i, "input": files[f"case_{i:03d}.json"], "plans": plans})
        if i % 100 == 0:
            print("ranked", i, flush=True)
    out = root / "boundary_role_plans"
    seal(out, meta, rows, first)
    print("hash", digest(out / ("first" if first else "all") / "done.json"))
    for arm in plans:
        vs = [r["plans"][arm] for r in rows]
        print(
            arm,
            "failures",
            sum("actions" not in v for v in vs),
            "conflicts",
            sum(bool(v.get("conflicts")) for v in vs),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
