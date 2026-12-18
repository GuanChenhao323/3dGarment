"""Compare late role decoding on pooled, loose and identical latent plans."""

import argparse
import warnings
from pathlib import Path

import numpy as np
import torch
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from marginal_draw import seal
from plan_boundary_roles import RoleSearch, latent
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read
from propose_bundle_graphs import Search
from scipy.optimize import Bounds, LinearConstraint, milp
from seam_fragments import signature
from train_boundary_roles import Slots, aliases, backbone, stamp
from train_typed_links import pool

SPEC = Path("docs/roles-after-structure.md")
BASE = "4bc3a76e007e88b4c0e7cbde3c289440ffab5d71e2b124250c1dd23f84ebda91"
SOURCES = ("program", "measured")
HOSTS = ("loose", "pooled", "latent", "shift")


class Conditional(RoleSearch):
    def __init__(self, keys, vocab, menu):
        super().__init__(keys, vocab, menu)
        self.ranges = np.searchsorted(
            [v[0] for v in menu], np.arange(self.starts[-1] + 1)
        )

    def fix(self, host, z):
        if "actions" not in host:
            return {"failure": "host"}
        ids = self.starts[:-1] + np.asarray(host["picks"])
        lo = self.ranges[ids]
        hi = self.ranges[ids + 1]
        best = np.asarray([i + np.argmax(z[i:j]) for i, j in zip(lo, hi, strict=True)])
        fine, broad = self.costs(z)
        self.A, self.lo, self.hi = self.ordinary
        trial = self.describe(best, fine, broad)
        self.A, self.lo, self.hi = self.strict
        if trial["picks"] != host["picks"] or trial["actions"] != host["actions"]:
            raise ValueError("Host changed")
        mode = {k: trial[k] for k in ("stitches", "slots", "mode", "actions", "picks")}
        if not trial["conflicts"]:
            return {**mode, "operations": trial["operations"]}
        columns = np.concatenate([np.arange(i, j) for i, j in zip(lo, hi, strict=True)])
        mat = self.A[:, columns]
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message="Unrecognized options detected.*threads.*"
            )
            res = milp(
                fine[columns],
                integrality=1,
                bounds=Bounds(0, 1),
                constraints=LinearConstraint(mat, self.lo, self.hi),
                options={"threads": 1, "node_limit": 2000, "mip_rel_gap": 0.0},
            )
        if res.status in (1, 2):
            return {**mode, "failure": "limit" if res.status == 1 else "impossible"}
        if not res.success:
            raise RuntimeError(res.message)
        chosen = self.describe(columns[np.flatnonzero(np.rint(res.x))], fine, broad)
        if (
            any(chosen[k] != v for k, v in mode.items())
            or chosen["conflicts"]
            or abs(chosen["fine"] - res.fun) > 1e-5
        ):
            raise ValueError("Changed host or nonoptimal result")
        return {**mode, "operations": chosen["operations"]}


@torch.no_grad()
def run(features, data, serial, plain, root, first):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    private(root)
    _, x, cfg = backbone(features, data, serial, plain, "val")
    p = root / "boundary_role_plans"
    protocol, files = inputs(p, "all", "plan_boundary_roles")
    src = root / "boundary_role_fit/all"
    m = read(src / "done.json")
    if not (
        protocol["fit"] == digest(src / "done.json")
        and digest(p / "all/done.json") == BASE
        and len(x) == 500
        and stamp(data, plain, cfg) == read(src.parent / "protocol.json")
        and m["source"] == digest(src.parent / "protocol.json")
    ):
        raise ValueError("Different sources")
    keys = list(map(tuple, m["keys"]))
    vocab = m["vocab"]
    solver = Search(keys, vocab)
    width, alias = aliases(list(map(len, vocab)), m["menus"])
    tables = {}
    for arm in SOURCES:
        file = src / (arm + ".pt")
        if digest(file) != m["fits"][arm]["weights"]:
            raise ValueError("Weights changed")
        net = Slots(x.size(1), [range(w) for w in width])
        net.load_state_dict(torch.load(file, weights_only=True, map_location="cpu"))
        net.eval()
        z = torch.cat([net.net(x[:112]), net.net(x[112:])])
        model = Conditional(keys, vocab, m["menus"][arm])
        raw = pool(z, alias[arm], len(model.groups))
        score = pool(z, alias["latent"], len(solver.groups))
        twice = pool(raw, torch.tensor([e[0] for e in model.menu]), len(solver.groups))
        if not torch.allclose(twice, score, atol=1e-5, rtol=1e-6):
            raise ValueError("Changed probability mass")
        tables[arm] = (model, raw.numpy(), score.numpy())
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "spec": digest(SPEC),
        "plans": BASE,
        "paired": cfg["paired"],
        "helpers": {**protocol["helpers"], **signature(("plan_boundary_roles",))},
    }
    rows = []
    for i in PILOT if first else range(1, 501):
        plans = checked(p, files, i)["plans"]
        r = {"rank": i, "input": files[f"case_{i:03d}.json"]}
        for arm, (model, raw, score) in tables.items():
            free = latent(solver, score[i - 1])
            hosts = (plans[arm + "_loose"], free, plans["latent"], plans["latent"])
            r[arm] = {
                k: model.fix(h, raw[(i - 1 + (250 if k == "shift" else 0)) % 500])
                for k, h in zip(HOSTS, hosts, strict=True)
            }
            if r[arm]["latent"].get("mode") != r[arm]["shift"].get("mode"):
                raise ValueError("Different mode")
        rows.append(r)
        if i % 100 == 0:
            print("predicted", i, flush=True)
    out = root / "boundary_role_pool"
    seal(out, meta, rows, first)
    print(digest(out / ("first" if first else "all") / "done.json"))
    for source in SOURCES:
        print(source, {k: sum("failure" in r[source][k] for r in rows) for k in HOSTS})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
