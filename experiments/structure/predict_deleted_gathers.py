"""Change gather numbers only on two frozen image-generated plans."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json

from experiments.structure import deleted_gathers as engine
from experiments.structure import predict_partial_vote as src

base = src.base
reader = src.reader
oracle = src.oracle
model = src.model
beam = src.beam
ORIGINAL = src.ORIGINAL
PLANS = src.PLANS
STUDY = model.STUDY + "/deleted_gathers"
SPEC = Path("docs/deleted-gathers.md")
ARMS = ("original", "frequency", "point", "direct", "fitted", "deleted", "shift")


def protocol(features, paired):
    return {
        "code": digest(Path(__file__)),
        "engine": digest(Path(engine.__file__)),
        "spec": digest(SPEC),
        "prior": src.protocol(features, paired),
    }


class Predict:
    def __init__(self, charts, kernel, bank, values):
        obs = defaultdict(list)
        for i, row in enumerate(charts):
            for key, (c, t, length) in row.items():
                if c > 2:
                    obs[key, c].append((i, t, length))
        self.active = {
            k: v for k, v in obs.items() if len(v) >= 64 and len({x[1] for x in v}) > 1
        }
        if (
            len(obs),
            sum(map(len, obs.values())),
            len(self.active),
            sum(map(len, self.active.values())),
        ) != (272, 55096, 106, 49847):
            raise ValueError("Wrong training support")
        self.k = kernel
        self.bank = bank
        self.values = values
        self.models = {}
        self.cache = {}

    def estimates(self, key, c, i):
        if (key, c, i) in self.cache:
            return self.cache[key, c, i]
        if (key, c) not in self.models:
            train, t, length = zip(*self.active[key, c], strict=True)
            idx = np.asarray(train)
            fit = engine.Readout(
                self.k[np.ix_(idx, idx)],
                t,
                length,
                self.values[key][c],
                self.bank[key][1][c],
            )
            self.models[key, c] = idx, fit
        idx, fit = self.models[key, c]
        result = fit.predict(
            self.k[10000 + i, idx], self.k[10000 + (i + 250) % 500, idx]
        )
        self.cache[key, c, i] = result
        return result

    def plan(self, plan, old, i):
        if plan is None:
            return None
        reader.verify(plan, old)
        commands = {m: list(plan["operations"]) for m in ARMS}
        eligible = []
        count = 0
        for key, j, rev in src.ordered(plan["stitches"]):
            c = old[key][0]
            count += int(c > 2)
            if (key, c) not in self.active:
                continue
            eligible.append(j)
            for m, value in self.estimates(key, c, i).items():
                commands[m][j] = model.image.emit(c, value, rev)
        if commands["original"] != plan["operations"]:
            raise ValueError("Wrong baseline")
        return {"commands": commands, "eligible": sorted(eligible), "gathers": count}


def run(features, root, paired, tower, cells, published):
    private(root)
    torch.set_num_threads(1)
    ar = beam.src.archive
    plans = ar(
        root, reader.source.STUDY, reader.source.protocol(features, paired), reader.PRED
    )
    fixed = ar(root, reader.STUDY, reader.protocol(features, paired), ORIGINAL)
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = protocol(features, paired)
    if not published:
        record_json(out / "protocol.json", stamp)
    if read(out / "protocol.json") != stamp:
        raise ValueError("Changed protocol")
    bank, values = oracle.catalog(paired)
    evidence = src.training(paired, bank)
    print("charts", len(evidence[0]), flush=True)
    estimator = Predict(
        evidence[0], model.image.kernel(features, tower, cells, 10000), bank, values
    )
    for part, ids in (("first", PILOT), ("all", range(1, 501))):
        if part == "all":
            base.check(out, "first")
        if published:
            base.check(out, part)
        files = {}
        stats = Counter()
        for i in ids:
            f = out / f"case_{i:03d}.json"
            a, b = checked(*plans, i), checked(*fixed, i)
            if b["input"] != plans[1][f.name]:
                raise ValueError("Changed plan")
            old = reader.unpack(b["entries"], bank)
            outputs = {}
            for p in PLANS:
                v = a["proposals"][p]["plans"]
                y = estimator.plan(v[0]["plan"] if v else None, old, i - 1)
                if y is not None:
                    stats["gathers"] += y["gathers"]
                    stats["eligible"] += len(y["eligible"])
                    stats["models"] = len(estimator.models)
                outputs[p] = y
            z = {
                "rank": i,
                "source": digest(out / "protocol.json"),
                "input": [d[1][f.name] for d in (plans, fixed)],
                "outputs": outputs,
            }
            if published or (part == "all" and i in PILOT):
                if read(f) != z:
                    raise ValueError("Changed prediction")
            else:
                record_json(f, z)
            files[f.name] = digest(f)
            if i % 50 == 0:
                print(i, stats, flush=True)
        if not published:
            finish(out, part, files)
        if read(out / part / "done.json")["files"] != files:
            raise ValueError("Changed inputs")
        print(part, digest(out / part / "done.json"), stats, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "root", "paired", "tower", "cells"):
        p.add_argument(k, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
