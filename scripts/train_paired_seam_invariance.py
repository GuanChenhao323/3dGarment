"""Test whether a clean teacher preserves seam intent on a damaged draft with the same program."""

import argparse
import hashlib
import json
import os
from itertools import islice
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from calibrate_seam_residuals import relations
from evaluate_contextual_seam_lengths import selected_rows
from infer_shared_construction_factors import view_identity
from learn_panel_seam_context import SeamNet, encode, pack, predict
from prepare_recovered_drapes import record_json
from torch.nn import functional as F


def aligned_examples(clean, damaged):
    if clean["id"] != damaged["id"] or clean["messages"][-1] != damaged["messages"][-1]:
        raise ValueError("Training twins differ in identity or reference program")
    objects = [json.loads(r["geometry_text"]) for r in (clean, damaged)]
    if [s[:3] for s in objects[0]["stitches"]] != [
        s[:3] for s in objects[1]["stitches"]
    ]:
        raise ValueError("Twin directed stitch order differs")
    labels = relations(clean["messages"][-1]["content"][0]["text"])
    return tuple(encode(obj, labels) for obj in objects)


def fit_data(paths, limit, excluded):
    fingerprints = [hashlib.sha256() for _ in paths]
    pairs, designs = [], set()
    sparse = 0
    with paths[0].open("rb") as c, paths[1].open("rb") as s, paths[2].open("rb") as b:
        for lines in islice(zip(c, s, b, strict=True), limit):
            for digest, line in zip(fingerprints, lines, strict=True):
                digest.update(line)
            clean = json.loads(lines[0])
            index = 1 + hashlib.sha256(clean["id"].encode()).digest()[0] % 2
            damaged = json.loads(lines[index])
            for r in (clean, damaged):
                if (
                    r["split"] != "train"
                    or r["design_id"] in excluded
                    or r["design_id"] != clean["design_id"]
                ):
                    raise ValueError("Unexpected training identity")
            if clean["meta"].get("perturb_geometry") or not damaged["meta"].get(
                "perturb_geometry"
            ):
                raise ValueError("Expected a clean draft and its corrupted twin")
            designs.add(clean["design_id"])
            sparse += int(index == 1)
            pairs.append(aligned_examples(clean, damaged))
    if len(pairs) != limit:
        raise ValueError("Incomplete paired training window")
    return pairs, {
        "sha256": [h.hexdigest() for h in fingerprints],
        "rows": len(pairs),
        "designs": len(designs),
        "sparse": sparse,
    }


def directed_values(values, tags, mask):
    return values[mask].gather(1, (tags[mask] - 1).unsqueeze(1)).squeeze(1)


def supervised(scores, values, batch):
    valid, directed = batch.label != -100, batch.label > 0
    loss = F.cross_entropy(scores[valid], batch.label[valid])
    if directed.any():
        loss = loss + 4 * F.smooth_l1_loss(
            directed_values(values, batch.label, directed),
            batch.quantity[directed],
            beta=0.02,
        )
    return loss


def consistency(clean, damaged, tags):
    logits, quantities = clean
    scores, estimates = damaged
    valid, directed = tags != -100, tags > 0
    cross = F.kl_div(
        scores[valid].log_softmax(1),
        logits[valid].detach().softmax(1),
        reduction="batchmean",
    )
    if directed.any():
        reference = directed_values(quantities.detach(), tags, directed)
        cross = cross + 4 * F.smooth_l1_loss(
            directed_values(estimates, tags, directed), reference, beta=0.02
        )
    return cross


def fit(pairs, align):
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    model = SeamNet(True)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    loss_history = []
    for epoch in range(5):
        perm = rng.permutation(len(pairs))
        recorded = []
        for start in range(0, len(pairs), 24):
            source, noisy = (
                pack(v)
                for v in zip(*(pairs[i] for i in perm[start : start + 24]), strict=True)
            )
            if not (source.label != -100).any():
                continue
            clean_output, noisy_output = model(source), model(noisy)
            loss = (
                supervised(*clean_output, source) + supervised(*noisy_output, noisy)
            ) / 2
            if align:
                loss = loss + consistency(clean_output, noisy_output, source.label)
            opt.zero_grad()
            loss.backward()
            opt.step()
            recorded.append(loss.item())
        loss_history.append(float(np.mean(recorded)))
        print(
            "consistency",
            align,
            "epoch",
            epoch + 1,
            "loss",
            loss_history[-1],
            flush=True,
        )
    return model.eval(), loss_history


def run(a):
    torch.set_num_threads(1)
    ids = set(json.loads(a.roster.read_text())["ids"])
    views = {name: selected_rows(path, None, ids) for name, path in a.view}
    if len(ids) != 500 or any(
        r["split"] != "val" for rows in views.values() for r in rows.values()
    ):
        raise ValueError("Expected a 500-design validation roster")
    excluded = {r["design_id"] for rows in views.values() for r in rows.values()}
    pairs, meta = fit_data((a.clean, a.sparse, a.broad), a.limit, excluded)
    a.out.mkdir(exist_ok=True, parents=True)
    code_dir = Path(__file__).parent
    versions = [
        hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (Path(__file__), code_dir / "learn_panel_seam_context.py")
    ]
    for mode in ("paired", "invariant"):
        protocol = {
            **meta,
            "mode": mode,
            "code": versions,
            "seed": 0,
            "torch": str(torch.__version__),
        }
        file = a.out / f"{mode}.pt"
        if file.exists():
            state = torch.load(file, map_location="cpu", weights_only=True)
            if state["protocol"] != protocol:
                raise ValueError("Mismatched paired training archive")
            model = SeamNet(True).eval()
            model.load_state_dict(state["weights"])
            history = state["loss"]
        else:
            model, history = fit(pairs, mode == "invariant")
            with NamedTemporaryFile(dir=a.out, delete=False) as tmp:
                path = Path(tmp.name)
            try:
                torch.save(
                    {
                        "weights": model.state_dict(),
                        "loss": history,
                        "protocol": protocol,
                    },
                    path,
                )
                os.replace(path, file)
            finally:
                path.unlink(missing_ok=True)
        record_json(a.out / f"{mode}_fit.json", {**protocol, "loss": history})
        for name, rows in views.items():
            lines = []
            for gid, row in rows.items():
                cs = predict(model, json.loads(row["geometry_text"]))
                lines.append(
                    json.dumps({"id": gid, "text": json.dumps({"constraints": cs})})
                    + "\n"
                )
            path = a.out / f"{name}_{mode}.jsonl"
            data = "".join(lines).encode()
            if path.exists() and path.read_bytes() != data:
                raise ValueError("Existing paired predictions differ")
            if not path.exists():
                path.write_bytes(data)
            record_json(a.out / f"{name}_{mode}_input.json", view_identity(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("clean", "sparse", "broad", "out", "roster"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--view", nargs=2, action="append", required=True)
    p.add_argument("--limit", type=int, default=16000)
    run(p.parse_args())
