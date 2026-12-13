"""Check the paired target grammar on development data and original smoke generations."""

import argparse
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

import regex
from predict_stitch_program import collect, digest, read, record_json
from seam_fragments import signature
from stitch_prefix import Prefix

from sewable.gen.stitch_program import ARMS
from sewable.gen.train import target_of


def run(small, large, out, first):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    out.mkdir(exist_ok=True, parents=True)
    root = small / "paired"
    p = read(root / "paired.json")
    if (
        p["sizes"] != {"train": 10000, "val": 500}
        or p["smoke"]
        or read(large / "paired/paired.json")["paired_source"]
        != digest(root / "paired.json")
    ):
        raise ValueError("Wrong inputs")
    manifests = [read(d / "validation8/inputs.json") for d in (small, large)]
    if manifests[0]["cases"] != manifests[1]["cases"] or any(
        m["split"] != "val" or len(m["cases"]) != 8 for m in manifests
    ):
        raise ValueError("Different pilot images")
    from transformers import AutoTokenizer

    data = {
        "code": digest(Path(__file__)),
        "helpers": signature(("stitch_prefix", "predict_stitch_program")),
        "regex": regex.__version__,
        "paired": digest(root / "paired.json"),
        "models": {},
    }
    tokenizers = {}
    raw = {}
    for m, path in (("4b", small), ("8b", large)):
        location = Path(read(path / "smoke/geometry.json")["model"]["id"])
        tokenizers[m] = AutoTokenizer.from_pretrained(location, local_files_only=True)
        data["models"][m] = {
            "tokenizer": digest(location / "tokenizer.json"),
            "outputs": {},
        }
        for arm in ARMS:
            cfg, texts = collect(
                path / "validation8", arm, manifests[0 if m == "4b" else 1]
            )
            if cfg["model"]["id"] != str(location) or len(texts) != 8:
                raise ValueError("Wrong adapter")
            data["models"][m]["outputs"][arm] = [
                digest(q) for q in sorted((path / "validation8" / arm).glob("*.json"))
            ]
            raw[m, arm] = texts
    record_json(out / "protocol.json", data)

    @lru_cache(maxsize=4096)
    def piece(m, i):
        return tokenizers[m].decode(
            [i], skip_special_tokens=False, clean_up_tokenization_spaces=False
        )

    stats = {}
    for (m, arm), texts in raw.items():
        hist = Counter()
        for text in texts:
            state = Prefix(arm)
            ok = state.feed(text)
            hist[
                "complete"
                if ok and state.done
                else ("invalid_" if not ok else "truncated_") + state.phase
            ] += 1
        stats[m + "_" + arm] = dict(hist)
    for split in ("train", "val"):
        paths = [root / (arm + "." + split + ".jsonl") for arm in ARMS]
        for arm, file in zip(ARMS, paths, strict=True):
            if digest(file) != p[split][arm]["sha256"]:
                raise ValueError("Changed labels")
        n = 8 if first else p["sizes"][split]
        count = 0
        tokens = Counter()
        with paths[0].open() as f, paths[1].open() as g:
            for i, (x, y) in enumerate(zip(f, g, strict=True), 1):
                if first and i > n:
                    break
                a, b = json.loads(x), json.loads(y)
                if (
                    any(
                        a[k] != b[k]
                        for k in ("images", "design_id", "garment_id", "split")
                    )
                    or a["split"] != split
                ):
                    raise ValueError("Unpaired inputs")
                targets = [target_of(r) for r in (a, b)]
                if not targets[1].startswith(targets[0][:-1] + ',"relations":'):
                    raise ValueError("Different geometry")
                for arm, text in zip(ARMS, targets, strict=True):
                    state = Prefix(arm)
                    if not state.feed(text) or not state.done:
                        raise ValueError(
                            f"target rejection in {split} rank {i} arm {arm} at {state.phase}"
                        )
                    if i <= 8:
                        for m, tok in tokenizers.items():
                            parts = [
                                piece(m, j)
                                for j in tok.encode(text, add_special_tokens=False)
                            ]
                            state = Prefix(arm)
                            if (
                                "".join(parts) != text
                                or not all(state.feed(t) for t in parts)
                                or not state.done
                            ):
                                raise ValueError(
                                    "Failed token stream at " + state.phase
                                )
                            tokens[m + "_" + arm] += len(parts)
                count += 1
                if count % 2000 == 0:
                    print(split, count, flush=True)
        if count != n:
            raise ValueError("Missing rows")
        stats[split] = {"pairs": count, "pilot_tokens": dict(tokens)}
    result = {"source": digest(out / "protocol.json"), "counts": stats}
    if not first:
        pilot = read(out / "pilot.json")
        if pilot["source"] != result["source"] or any(
            (
                x["pilot_tokens"] != pilot["counts"][k]["pilot_tokens"]
                if k in ("train", "val")
                else x != pilot["counts"][k]
            )
            for k, x in stats.items()
        ):
            raise ValueError("Changed pilot")
    record_json(out / ("pilot.json" if first else "done.json"), result)
    print("complete", count, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("small", "large", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
