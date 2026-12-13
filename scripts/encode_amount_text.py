"""Restricted GCD-MM description join for a private paired-development experiment."""

import argparse
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from itertools import islice, pairwise
from pathlib import Path

import numpy as np
from predict_stitch_program import digest, read, record_json
from summarize_visual_mates import write

WIDTH = 2048
START = 112


def terms(text):
    words = [w for w in re.findall(r"\w+", text.lower()) if w.isalpha()]
    return set(words) | {a + " " + b for a, b in pairwise(words)}


def match(row, official):
    sid = row["design_id"]
    loc = official.get(sid, [])
    if not loc:
        return "missing"
    if len(loc) != 1:
        return "ambiguous"
    split, path = loc[0]
    if split not in ("train", "validation"):
        return "excluded"
    if path != row["garment_id"].replace("__", "/"):
        return "mismatch"
    return "eligible"


def encode(docs, n):
    df = Counter(t for row in docs[:n] for t in row)
    observed = sum(bool(row) for row in docs[:n])
    vocab = sorted(
        (k for k, v in df.items() if 5 <= v <= 0.9 * observed),
        key=lambda k: (-df[k], k),
    )[:WIDTH]
    if not vocab:
        raise ValueError("Empty training vocabulary")
    index = {
        k: (j, 1 + math.log((observed + 1) / (df[k] + 1))) for j, k in enumerate(vocab)
    }
    x = np.zeros((len(docs), WIDTH), dtype=np.float32)
    for i, row in enumerate(docs):
        for token in row:
            if token in index:
                j, w = index[token]
                x[i, j] = w
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1)
    return x, hashlib.sha256("\n".join(vocab).encode()).hexdigest()


def run(paired, snapshot, out, first):
    import duckdb

    cfg = read(paired / "paired.json")
    if cfg["smoke"] or not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Wrong preparation or private root")
    split = snapshot / "garmentcodedata_datasplit.json"
    parquet = snapshot / "gcd-mm.parquet"
    members = defaultdict(list)
    for k, names in read(split).items():
        for path in names:
            members[Path(path).name].append((k, path))
    keys = []
    labels = []
    sizes = (128, 8) if first else (10000, 388)
    for phase, n in zip(("train", "val"), sizes, strict=True):
        path = paired / f"geometry.{phase}.jsonl"
        if cfg[phase]["geometry"]["sha256"] != digest(path):
            raise ValueError("Changed image order")
        offset = START if phase == "val" else 0
        with path.open() as f:
            for line in islice(f, offset, offset + n):
                r = json.loads(line)
                if r["split"] != phase:
                    raise ValueError("Unexpected split")
                labels.append(match(r, members))
                keys.append(r["design_id"])
    if len(set(keys)) != len(keys) or len(keys) != sum(sizes):
        raise ValueError("Repeated or missing designs")
    eligible = [
        (key,) for key, label in zip(keys, labels, strict=True) if label == "eligible"
    ]
    docs = defaultdict(list)
    with duckdb.connect(config={"threads": 1, "memory_limit": "512MB"}) as db:
        db.execute("SET max_temp_directory_size = '0B'")
        db.execute("CREATE TEMP TABLE wanted(idx VARCHAR PRIMARY KEY)")
        db.executemany("INSERT INTO wanted VALUES (?)", eligible)
        for k, text in db.execute(
            "SELECT idx, descriptive_text FROM read_parquet(?) JOIN wanted USING(idx)",
            [str(parquet)],
        ).fetchall():
            docs[k].append(text)
    clean = []
    flags = []
    for j, k in enumerate(keys):
        text = ""
        if labels[j] == "eligible":
            if len(docs[k]) != 1 or not docs[k][0]:
                labels[j] = "missing_text"
            else:
                text = docs[k][0]
                if re.search(
                    r"\bratio\b|\b\d+\s*(?:[.:/]\s*\d+|%|mm\b|cm\b)|\b(?:twice|double|triple)\s+(?:the\s+)?(?:length|width|fullness)\b",
                    text,
                    re.IGNORECASE,
                ):
                    labels[j] = "explicit"
                    text = ""
        flags.append(
            (
                bool(re.search(r"\d", text)),
                bool(re.search(r"gather|ruffl|pleat", text, re.IGNORECASE)),
            )
        )
        clean.append(terms(text))
    x, vocab = encode(clean, sizes[0])
    result = []
    for phase, idx in (
        ("train", slice(None, sizes[0])),
        ("development", slice(sizes[0], None)),
    ):
        ct = Counter(labels[idx])
        result.append(
            {
                "support": phase,
                "n": len(labels[idx]),
                **{
                    k: ct[k]
                    for k in (
                        "eligible",
                        "missing",
                        "ambiguous",
                        "excluded",
                        "mismatch",
                        "missing_text",
                        "explicit",
                    )
                },
                "digits": sum(a for a, b in flags[idx]),
                "mentions": sum(b for a, b in flags[idx]),
                "encoded": int(x[idx].any(1).sum()),
            }
        )
    root = out / ("first" if first else "all")
    root.mkdir(parents=True, exist_ok=True)
    meta = {
        "code": digest(Path(__file__)),
        "paired": digest(paired / "paired.json"),
        "registry": digest(split),
        "file_size": parquet.stat().st_size,
        "manifest": digest(snapshot / "snapshot_manifest.json"),
        "duckdb": duckdb.__version__,
    }
    if not first and read(out / "first/done.json")["inputs"] != meta:
        raise ValueError("Changed pilot")
    write(root / "coverage.csv", result)
    with (root / "features.npy").open("xb") as f:
        np.save(f, x, allow_pickle=False)
    record_json(
        root / "done.json",
        {
            "inputs": meta,
            "features": digest(root / "features.npy"),
            "coverage": digest(root / "coverage.csv"),
            "vocab": vocab,
            "n": sizes[0],
        },
    )
    print("complete", sizes, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "snapshot", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
