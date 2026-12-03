"""Read registered source descriptions and test their ability to identify sleeve intent."""

import argparse
import itertools
import re
from collections import Counter, defaultdict
from pathlib import Path

import duckdb
import numpy as np
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from test_shared_sleeve_reach_families import save


def words(text):
    return re.findall(r"[a-z]+", text.lower())


def gram_counts(text):
    tokens = words(text)
    return Counter(tokens + [a + "_" + b for a, b in itertools.pairwise(tokens)])


def local_cue(text):
    for clause in re.split(r"[.!?;,:]", text.lower()):
        tokens = words(clause)
        sleeves = [
            i for i, w in enumerate(tokens) if w in ("sleeve", "sleeves", "sleevecap")
        ]
        cues = [
            i
            for i, w in enumerate(tokens)
            if w.startswith(("gather", "ruffl", "puff", "shirr", "pleat"))
        ]
        if any(abs(i - j) <= 5 for i in sleeves for j in cues):
            return True
    return False


def representation(training, test):
    counts = [gram_counts(s) for s in training + test]
    df = Counter(k for row in counts[: len(training)] for k in row)
    vocab = sorted(df)
    idf = np.array([1 + np.log((1 + len(training)) / (1 + df[k])) for k in vocab])
    mat = np.array([[r[k] for k in vocab] for r in counts]) * idf
    mat /= np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-12)
    return mat[: len(training)], mat[len(training) :]


def predict(train, test, labels):
    means = [train[labels == i].mean(axis=0) for i in (0, 1)]
    return (test - 0.5 * (means[0] + means[1])) @ (means[1] - means[0])


def collect(a):
    registry = read(a.photo / "registration.json")
    splitfile = a.snapshot / "garmentcodedata_datasplit.json"
    occurrence = defaultdict(list)
    for split, paths in read(splitfile).items():
        for path in paths:
            occurrence[Path(path).name].append((split, path))
    records = []
    wanted = []
    for group in ("training", "test"):
        for h, per in registry[group].items():
            for n, row in enumerate(per, 1):
                path = row["gid"].replace("__", "/")
                sid = Path(path).name
                hits = occurrence[sid]
                reason = "unique"
                if len(hits) != 1:
                    reason = "ambiguous_split" if hits else "no_split"
                elif hits[0][1] != path or (hits[0][0] == "train") != (
                    group == "training"
                ):
                    reason = "split_mismatch"
                else:
                    wanted.append(sid)
                records.append(
                    {
                        "group": group,
                        "history": h,
                        "rank": n,
                        "sid": sid,
                        "reason": reason,
                    }
                )
    if len(wanted) != len(set(wanted)):
        raise ValueError("Training/test collision")
    archive = a.snapshot / "gcd-mm.parquet"
    with duckdb.connect(config={"threads": 1}) as con:
        con.execute("CREATE TEMP TABLE wanted(idx VARCHAR PRIMARY KEY)")
        con.executemany("INSERT INTO wanted VALUES (?)", [(k,) for k in wanted])
        rows = con.execute(
            "SELECT idx, descriptive_text, keywords FROM read_parquet(?) JOIN wanted USING (idx)",
            [str(archive)],
        ).fetchall()
    found = defaultdict(list)
    for sid, desc, kw in rows:
        found[sid].append((desc, kw))
    for r in records:
        if r["reason"] != "unique":
            continue
        docs = found[r["sid"]]
        if len(docs) != 1:
            r["reason"] = "repeated_row" if docs else "no_row"
            continue
        desc, kw = docs[0]
        if not desc or not kw:
            r["reason"] = "empty_text"
            continue
        r.update(description=desc, keywords=". ".join(kw))
    record_json(
        a.out / "source_private.json",
        {
            "photo": digest(a.photo / "registration.json"),
            "split": digest(splitfile),
            "rows": records,
        },
    )


def run(a):
    data = read(a.out / "source_private.json")
    if data["photo"] != digest(a.photo / "registration.json"):
        raise ValueError("Source roster changed")
    rows = data["rows"]
    donors = [r for r in rows if r["reason"] == "unique" and r["group"] == "training"]
    test = [r for r in rows if r["reason"] == "unique" and r["group"] == "test"]
    if not test or {r["history"] for r in donors} != {"plain", "gather"}:
        raise ValueError("Insufficient unique descriptions")
    labels = np.array([r["history"] == "gather" for r in donors])
    scores = {}
    for field in ("description", "keywords"):
        train, held = representation(
            [r[field] for r in donors], [r[field] for r in test]
        )
        for method, lab in (
            (field, labels),
            (field + "_shuffle", np.random.default_rng(173).permutation(labels)),
        ):
            for row, score in zip(test, predict(train, held, lab), strict=True):
                scores[row["sid"], method] = float(score)
    out = []
    for r in rows:
        row = {k: r[k] for k in ("group", "history", "rank", "reason")}
        if r["group"] == "test" and r["reason"] == "unique":
            row.update(
                {
                    k: scores[r["sid"], k]
                    for k in (
                        "description",
                        "keywords",
                        "description_shuffle",
                        "keywords_shuffle",
                    )
                }
            )
            row["cue"] = int(local_cue(r["description"]))
        out.append(row)
    save(a.out / "decisions.csv", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("photo", "snapshot", "out"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if not (a.out / "source_private.json").exists():
        collect(a)
    run(a)
