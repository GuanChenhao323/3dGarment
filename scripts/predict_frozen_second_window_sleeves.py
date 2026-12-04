"""Re-run the registered final generator on original papers of the second test window."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from test_mixed_missing_gathers import prepare_actions
from sewable.core.pattern import load_garmentcode
from sewable.gen.schema import geometry_text


def keep_unedited_panels(archived, source, received):
    """Carry archived serialization forward only for panels untouched by the substitution."""

    def panels(text):
        token = '"panels":['
        start = text.index(token) + len(token)
        decoder = json.JSONDecoder()
        entries = []
        while text[start] != "]":
            obj, end = decoder.raw_decode(text, start)
            entries.append((obj["name"], start, end))
            if text[end] == "]":
                break
            if text[end] != ",":
                raise ValueError("Invalid serialized panel list")
            start = end + 1
        return entries

    if archived == source:
        return received
    ref = source
    for a, b, c in reversed(
        list(zip(panels(archived), panels(source), panels(received), strict=True))
    ):
        if len({a[0], b[0], c[0]}) != 1:
            raise ValueError("Inconsistent panel order")
        old = archived[a[1] : a[2]]
        native = source[b[1] : b[2]]
        if old != native:
            if "_sleeve_" in a[0] or received[c[1] : c[2]] != native:
                raise ValueError(
                    "Archived discrepancy touches an edited or sleeve panel"
                )
            ref = ref[: b[1]] + old + ref[b[2] :]
            received = received[: c[1]] + old + received[c[2] :]
    if ref != archived:
        raise ValueError("Archived source differs outside an unchanged panel")
    return received


def receipt_rows(a, roster, original):
    current = (1.0, 1.0) if a.receipt == "plain" else (1.4, 1.4)
    for item in roster:
        r = json.loads(original[item["gid"]])
        case = prepare_actions(a.data, item, received=current)

        def geometry(doc):
            return geometry_text(
                load_garmentcode(doc), stitch_lengths=True, include_placement=True
            )

        old = r["geometry_text"]
        if case.incoming is None:
            raise ValueError("Registered native input differs")
        text = keep_unedited_panels(old, geometry(case.source), geometry(case.incoming))
        blocks = [
            b
            for m in r["messages"]
            if m["role"] == "user"
            for b in m["content"]
            if b.get("type") == "text" and old in b["text"]
        ]
        if len(blocks) != 1 or blocks[0]["text"].count(old) != 1:
            raise ValueError("Ambiguous geometry replacement")
        blocks[0]["text"] = blocks[0]["text"].replace(old, text)
        r["geometry_text"] = text
        yield json.dumps(r, ensure_ascii=False) + "\n"


def run(a):
    reference = read(a.clean / "batch_protocol.json")
    cfg = read(a.clean / "summary.json")["config"]
    cohort = read(a.enrollment / "protocol.json")
    if digest(a.test) != cohort["manifests"]["test"]:
        raise ValueError("Wrong test manifest")
    by_id = {r["gid"]: None for r in cohort["roster"]}
    with a.test.open() as f:
        for line in f:
            row = json.loads(line)
            gid = row["garment_id"]
            if gid in by_id and row["task"] == "geo2con" and not row["compact_mirror"]:
                if by_id[gid] is not None:
                    raise ValueError("Duplicate clean input")
                by_id[gid] = line
    if not all(by_id.values()):
        raise ValueError("Missing clean input")
    a.out.mkdir(exist_ok=True, parents=True)
    records = a.out / "registered_records.jsonl"
    with TemporaryDirectory(dir=a.out) as td:
        tmp = Path(td) / "records"
        lines = (
            receipt_rows(a, cohort["roster"], by_id) if a.receipt else by_id.values()
        )
        tmp.write_text("".join(lines))
        if records.exists() and digest(tmp) != digest(records):
            raise ValueError("Registered rows changed")
        tmp.replace(records)
    adapter = Path(reference["adapter"])
    if (
        digest(adapter / "adapter_model.safetensors") != reference["adapter_sha256"]
        or digest(adapter / "adapter_config.json") != reference["adapter_config_sha256"]
        or digest(a.repo / cfg) != reference["config_sha256"]
    ):
        raise ValueError("Model or configuration changed")
    record_json(
        a.out / "protocol.json",
        dict(
            clean=digest(a.clean / "batch_protocol.json"),
            receipt=a.receipt or "original",
            action_library=digest(
                Path(__file__).with_name("test_mixed_missing_gathers.py")
            ),
            cohort=digest(a.enrollment / "protocol.json"),
            records=digest(records),
            runner=digest(Path(__file__).with_name("run_chunked_validation.py")),
        ),
    )
    subprocess.run(
        [
            sys.executable,
            str(Path(__file__).with_name("run_chunked_validation.py")),
            "--repo",
            str(a.repo),
            "--adapter",
            str(adapter),
            "--records",
            str(records),
            "--records-sha256",
            digest(records),
            "--expected-rev",
            reference["revision"],
            "--config",
            cfg,
            "--limit",
            str(len(by_id)),
            "--batch-size",
            str(reference["batch_size"]),
            "--out",
            str(a.out / "predictions"),
        ],
        check=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("test", "enrollment", "clean", "repo", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--receipt", choices=("plain", "full"))
    p.add_argument("--data", type=Path)
    a = p.parse_args()
    if a.receipt and not a.data:
        p.error("--receipt requires --data")
    run(a)
