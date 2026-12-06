"""Measure the batch wire cost of the actual held-out six-bit and eight-bit decisions."""

import argparse
import csv
import struct
from pathlib import Path

HEADER = struct.Struct(">ddB")


def pack(codes):
    stream = bytearray()
    bits = value = 0
    for code in codes:
        if not 0 <= code < 64:
            raise ValueError("Invalid six-bit value")
        value = (value << 6) | code
        bits += 6
        if bits >= 8:
            bits -= 8
            stream.append(value >> bits)
            value &= (1 << bits) - 1
    if bits:
        stream.append(value << (8 - bits))
    return bytes(stream)


def unpack(stream, count):
    if count < 0 or len(stream) != (6 * count + 7) // 8:
        raise ValueError("Unexpected frame length")
    codes = []
    bits = value = 0
    for byte in stream:
        value = (value << 8) | byte
        bits += 8
        while bits >= 6 and len(codes) < count:
            bits -= 6
            codes.append(value >> bits)
            value &= (1 << bits) - 1
    if value:
        raise ValueError("Nonzero trailing padding")
    return codes


def read(file):
    with file.open(newline="") as f:
        return list(csv.DictReader(f))


def calibration(rows):
    grid = sorted({float(r["length"]) for r in rows})
    if len(grid) != 17:
        raise ValueError("Expected the shared seventeen-point grid")
    indices = []
    for ed in (0, 1):
        rs = sorted(
            (
                r
                for r in rows
                if r["side"] == "right" and int(r["source_edition"]) == ed
            ),
            key=lambda r: int(r["index"]),
        )
        idx = next(i for i, r in enumerate(rs) if r["label"] != rs[0]["label"]) - 1
        if not 0 < idx < 16:
            raise ValueError("Invalid plateau")
        indices.append(idx)
    header = HEADER.pack(grid[0], grid[-1], 16 * indices[0] + indices[1])
    lo, hi, byte = HEADER.unpack(header)
    split = [lo + (hi - lo) * i / 16 for i in divmod(byte, 16)]
    if split != [grid[i] for i in indices]:
        raise ValueError(
            "This header does not exactly reconstruct the frozen breakpoint"
        )
    return header


def run(a):
    header = calibration(
        [r for r in read(a.grid) if r["group"] == "followup" and r["rank"] == "5"]
    )
    rows = read(a.scores)

    def values(method):
        samples = sorted(
            (r for r in rows if r["method"] == method),
            key=lambda r: (int(r["stratum"]), int(r["edition"]), r["side"]),
        )
        keys = [(r["stratum"], r["edition"], r["side"]) for r in samples]
        if (
            len(set(keys)) != 64
            or len(keys) != 64
            or any(r["joint"] != "1" for r in samples)
        ):
            raise ValueError("Expected 64 distinct passing paired commands")
        return keys, [int(r["wire"]) for r in samples]

    keys, six = values("joint6")
    other, eight = values("uniform8")
    if keys != other:
        raise ValueError("Different handoffs")
    result = []
    for n in range(1, len(six) + 1):
        stream = pack(six[:n])
        if unpack(stream, n) != six[:n]:
            raise ValueError("Failed to recover the transmitted native records")
        result.append(
            {
                "commands": n,
                "single_byte_frames": n,
                "shared_calibration_batch": len(stream),
                "calibration_header": len(header),
                "fresh_calibration_batch": len(header + stream),
                "uniform_eight_batch": len(bytes(eight[:n])),
            }
        )
    with a.out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(result[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("grid", "scores", "out"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
