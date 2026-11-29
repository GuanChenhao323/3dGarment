"""Read the shared body archive once and prepare only the registered physics colliders."""

import argparse
import hashlib
import json
import re
import tarfile
import time
from pathlib import Path, PurePosixPath

import igl
import numpy as np
import trimesh
import yaml


def read(p):
    return json.loads(p.read_text())


def sha(data):
    return hashlib.sha256(data).hexdigest()


def persist(path, record):
    if path.exists():
        if read(path) != record:
            raise ValueError("Registered body selection changed")
    else:
        with path.open("x") as out:
            json.dump(record, out, indent=2)


class PacedReader:
    def __init__(self, handle):
        self.handle = handle
        self.start = time.monotonic()
        self.n = 0

    def read(self, n):
        data = self.handle.read(n)
        self.n += len(data)
        delay = self.n / (16 * 1024**2) - (time.monotonic() - self.start)
        if delay > 0:
            time.sleep(delay)
        return data


def connectivity(faces):
    f = np.sort(faces, axis=1)
    return sha(f[np.lexsort(f.T)].astype("<i4").tobytes())


def convert(raw):
    vertices, faces = [], []
    for line in raw.splitlines():
        fields = line.split()
        if not fields:
            continue
        if fields[0] == b"v":
            vertices.append([float(v) for v in fields[1:4]])
        elif fields[0] == b"f":
            face = [int(t.split(b"/")[0]) for t in fields[1:]]
            if len(face) != 3 or min(face) <= 0:
                raise ValueError("Expected positive triangle OBJ indices")
            faces.append([v - 1 for v in face])
    v, f = np.asarray(vertices), np.asarray(faces)
    if not len(f) or not np.isfinite(v).all() or f.max() >= len(v):
        raise ValueError("Invalid native body geometry")
    return v, f


def run(a):
    a.out.mkdir(parents=True, exist_ok=True)
    requested = {}
    registrations = {}
    for reg in a.registration:
        registrations[str(reg)] = sha(reg.read_bytes())
        ids = sorted(
            read(reg)["cases"], key=lambda s: hashlib.sha256(s.encode()).digest()
        )[:4]
        for gid in ids:
            batch, body, sid = gid.split("__")
            if body != "default_body":
                raise ValueError("Expected frozen default-body donors")
            path = (
                a.dataset
                / batch
                / "random_body"
                / sid
                / (sid + "_body_measurements.yaml")
            )
            name = yaml.safe_load(path.read_text())["body"]["body_sample"]
            if not re.fullmatch(r"\w+", name):
                raise ValueError("Unexpected archive body identifier")
            requested.setdefault(name, []).append(
                {"donor": gid, "measurements": str(path), "sha": sha(path.read_bytes())}
            )
    templates = {}
    for name in ("mean_all", "f_smpl_average_A40"):
        v, f = igl.read_triangle_mesh(str(a.template_dir / (name + ".obj")))
        templates[connectivity(f)] = ("ggg" if name == "mean_all" else "smpl", len(v))
    persist(
        a.out / "protocol.json",
        {
            "source": sha(Path(__file__).read_bytes()),
            "registrations": registrations,
            "bodies": requested,
            "archive": str(a.archive),
            "bytes": a.archive.stat().st_size,
            "selection": "first four original hash-ranked designs in each roster; one rate-limited archive pass",
        },
    )
    left = set(requested)
    results = {}
    for name in requested:
        spec = a.out / (name + ".json")
        if spec.exists():
            item = read(spec)
            if (
                item["ply_sha256"] != sha((a.out / (name + ".ply")).read_bytes())
                or item["body"] != name
            ):
                raise ValueError("Stored collider failed verification")
            results[name] = item
            left.remove(name)
    if left:
        with (
            a.archive.open("rb") as source,
            tarfile.open(
                fileobj=PacedReader(source), mode="r|gz", bufsize=1024**2
            ) as archive,
        ):
            for member in archive:
                path = PurePosixPath(member.name)
                if (
                    not member.isfile()
                    or path.parent.name != "meshes"
                    or path.suffix != ".obj"
                    or path.stem not in left
                ):
                    continue
                with archive.extractfile(member) as fp:
                    raw = fp.read()
                v, f = convert(raw)
                signature = connectivity(f)
                if signature not in templates or len(v) != templates[signature][1]:
                    raise ValueError(
                        f"Unverified body vertex labeling for {path.name}: {len(v)} vertices, {len(f)} triangles"
                    )
                mesh = trimesh.Trimesh(vertices=v, faces=f, process=False)
                dest = a.out / (path.stem + ".ply")
                encoded = mesh.export(file_type="ply")
                with dest.open("wb") as out:
                    out.write(encoded)
                pv, pf = igl.read_triangle_mesh(str(dest))
                if not np.array_equal(f, pf) or not np.allclose(
                    v, pv, atol=1e-6, rtol=0
                ):
                    raise ValueError("Converted collider did not preserve native mesh")
                item = {
                    "body": path.stem,
                    "archive_member": str(path),
                    "original_sha256": sha(raw),
                    "ply_sha256": sha(encoded),
                    "connectivity": signature,
                    "segmentation": templates[signature][0],
                    "vertices": len(v),
                    "triangles": len(f),
                }
                persist(a.out / (path.stem + ".json"), item)
                results[path.stem] = item
                left.remove(path.stem)
                if not left:
                    break
    if left:
        raise ValueError(f"Missing registered colliders: {sorted(left)}")
    persist(a.out / "summary.json", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dataset", "template-dir", "archive", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--registration", type=Path, action="append", required=True)
    run(p.parse_args())
