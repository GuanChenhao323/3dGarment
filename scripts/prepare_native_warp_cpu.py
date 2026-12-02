"""Add the matching upstream CPU kernel compiler to a private copy of the GarmentCode Warp fork."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

WHEEL = "https://github.com/NVIDIA/warp/releases/download/v1.0.0-beta.6/warp_lang-1.0.0b6-py3-none-manylinux2014_x86_64.whl"
SHA = "0f6374eb498c1608302a7ce4a1f1e6feedafffb08cd2a54ce18753d6705ec7dd"


def install(src, destination):
    source = src / "warp"
    if (
        'version = "1.0.0-beta.6"' not in (source / "config.py").read_text()
        or not (source / "bin/warp.so").is_file()
    ):
        raise ValueError("Expected the pinned, built Linux GarmentCode Warp checkout")
    if destination.exists():
        raise FileExistsError(destination)
    with TemporaryDirectory(dir=destination.parent) as td:
        root = Path(td)
        wheel = root / "compiler.whl"
        h = hashlib.sha256()
        with urlopen(WHEEL, timeout=60) as stream, wheel.open("xb") as out:
            while chunk := stream.read(1024 * 1024):
                h.update(chunk)
                out.write(chunk)
        if h.hexdigest() != SHA:
            raise ValueError("Different official compiler archive")
        package = root / "install" / "warp"
        shutil.copytree(
            source, package, ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
        )
        lib = package / "bin/warp-clang.so"
        with (
            ZipFile(wheel) as archive,
            archive.open("warp/bin/warp-clang.so") as infile,
            lib.open("xb") as out,
        ):
            shutil.copyfileobj(infile, out)
        metadata = dict(
            wheel_sha256=SHA,
            compiler_sha256=hashlib.sha256(lib.read_bytes()).hexdigest(),
            native_sha256=hashlib.sha256(
                (package / "bin/warp.so").read_bytes()
            ).hexdigest(),
        )
        (package.parent / "cpu_compiler.json").write_text(
            json.dumps(metadata, indent=2)
        )
        os.rename(package.parent, destination)
    return metadata


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("destination", type=Path)
    args = p.parse_args()
    print(json.dumps(install(args.source, args.destination)))
