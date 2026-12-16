#!/usr/bin/env bash
# Sleep without occupying the GPU. Resume only against the original frozen paths.
set -euo pipefail
umask 077
py=$1
study=$2
fits=$3
validation=$4
rev=$5
exec 4>>"$study/input_recovery.lock"
flock -n 4
test "$rev" = 3858d262543f3f816e6892aed35ccfd75ac78fc5
gpu=$(awk '/waiting for paired validation 500 geometry on GPU-/ {print $NF}' "$validation/run.log" | sort -u)
[[ "$gpu" =~ ^GPU-[0-9a-f-]{36}$ ]]
grep -Fq "waiting for paired validation 500 program on $gpu" "$validation/run.log"
grep -Fq "waiting for 8B train geometry on $gpu" "$study/smoke_queue.log"
echo "$(date -Is) checking reserved inputs and original device $gpu before recovery"
"$py" -B -u - "$study/reserved_e1" "$gpu" <<'PY'
import hashlib,json,subprocess,sys,time
from pathlib import Path
dest=Path(sys.argv[1])
def load(name,expected):
    buf=(dest/name).read_bytes()
    if hashlib.sha256(buf).hexdigest()!=expected:
        raise ValueError("Unexpected test manifest")
    return json.loads(buf)
load("plan.json","61e005e3c76b37dedf7ab5ee2b60458eb2f29bf9b3f3864397ec11829f00440f")
data=load("inputs.json","cd86883785f9331ce111bda7bdbd80ff1b8de09587c37c4ee0516d66e593c5c9")
paths=[Path(r["images"][0]) for r in data["cases"]]
assert len(paths)==2000
def ready(p):
    try:
        with p.open("rb") as f:
            return bool(f.read(1))
    except OSError:
        return False
def visible():
    try:
        ids=subprocess.check_output(
            ["nvidia-smi","--query-gpu=uuid","--format=csv,noheader"],
            text=True,stderr=subprocess.DEVNULL,timeout=15)
    except (OSError,subprocess.SubprocessError):
        return False
    return sys.argv[2] in ids.splitlines()
wait_for=paths[1704]
last=None
while True:
    state=(ready(wait_for) and ready(paths[0]) and ready(paths[-1]),visible())
    if state!=last:
        print("Input probes readable:",state[0],"original device visible:",state[1])
        last=state
    if all(state):
        missing=next((p for p in paths if not p.is_file()),None)
        if missing is None:
            break
        wait_for=missing
    time.sleep(300)
print("Original paths and device restored")
PY
# The external job holds the external lock throughout its GPU and CPU phases.
exec 5>>"$study/external_fronts.lock"
flock 5
test ! -f "$study/reserved_e1/harvest_sensitivity.json"
echo "$(date -Is) returning to the frozen driver"
exec bash scripts/run_reserved_endpoint.sh "$py" "$study" "$fits" "$validation" "$rev"
