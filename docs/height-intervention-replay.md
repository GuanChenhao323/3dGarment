# Reproducing the role and amount interventions

[Protocol](height-interventions.md) · [Evaluator](../experiments/structure/height_interventions.py) · [Synthetic tests](../tests/test_height_interventions.py)

Use the [height study environment](height-study-replay.md) on the private research server. Keep references out of generation. Run each block only after its independent geometric grades have been sealed. The first command checks eight images. The second reproduces every pilot record. The last processes all 500. Use `--published` with the full command only after the four aggregate reports have been published. The two arms use different proposals.

## Height with its own instructions

```bash
taskset -c 27 "${cpu[@]}" -m experiments.structure.height_interventions "$star" "$paired" "$refs" height b78431e620a1f460d239ab21b70d7a18a8ac986b700f94e964c993071b839fd9 "$(sha256sum "$star/grade_height_programs/all/done.json" |cut -d' ' -f1)"
taskset -c 27 "${cpu[@]}" -m experiments.structure.height_interventions "$star" "$paired" "$refs" height b78431e620a1f460d239ab21b70d7a18a8ac986b700f94e964c993071b839fd9 "$(sha256sum "$star/grade_height_programs/all/done.json" |cut -d' ' -f1)" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.height_interventions "$star" "$paired" "$refs" height b78431e620a1f460d239ab21b70d7a18a8ac986b700f94e964c993071b839fd9 "$(sha256sum "$star/grade_height_programs/all/done.json" |cut -d' ' -f1)" --full
```

## Direct with instructions from the training lookup

```bash
taskset -c 27 "${cpu[@]}" -m experiments.structure.height_interventions "$star" "$paired" "$refs" direct 5853bf71da026cf0c9c16abec02e65ed7e218824ba771d5d9b87906e4db5384b "$(sha256sum "$star/grade_supervision/all/done.json" |cut -d' ' -f1)"
taskset -c 27 "${cpu[@]}" -m experiments.structure.height_interventions "$star" "$paired" "$refs" direct 5853bf71da026cf0c9c16abec02e65ed7e218824ba771d5d9b87906e4db5384b "$(sha256sum "$star/grade_supervision/all/done.json" |cut -d' ' -f1)" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.height_interventions "$star" "$paired" "$refs" direct 5853bf71da026cf0c9c16abec02e65ed7e218824ba771d5d9b87906e4db5384b "$(sha256sum "$star/grade_supervision/all/done.json" |cut -d' ' -f1)" --full
```

## Implementation check

A separate regression on completed historical outputs uses the first eight fully matched Joint drawings in rank order. For this test only, we pass the stored Interval instructions through the same interface as a lookup. Each exact replacement must reproduce the historical Declared outcome on every field. The replay uses no S245 or S246 geometry grades and contributes no images to the comparisons.

```bash
taskset -c 27 "${cpu[@]}" - "$star" "$paired" "$refs" <<'PY'
from experiments.structure import height_interventions as h
from pathlib import Path
import sys
root,paired,refs=map(Path,sys.argv[1:])
old=h.draw.old
sources={k:old.bind(root/k,v) for k,v in {"neutral_grade":h.prior.NEUTRAL,**{k:h.draw.prior.ARCHIVES[k] for k in ("draw","neutral_joint")}}.items()}
n=0
for i,ref in enumerate(old.cohort(paired,refs),1):
    grade=old.checked(root/"neutral_grade",sources["neutral_grade"],i)
    if not grade["scores"]["raw"]["complete"]:continue
    dr=old.checked(root/"draw",sources["draw"],i)
    orig=old.checked(root/"neutral_joint",sources["neutral_joint"],i)
    assert all(grade["input"][k]==sources[k][f"case_{i:03d}.json"] for k in ("draw","neutral_joint"))
    drawing=dr["drawings"][dr["owners"]["joint"]]["free"]["drawing"]
    z={"drawing":drawing,"solutions":{"direct_mode":orig["solutions"]["interval"]},"rules":{"direct_mode":orig["rules"]["interval"]}}
    scores={"original":h.subset(grade["scores"]["interval"]),"raw":h.subset(grade["scores"]["raw"])}
    proof=h.simulate(z,"direct","mode",ref,scores)
    assert scores["exact"]==h.subset(grade["scores"]["declared"])
    n+=1
    if n==8:break
assert n==8
print("historical exact declaration check",n)
PY
```
