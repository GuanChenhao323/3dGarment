# Does deciding when to end a panel help?

The [order intervention](external-search.md) increased the number of images with a compatible first panel's edge actions. Most of those continuations disappeared around the first separator. We compare an intervention with reference information and a separate blind test. Both diagnostics stop at the second panel. Open seams may still connect to the wrong later panel. No geometry or drafting rule is scored here.

## Reference-selected restarts

Replay the original short search and check its tree against the archived tree with opener direction and flip ignored. Keep the actual direction and flip on every replayed path. For each target, collect all surviving prefixes whose edge actions could describe any one true panel, allowing cyclic starts. This explicitly uses reference information. Restart each eligible path with eight search slots, either letting it choose its next action or forcing just the first separator. On both sides only count a separator at the proposed position. Every subsequent action is free. We follow the prefixes long enough to include the longest possible reference second panel and its separator. Denominators include all 112 cases per input and model.

| Input and training | Eligible designs | Signed restarts | Original separator | Second panel after free restart | Second panel after forced separator |
|---|---:|---:|---:|---:|---:|
| Original, native | 32 | 123 | 16 | 0 | 14 |
| Original, contact | 96 | 377 | 18 | 0 | 46 |
| Filtered, native | 16 | 20 | 0 | 0 | 0 |
| Filtered, contact | 96 | 466 | 53 | 0 | 36 |

Both restarted searches include a separator at the proposed position on at least one path per eligible design. Forcing it reserves the whole next beam for continuations through that separator. With the original renders and contact training, the number of designs reaching correct second-panel edges increases from 9 to 80, of which 46 also match the separator. Simply having a separator somewhere in a high-scoring list is insufficient. This result is conditional on reference selection and the number of restarts varies. [Restart counts](../reports/panel_restarts.csv).

## Blind proposal with equal restart budgets

We next use only the model and the image to choose starts. We try each surviving first-panel path of three through ten edges before any separator, append NEXT and compute mean log probability including this action. Ranked takes the eight best. Stratified first takes the highest-scoring path of each available length, then fills spare slots in score order. Both obtain eight starts per design. Each start gets width eight through action 28, including its forced separator. We share computation when the same start occurs in both policies. This is more search than in the original single beam.

We collect each distinct prefix that reaches a second separator or valid end token during that search, including subsequently pruned paths. Every proposal is rescored by average log probability over the whole prefix. We seal predictions before checking the unsigned topology against the reference. The internal and original external sets each contain 112 cases. We did not run filtered images in this experiment.

| Training and input | Policy | First panel | Some pair in pool | Pair in first eight | Pair ranked first |
|---|---|---:|---:|---:|---:|
| Native, internal | Ranked | 63 | 55 | 50 | 37 |
| Native, internal | Stratified | 73 | 60 | 50 | 37 |
| Contact, internal | Ranked | 105 | 99 | 89 | 50 |
| Contact, internal | Stratified | 106 | 101 | 89 | 50 |
| Native, external | Ranked | 16 | 0 | 0 | 0 |
| Native, external | Stratified | 16 | 0 | 0 | 0 |
| Contact, external | Ranked | 24 | 19 | 0 | 0 |
| Contact, external | Stratified | 22 | 4 | 0 | 0 |

The external contact model proposes 6,510 distinct pairs summed over images with Ranked and 6,415 with Stratified. Stratification gains one compatible pair and loses sixteen at the design level. The first compatible rank ranges from 27 to 55 for Ranked and from 32 to 55 for Stratified. Only three of the nineteen Ranked designs have a compatible pair in which one panel actually closes a seam opened by the other. All four Stratified designs have such a pair. Internal ranks and external ranks differ substantially. These are exploratory comparisons on seven template families. [Counts](../reports/panel_boundary_scores.csv) and [paired transitions](../reports/panel_boundary_moves.csv) retain every design.

Ranking can only address the few designs for which a correct connected pair already exists. The next experiment should test explicit proposals for two panels and their shared seam addresses, measuring connected coverage before selection and rank after selection. The solver cannot change an absent connection in the current fixed graph. This result does not test the independent value of executing drafting rules.

## Replay

Use the [matched training and trace directories](external-search.md#replay) including the shell function both. The restart diagnostic uses reference information. The prediction command takes no target archive. Only the final scoring command and the post-hoc audit read it.

```bash
both scripts/restart_first_panel.py "${args[@]:0:4}" "$W/fit" "$W/search" "$W/blind" "$W/restart"
both scripts/predict_panel_boundaries.py "${args[@]:0:4}" "$W/fit" "$W/blind" "$W/proposals"
both scripts/score_panel_boundaries.py "$W/search" "$W/proposals" "$W/pairs"
PYTHONPATH="$PWD/scripts:$PWD" "${py[@]}" - "$W/search" "$W/proposals" <<'PY'
import sys
from pathlib import Path
from collections import Counter
from anonymous_pattern import CLOSE, OPEN, NEXT, END
from audit_external_search import linear
from predict_stitch_program import read,digest
from score_anonymous_beam import shape
from trace_panel_search import survival
from restart_first_panel import collapse

def connected(p):
    live=[]
    panel=0
    for t in p:
        if t in (NEXT,END):
            panel+=1
        elif OPEN<=t<CLOSE:
            live.append(panel)
        elif t>=CLOSE and live.pop(-(t-CLOSE+1))!=panel:
            return True
    return False

a,b=map(Path,sys.argv[1:])
aa,bb=(read(f/"all/done.json")["files"] for f in (a,b))
for method in ("ranked","stratified"):
    ranks=[]
    counts=Counter()
    for i in range(1,113):
        name=f"original_{i:03d}.json"
        assert digest(a/name)==aa[name] and digest(b/name)==bb[name]
        g=shape([s[0] for s in read(a/name)["steps"]])
        paths=[p for p,v in read(b/name)["contact"][method]["pairs"]]
        if survival(g,collapse(paths))["panel2"]:
            k=next(j for j,p in enumerate(paths,1) if survival(g,linear(p))["panel2"])
            ranks.append(k)
            counts["joined"]+=survival(g,collapse([p for p in paths if connected(p)]))["panel2"]
    print(method,len(ranks),counts["joined"],sorted(ranks))
PY
python -B -m pytest -q -p no:cacheprovider tests/test_panel_boundary_tables.py
```
