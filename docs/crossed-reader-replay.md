# Reproduce the layout and reader comparison

[Protocol](crossed-readers.md) · [Sealed command generation](../experiments/structure/predict_cross_reader.py) · [Projection](../experiments/structure/execute_cross_reader.py) · [Attachment](../experiments/structure/attach_cross_reader.py) · [Rematching](../experiments/structure/grade_cross_reader.py)

Use the [Height environment](height-study-replay.md) and the S245 and S246 drawing and grading receipts from that procedure. Retain the [S264 Python configuration](gather-response-results.md#reproduction). Use only the server's private output tree. No rendered images, per-design identifiers, checkpoints, coordinates or case-level assignments belong in the repository.

## Predictions and solutions

Freeze the image-conditioned instructions without reading grades. Reproduce lookup on both layouts and image predictions on the original Height layout. Materialize the predicted and cyclically displaced instruction lists on both layouts, then carry out projections. Cached solutions require identical geometry and instructions. The shifted image is 250 ranks away for both branches of the command predictor. It does not change the layout image.

The first two commands in each block generate and reproduce the first eight records. Use `--published` with `--full` only to verify a completed release. All stages check the parent receipts.

```bash
taskset -c 27 "${cpu[@]}" -m experiments.structure.predict_cross_reader "$ft" "$data" "$serial" "$plain" "$star" "$v/features" "$v/../features"
taskset -c 27 "${cpu[@]}" -m experiments.structure.predict_cross_reader "$ft" "$data" "$serial" "$plain" "$star" "$v/features" "$v/../features" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.predict_cross_reader "$ft" "$data" "$serial" "$plain" "$star" "$v/features" "$v/../features" --full
sha256sum "$star/cross_reader_draw"/{first,all}/done.json
taskset -c 27 "${cpu[@]}" -m experiments.structure.execute_cross_reader "$star" "$(sha256sum "$star/cross_reader_draw/all/done.json"|cut -d' ' -f1)"
taskset -c 27 "${cpu[@]}" -m experiments.structure.execute_cross_reader "$star" "$(sha256sum "$star/cross_reader_draw/all/done.json"|cut -d' ' -f1)" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.execute_cross_reader "$star" "$(sha256sum "$star/cross_reader_draw/all/done.json"|cut -d' ' -f1)" --full
sha256sum "$star/cross_reader_execute"/{first,all}/done.json
```

## Independent grading

The attachment pass only needs the blind predictions and the sealed S245 and S246 scores. It restores the existing lookup projection and uses its initial reference map. Both instruction agreement and fulfillment on this frozen drawing must hold for joint success, along with prior geometric verification. Check that attaching lookup itself reproduces all archived fields. For re-execution retain the initial assignment to evaluate operations and rematch the projected drawing to evaluate geometry. Grade each distinct solution once per drawing. An unchanged Height prediction must reproduce the historical final outcome.

```bash
taskset -c 27 "${cpu[@]}" -m experiments.structure.attach_cross_reader "$star" "$paired" "$refs"
taskset -c 27 "${cpu[@]}" -m experiments.structure.attach_cross_reader "$star" "$paired" "$refs" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.attach_cross_reader "$star" "$paired" "$refs" --full
sha256sum "$star/cross_reader_attach"/{first,all}/done.json
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_cross_reader "$star" "$paired" "$refs" "$(sha256sum "$star/cross_reader_attach/all/done.json"|cut -d' ' -f1)" "$(sha256sum "$star/cross_reader_execute/all/done.json"|cut -d' ' -f1)"
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_cross_reader "$star" "$paired" "$refs" "$(sha256sum "$star/cross_reader_attach/all/done.json"|cut -d' ' -f1)" "$(sha256sum "$star/cross_reader_execute/all/done.json"|cut -d' ' -f1)" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_cross_reader "$star" "$paired" "$refs" "$(sha256sum "$star/cross_reader_attach/all/done.json"|cut -d' ' -f1)" "$(sha256sum "$star/cross_reader_execute/all/done.json"|cut -d' ' -f1)" --full
sha256sum "$star/cross_reader_grade"/{first,all}/done.json
```

## Diagnostic transitions

```bash
set -o pipefail
taskset -c 27 "${cpu[@]}" -m experiments.structure.audit_crossed_transitions "$star" "$(sha256sum "$star/cross_reader_grade/all/done.json"|cut -d' ' -f1)" | cmp - reports/cross_transitions.csv
taskset -c 27 "${cpu[@]}" -m experiments.structure.audit_crossed_transitions "$star" "$(sha256sum "$star/cross_reader_grade/all/done.json"|cut -d' ' -f1)" --counts | cmp - reports/cross_split.csv
```

The [transition audit](../experiments/structure/audit_crossed_transitions.py) counts every design once in each population and layout. Each stage reports the first failing test in this order. Generation and projection must return successfully. The initial assignment must be complete, the instruction list correct, and every matched seam within tolerance. The drawing must then pass cutting, retain its assignment after rematching, pass T2 and fulfill all of its own requests. A recorded failure can conceal other failures further down the list.

## Reading the results

The [paired table](../reports/cross_reader_pairs.csv) uses one row per contrast and metric in each population. The sign is first minus second. Layout contrasts subtract Marginal from Height. The interaction subtracts the Marginal reader effect from the Height reader effect. Total compares Height with its own reader against Marginal with lookup. Positive and negative count input designs by sign. The interaction can have magnitude two. A positive change in cutting failures is adverse. Delta and interval limits are in millionths of a unit. Divide binary values by 10,000 to obtain percentage points. Raw drawing command columns are placeholders excluded by `has_commands=0`.

Check `tests/test_cross_attach_reports.py`, `tests/test_cross_reader_reports.py` and `tests/test_cross_transitions.py`. The separate [selection bound](cross-reader-opportunity-results.md) makes no use of re-executed grades.

## Reuse audit

Check that identical anonymous action streams give identical raw drawings. The selected panel options can differ even when the anonymous actions agree. For a shared drawing require the same projection whenever the instructions agree. Count differences in binary outcomes on the cases with different options. This script prints aggregate counts only.

```bash
taskset -c 27 "${cpu[@]}" - "$star" <<'PY'
import sys,json,collections
from pathlib import Path
root=Path(sys.argv[1])
freq=collections.Counter()
for i in range(1,501):
    def row(folder):
        return json.loads((root/folder/f"case_{i:03d}.json").read_bytes())
    x=row("cross_reader_execute")
    freq["solves"]+=x["computed"]
    h=row("height_draw")["plans"]["height"]
    m=row("supervision_draw")["plans"]["marginal"]
    if h["actions"]==m["actions"]:
        freq["same_stream"]+=1
        a,b=(x["outputs"][k] for k in ("height","marginal"))
        p,q=row("draw_height_programs"),row("draw_supervision")
        assert p["entries"][p["owners"]["height"]]["drawing"]==q["entries"][q["owners"]["marginal"]]["drawing"]
        freq["same_picks"]+=h["picks"]==m["picks"]
        rec=row("cross_reader_grade")["scores"]
        for k in ("mode","image","shift"):
            if h["picks"]!=m["picks"]:
                for field in ("joint","full_rule","t2","verified"):
                    freq["different_options",k,field]+=rec["height"][k][field]!=rec["marginal"][k][field]
            same=a["rules"][k]==b["rules"][k]
            if h["picks"]==m["picks"]: assert same
            if same: assert a["solutions"][k]==b["solutions"][k]
            freq["same_rules",k]+=same
            freq["same_projected",k]+=a["solutions"][k]==b["solutions"][k]
    for name,r in x["outputs"].items():
        for k in ("image","shift"):
            freq[name,k]+=r["rules"]["mode"]!=r["rules"][k]
print(freq)
PY
```

## Receipts

| Stage | Implementation | First eight | Full run |
|---|---|---|---|
| Prediction | `74170fdb` | `079a01e18ba524b0` | `c2d0591a2a1477fe` |
| Projection | `74170fdb` | `ac00d7e44c0703cc` | `9338e6e4888388ba` |
| Attachment | `343765ee` | `b2b1c4600d238746` | `e12cb95019ffed76` |
| Independent grading | `9e16f01e` | `01c17071a17c4d00` | `a90831e739cac367` |

The original plan is `062da95c`. The transition audit is `9a6c5efc`. One contrast (shifted-reader F1 across layouts on the 42 novel graphs) has an exact mean of 32,096.5 ppm. The floating-point mean in the resampling helper rounds to 32,097 ppm. Use the integer sum divided by the group size for further calculations.
