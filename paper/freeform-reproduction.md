# Rebuilding the short development manuscript

[Read the paper](freeform.pdf) · [Editable text](freeform.md.in) · [Figure and table code](../scripts/build_freeform.py) · [Longer experiment record](stitch_program.md)

The paper describes development experiments through 18 December. The 8B generator, the separate vector and closure experiment and the editing screen have different inputs to their solvers. A shared development image can appear in all three. Their scores must never be added. The main reserved evaluation follows a [separate protocol](../docs/reserved-e1.md). Its incomplete predictions contribute no result to these pages.

## Build without training data

From the repository root with Python 3, ReportLab 4.4.9 and pytest, run the following. The figure on the first page is a constructed example. The other plots and numerical tables read the release CSVs directly. The build replaces only the manuscript PDF. Source blocks beginning with @ select the corresponding figure or table function.

```bash
python -B -m pytest -q -p no:cacheprovider tests/test_freeform_evidence.py
python -B scripts/build_freeform.py
```

## Evidence by section

| Manuscript section | Provenance | What is held fixed |
|---|---|---|
| 1. Cuff example | 180 mm receiver with illustrative excess and ratio | Endpoints of the receiver remain unchanged |
| 2. Instructions | [Supervision](../docs/data_card_freeze.md), [source audit](../docs/declaration-trace.md) | One declared instruction per stitch, retained even when the source lengths disagree |
| 3. Prediction | [8B setup](../docs/paired-validation.md), [lookup fitting](../docs/instruction-capacity.md) | Training split, evaluation prompt, shared grammar and final vertex budget |
| 4. Independent generation | [Paired results](../docs/paired8-results.md), [lookup contrasts](../reports/paired8_lookup_pairs.csv) | All 500 attempts in each denominator. Contrasts within one generator reuse its original drawing |
| 5. Coverage | [Construction](../docs/closure-feedback-results.md), [shared planner](../docs/t2-reversal-results.md), [8B replay](../docs/t2-8b-results.md) | Initial reference assignment held fixed when executing and checking each drawing |
| 6. Orientation | [Static mesh](../docs/seam-parity-results.md), [source convention](../docs/native-flip-results.md), [paired sensitivity](../docs/replay-sewn-inventory-results.md) | Single fixed plan per image. Five-node diagram is schematic. Program replay cannot confirm the unavailable source records |
| 7. Curve bounds | [8B analysis](../docs/handle-reach-results.md) | Privileged declarations on complete drawings only, arcs pinned, 10 mm L1 control radius |
| 8. Transfer | [External views](../docs/external-fronts.md), [edits](../docs/design-edit-results.md), [DXF and assembly](../docs/permission-transfer.md) | 112 external inputs, 115 eligible edit parents from 500 attempts, 20 selected trajectories |

Numerical reproduction of the underlying inference, independent correspondence and projection requires the separately authorized server environment. The Git repository contains the code and aggregate evidence. No prompts, images, private garment descriptions, checkpoints or per-design prediction records are embedded in this PDF.
