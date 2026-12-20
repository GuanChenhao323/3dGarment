# Transferring individual operations still loses complete programs

[Protocol](cross-draft-fields.md) · [Counts](../reports/crossfields_counts.csv) · [Paired changes](../reports/crossfields_pairs.csv) · [Lost designs](../reports/crossfields_rescue.csv) · [Decision](../reports/crossfields_gate.csv)

Among the same 500 first proposals, **106** had a complete program with role transfer at compatible ports, against **110** with the original Ordinal reader. Relative to Ordinal, three designs gained and seven lost a full hit. The difference was −0.8 percentage points, with a 95% grouped interval of −1.95 to +0.22 points. The same-image model did beat a rotated control by 19 designs (+3.8 points, interval +1.69 to +6.15). Alignment with the image helps compared with transferring unrelated instructions, but that comparison alone would overstate the case for a second model.

| How to locate the source | All types | With donor | Full transfer | Change roles only | Change amounts only |
|---|---:|---:|---:|---:|---:|
| No transfer | 174 | 168 | 110 | 110 | 110 |
| Same panel pair, uniform operation | 191 | 173 | 105 | 104 | 110 |
| Also require permutation and flips | 192 | 175 | 107 | 106 | 110 |
| Each compatible port separately | 191 | 174 | 107 | 106 | 110 |
| Rotated compatible ports | 132 | 119 | 86 | 87 | 108 |

All types and With donor refer to the first two transfer columns that change roles. The last three columns count complete programs including amounts. When changing role, we carry the value needed to instantiate the new command. When changing amount, we require the same type and donor. This split partitions the stitches affected. One design can be exposed to both interventions. Every role intervention reproduced the whole-transfer type and donor outcomes. Every amount intervention preserved the original types and donors.

Of 12 designs lost on unrestricted pooled transfer, three recovered when leaving amounts on unchanged roles alone and two others recovered when requiring compatible ranks and flips. Seven were recovered by neither change individually. Compatible port role transfer recovered five of the 12 but still incurred seven losses overall. Pooled amount transfer had four gains and four losses despite no aggregate change. There was no net benefit to moving forward with the drawing test. Port Role recovered two of 111 unfamiliar designs against three for Ordinal, and zero of the 42 novel graphs.

## Replay

Use the [preceding study](cross-draft-contact-results.md) and revision 62cafe26. Run each line on eight recipients with `--first`, then all 500 without it, then verify with `--published`. Predictions f5d5a9bc and grades 73e3df46. All pooled and original per-design grades were reproduced.

```sh
python -B experiments/structure/cross_draft_fields.py "$val" "$addr" "$star" "$paired" execute
python -B experiments/structure/cross_draft_fields.py "$val" "$addr" "$star" "$paired" grade --refs "$refs"
```
