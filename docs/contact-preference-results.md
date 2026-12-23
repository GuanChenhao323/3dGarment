# S76–77. Can a selector learn which changes to accept?

We compared [five selection rules](contact-preference.md) on identical [S74 candidate sets](port-neighborhood-results.md). Each candidate is a predicted assembly. The selection stage sees no reference outlines, pairings or operation labels. The targets used for scoring are anonymous panel multigraphs with seam multiplicities. The finer contour metric also checks cyclic boundary structure. Neither metric checks continuous coordinates or successful execution of the commands.

## What the selector could learn

[Training support](../reports/contact_preference_training.csv) comes from a separate generator fitted on the first 8,000 training inputs. It produced 81,447 named assemblies on 2,000 other training inputs. Merging equivalent graphs within images left 52,669 alternatives. In 350 lists no alternative matched the target. In 1,213 the incumbent was correct and in 437 another candidate was correct. The 1,650 informative lists yielded 33,586 positive–negative pairs. Each list contributed one unit of weight regardless of its size.

For 219 queries the correct graph had never occurred in the 8,000-image fit. Only 67 offered a positive, including 19 incumbent hits and 48 opportunities to correct an error. This is the training support available for the hardest decision. At development time the original S74 generator uses 10,000 training inputs. A graph is unfamiliar there only if it was absent from all 10,000.

## Development results

[Totals](../reports/contact_preference.csv) and [paired differences](../reports/contact_preference_pairs.csv) include all 500 inputs. The 111 and 42 columns count hits on designs with an unfamiliar contour or unfamiliar graph, respectively. They are overlapping subsets. Opportunities count graph hits among the seven unfamiliar targets made reachable by deferring role agreement.

| Selection | Graph / 500 | Contour / 500 | Graph / 111 | Contour / 111 | Graph / 42 | Contour / 42 | Opportunities / 7 |
|---|---:|---:|---:|---:|---:|---:|---:|
| S73 incumbent | 317 | 185 | 26 | 3 | 4 | 1 | 1 |
| Base | 311 | 175 | 26 | 1 | 4 | 1 | 1 |
| Local | 328 | 184 | 32 | 4 | 3 | 2 | 1 |
| Shift | 97 | 62 | 5 | 1 | 1 | 1 | 1 |
| Shuffle | 7 | 5 | 1 | 0 | 0 | 0 | 0 |

Local changed 180 selections. It corrected 54 incumbent errors and introduced 43. Across 325 reference groups, 10,000 group bootstrap draws gave a descriptive 95% interval of −1.81 to +6.11 percentage points for the 2.20 point graph difference. Against Base the graph difference was +3.40 points with an interval of +0.40 to +6.50. The 97 hits with the local image shifted suggest the model uses the additional image features. These results do not establish an improvement over S73. All selectors receive candidates from the correct image, including Shift. The shuffled model changes every selection and is a weak control.

Local gained 25 exact contours and lost 26. On unfamiliar graphs it changed 33 selections, gained two and lost three. The +11 graph difference overall thus consists of +12 on familiar graphs and −1 on unfamiliar graphs. Only 16 of the 42 unfamiliar graphs were reachable. Local recovered three of those 16. It missed the [advance criterion](../reports/contact_preference_gate.csv) on unfamiliar graphs and overall contours. We retain the existing generator and do not pass this selector on to geometry or simulation.

## Reproduction

Use the [S74 archives and environment](port-neighborhood-results.md#reproduction), including the training feature bank. The shadow search takes an additional fit and 2,000 searches on training images. Run each stage in order. On a fresh run use `--first` and then no flag for the shadow search and the grader. The two fit script calls each perform their own pilot and full run when `--published` is removed. The grader pins all three full receipts.

```bash
s=experiments/structure
args=("$ft" "$star" "$paired" "$v/features" "$v/../features")
"${cpu[@]}" "$s/port_shadow.py" "${args[@]}" --published
sha=b091afd5821fa1f8d160b256240fd3de5fb629854f8c0a4f1612fb4c35e72375
fit=7dddcbe9eb2d58afd2980ab0b3f8548f2c8d92ac0d8a7e033717ba1ff3bdd48e
"${cpu[@]}" "$s/fit_contact_preference.py" "${args[@]}" --shadow-hash "$sha" --published
"${cpu[@]}" "$s/fit_contact_preference.py" "${args[@]}" --shadow-hash "$sha" --fit-hash "$fit" --published
"${cpu[@]}" "$s/grade_contact_preference.py" "$ft" "$star" "$paired" "$refs" --published
```
