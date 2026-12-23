# Requiring early agreement on sewing instructions can exclude the intended graph

[Protocol](port-agreement.md) · [Aggregates](../reports/port_agreement.csv) · [Implementation](../experiments/structure/port_agreement.py)

We held each of the four proposals from [S71](port-profiles-results.md) fixed. We enumerated new assemblies using their local options, changing which messages had to agree across panel boundaries. The independent evaluator checks the resulting multigraph up to renaming. All searches finished.

| Typed lists on 42 unfamiliar graphs | Direct | With agreement | Defer operation and donor | Keep only multiplicities | Local upper bound |
|---|---:|---:|---:|---:|---:|
| Original | 6 | 8 | 8 | 8 | 8 |
| Named diversity | 3 | 9 | 16 | 16 | 17 |
| Profile diversity | 3 | 6 | 13 | 13 | 18 |

Removing just the operation and donor from the reciprocal checks closed seven of eight missing cases under Named and seven of twelve under Profile. These are separate results on overlapping inputs. Removing flips and contact ordinals added no hits. Plain was unchanged throughout the two relaxations as expected. Under Named even the loose profile bound excludes 25 of 42 targets.

On 500 inputs the corresponding Typed Named change was 399 to 428, Typed Profile 383 to 413. On 111 unfamiliar contours the same graph counts were 50 to 65 and 40 to 58. We are measuring graph support, without requiring correct cyclic boundaries or dimensions. No reference-free selection result follows.

The next comparison should keep the panel proposals and their original image scores, remove role agreement during assembly, and then predict roles from the completed layout. The test must return a single prediction before scoring. On the [server](port-panel-results.md#replay) run `"${cpu[@]}" "$s/port_agreement.py" "$ft" "$star" "$paired" "$refs" --published` or first use `--first` and then no flag.
