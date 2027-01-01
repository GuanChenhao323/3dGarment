# S484. Numerical support at a fixed direction and code

[Protocol](incident-witness.md) · [Implementation](../experiments/structure/incident_witness.py) · [Counts](../reports/incident_witness_scores.csv)

Use the labels chosen from the image and graph, including each gather subtype. Only the Layout column is autonomous. All subsequent columns allow answer-assisted selection on the same sewn order, with one component assignment for the entire garment. Three permits the best of the three frozen S483 outputs separately for each panel pair. Local searches observed vectors and medians at the same address. Shared permits any address but keeps the same ordered code. Each proposed vector stays intact.

| Reader and condition | Directed | Layout | Three | Local | Shared | One replacement | Two or more |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pair Mix | 210 | 122 | 129 | 199 | 210 | 7 | 81 |
| Newly correct over Height | 14 | 1 | 2 | 13 | 14 | 1 | 12 |
| Incident Mix | 213 | 123 | 131 | 202 | 213 | 8 | 82 |
| Newly correct over Height | 17 | 1 | 3 | 16 | 17 | 2 | 14 |

These are conditional counts within 500, with overlapping rows. The last two columns minimize substitutions from Layout under Shared. Zero replacements reproduced each archived numerical success. Allowing another label with identical types and donors did not increase support. Even in the 42 unfamiliar graphs, the one and two newly correct directions admitted same-address solutions. Each required multiple replacements and none was solved by Three. This subset is too small to estimate a generalization rate.

The selected Pair reader met both conditions for examining retrieval within a fixed code. The bank contains a solution for all 14 new cases, while the existing three policies jointly cover only two. It remains unknown how to select the right amounts from an image.

## Reproduction

Use the [S483 archives and environment](incident-amounts-results.md#reproduction). The server rebuilds the S460 training bank and checks the program archive before each pass.

```bash
run_stage experiments.structure.incident_witness "$ROOT" "$PAIRED" "$REFS" "$DATA"
python -B -m pytest -q -p no:cacheprovider tests/test_incident_witness*.py
```

Protocol 286bc88d, audit 0a2c9a52, aggregate c013a2e1. Full receipt `9075d19b55e0785fa443f1b45f450f92a524500fb4804493c95e341c94613eb5`.
