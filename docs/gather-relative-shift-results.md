# S440. A shared correction still loses seven recoverable designs

[Protocol](gather-relative-shift.md) · [Feasibility](../reports/gather_relative_scores.csv) · [Sources](../reports/gather_relative_origins.csv) · [Gate](../reports/gather_relative_gate.csv)

On the same 500 development images, 189 drawings had a complete initial geometric map and 152 also had every operation and direction right. The original Graph fusion commands passed on 97. Of the other 55, 13 had an ease error outside this intervention. None required a change to a fixed gather. All the remaining 42 admitted a correction when a reference could set every variable gather independently. These are command checks. Neither projection nor cutting is included.

| Grouping | Variables on 152 | Additional passes with shared ratio | Shared offset | Shared multiplier |
|---|---:|---:|---:|---:|
| Independent stitches | 234 | 42 | 42 | 42 |
| Directed panel pair | 150 | 42 | 42 | 42 |
| Connected variable gathers | 94 | 37 | 35 | 35 |
| Entire drawing | 47 | 14 | 12 | 14 |
| Reference call | 54 | 17 | 14 | 16 |

All methods protect every seam within each affected group. A common multiplier on each connected component recovered 35 of 42 opportunities (83.3%) and saved 56 of 150 parameters. It missed the 90% requirement and fell below the absolute control. Across all 152 drawings, 83 components contained a gather error. Twelve required multiple multipliers. Even with a reference assigning the groups the sum of their minimum counts was 97 across those 83 components. We do not promote the shared multiplier.

## Provenance of the errors

We joined each address to the original harvested instruction, verified all 2,592 reference gathers and recomputed the declared ratio from the two coefficients and the optional program factor. The [harvester](../sewable/harvest/hooks.py) orients a quotient of the two interface coefficients after applying any explained factor. Separate sections of an interface can carry different coefficients. In GarmentCode at d4496299 the [paneled skirt](https://github.com/maria-korosteleva/GarmentCode/blob/d449629979028123a5c4dc9e732a2ec19b7fce31/assets/garment_programs/skirt_paneled.py) can specify different front and back targets. Common call identity cannot establish equality.

Of 209 failed gathers, 193 came from MetaGarment joins. None of these 193 had a unique eligible named ruffle path under [S227](gather-parameter-bound-results.md). Of those 193, 68 used two nonunit coefficients and 58 carried an unexplained mismatch flag. None of the 209 failed the 3 mm receiver check on its own reference geometry. The flags should remain visible when interpreting program supervision.

Among the ten S439 new directed successes with complete maps, the 28 missed gathers in retained bundles came from 21 MetaGarment joins (seam count), four sleeve-related instructions and three SkirtLevels instructions. The nine misses in revised bundles comprised eight MetaGarment gathers and one SkirtLevels gather. Five of the 21 retained MetaGarment misses used two nonunit coefficients. A shared multiplier per component admits five of these ten designs including the original pass. Independent adjustment admits nine. One requires an ease change as well.

## Reproduction

Follow the [S439 setup](draft-amounts-results.md#reproduction). The evaluation reads the three sealed validation shards from the personal archive. No corpus export is needed.

```bash
run_stage experiments.structure.gather_relative_shift "$ROOT" "$PAIRED" "$REFS" "$HOME/sim_outputs/shards_full/shards"
python -B -m pytest -q -p no:cacheprovider tests/test_gather_relative_shift.py tests/test_gather_relative_tables.py
```

Protocol 99236ff5, code 41de3034 and public tests 0b6ee385. Full receipt `fcd34fbec31204ee0a58d0eb307986bd2ab8e73adddd24f47ae9236e886f7a11`.
