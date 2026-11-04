# Data card, 20 Nov freeze build (draft, D-032, D-033, D-034)

## 1. Source and filters
- Harvest of GarmentCodeData v2: 36 batches plus harvest_fix39, built into `shards_full` (worklog cbdae28).
- Shard accounting: 231,153 samples + 10,869 dropped + 83 errors + 8,892 quarantined + 2,390 removed + 5,187 duplicate
  batch = 258,574 = 258,535 + 39.
- Per-panel extent bound [20, 5000] mm is a dataset filter (D-018, CR-002, D-032). It removes 44 garments, all
  SkirtLevels, with a tier panel 5,018–6,448 mm long. Ids in `shards_full/long_tier_44.jsonl`.
- Labels: D-025. Target builder: carry_declared (D-034). Relations labelled intent_uncertain or
  program_mismatch_unexplained keep their declared type and factor; the label is provenance in the record meta, never
  in the target. Every stitch carries exactly one seam relation (iron rule 2); the builder refuses any target that
  does not, and refused none.

## 2. Splits and SFT counts (geo2con, `sft/freeze`, `sft/freeze_probe_*`)

| set | shard records | SFT records | dropped, target > 4,000 est. tokens |
|---|---|---|---|
| train | 213,636 | 211,374 | 2,262 |
| val | 5,762 | 5,722 | 40 |
| test | 5,787 | 5,732 | 55 |
| probe, held-out body, unseen design | 591 | 584 | 7 |
| probe, held-out body, seen design | 5,377 | 5,337 | 40 |

- The target cap is 4,000 estimated tokens (F2 deferred). The paper's evaluation sets are therefore the 5,732 test
  records and the 584 / 5,337 probe records, with the cap stated as a filter (1.0 % of test, 1.2 % of unseen, 0.7 % of
  seen).
- Design and body overlap between train, val and test: 0. All 18,498 garments of the 20k build keep their split, and
  its 218 held-out bodies are a subset of the 256 here.
- Carried relations: 195,444 in train/val/test (program_mismatch_unexplained 167,400, intent_uncertain 28,044);
  probes 5,003 (seen) and 494 (unseen).

## 3. Multi-edge seams (D-033, measured on the 20k build)
- GarmentCode subdivides interface edges at the projected-length fractions of the other side, so every stored stitch
  joins one edge pair and carries its own relation. No edge is in two stitches and no stitch has two relations
  (550,145 stitches, 18,498 garments).
- 102,938 of 355,380 program rules (29 %) have two or more stitches, together 297,703 stitches (54 %), in 17,725
  garments. Rule sizes: 2: 79,574; 3: 9,748; 4–9: 7,038; 10: 5,829; 11–23: 749. One panel to two panels: 7,021 rules.
- Mixed-type rules: ease + seam_equal 9,175, gather + seam_equal 5,116, from GarmentCode's per-section declarations.
- Scope sentence: split vertices are GarmentCode length-fraction placements. geo2con receives them in the input
  geometry; img2pat must produce them.
