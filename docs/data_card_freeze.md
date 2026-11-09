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

## 4. Input conditions and the generator v1 training mix (D-038, D-039, D-040)
- Every geo2con input stitch carries both edge arc lengths in mm, exact to 0.1 mm from the input geometry
  (`stitch_lengths_in_input`, F1). The vertex text stays rounded to 1 mm. Targets are identical record by record to
  `sft/freeze`.
- Three input conditions, the same ids and targets in every split and both probes; only the input geometry differs,
  never the target:

| condition | set | input geometry | records perturbed |
|---|---|---|---|
| clean | `sft/freeze_len` | the shard pattern | none |
| perturbed (D-002) | `sft/freeze_pert` | seam error 2–10 mm on each stitch with p 0.5 (at least one), vertex and control point noise U[−3, 3] mm | all |
| sparse (D-039) | `sft/freeze_sparse` | seam error 2–10 mm on each stitch with p 0.1 (at least one), no vertex noise | all |

  Seed 0, seeded per sample id, so a record gets the same perturbation in every build. The perturbation record is in
  `meta.perturb_geometry`; its seam error index is the shard pattern's stitch order. The shown lengths are those of
  the perturbed geometry.
- Generator v1 trains on `sft/freeze_mix` (211,374 records): a record's input is taken from `freeze_pert` when the
  first hex digit of sha1(id) is odd (105,748), otherwise from `freeze_len` (105,626). Val loss is on the clean val.
  The sparse condition is evaluation only; its train split is not used.
- Generator numbers are reported on all three conditions: the 500-record val subset after training, test and probes
  at the 22 Jan numbers.
- Known costs, stated with the numbers (reports/ablation_f1_perturbed.md §6, §8):
  - On exact input the recipe declares ease on about a third of the carried gathers (52 of 162 on the F1p ablation
    val, 2.2 % of the val gathers). Carried relations are the dataset's own declared-versus-measured disagreements.
    The cost follows the carried stitch's own geometry and does not spread to seams with injected errors (sparse
    condition, 8 of 1,066 injected seam_equal stitches declared ease).
  - Beyond the trained band (diagnostic (c), D-041: Gaussian vertex noise bounded at 5 mm, seam error 10–20 mm) the
    F1p recipe declares ease or gather on 3.0 % of injected GT seam_equal stitches against f3ii's 3.4 %, and its
    seam_equal gain over f3ii is +0.87 [−0.17, +1.84] pp, not separable from zero (ablation §5).
  - Arc items in vocabulary v1 lose length near chord = 2r (up to 93 mm; 10.5 % of garments have an arc edge off by
    more than 3 mm, reports/arc_length.md). Vocabulary v2 (D-042, §5) closes this for the v2 freeze; sets built in v1
    keep the cost.
- Claim boundary: the declaration is tested under uniform noise and under isolated seam errors within GarmentCode's
  design space. The unseen-design probe is the first test outside the training designs; nothing here speaks for
  patterns from other sources.

## 5. Geometry-text vocabulary v2 (D-042)
- The arc item is `["arc", s]`: the signed sagitta in mm at 0.1 mm, the distance from the chord midpoint to the arc
  midpoint, positive when the arc bulges to the right of travel; |s| > chord / 2 is the large arc. Endpoints stay at
  1 mm. An arc with |s| < 0.05 mm is written as `["line"]`, so encode(decode(text)) reproduces the text. Mirrored
  panels need no rule of their own: reflection and loop reversal each flip the sign, so the item is the same number.
- Vocabulary v1 arc item, kept for reference and still decoded: `["arc", r, large_arc, "L"|"R"]`, radius at 1 mm,
  centre side of travel. Generator v1 is trained and evaluated in v1.
- Round trip over all 225,185 `shards_full` garments (`scripts/arc_v2_check.py`, 7 Nov 07:17 EST), decoded length
  error by edge type, max (p99): arc 1.30 (0.92) mm over 1,378,648 edges, line 1.31 (0.83) over 12,588,107, quad
  1.41 (0.89) over 1,442,444, cubic 1.43 (0.91) over 1,125,552. The floor is the 1 mm endpoint rounding (√2 mm);
  the D-042 pass level is 1.5 mm on every type. 2,434 near-flat arcs are written as lines. Every text is
  idempotent, GT schema rejections 0, 4,503 of 4,503 sampled full texts conform to the EBNF grammar.
- Vocabulary v2 is the freeze vocabulary (D-042 ii). From commit faf6159 every SFT record carries `meta.vocab`
  (`sgsl-2`) and every `sft.stats.json` a `vocab` field; sets built before it carry neither and are v1 (`sgsl-1`).
- Comparing v1 and v2 results: rows that do not use the geometry (precision, recall, per-type recall, rejection)
  compare row against row on every input. Rows measured on the decoded geometry (gather residual, ratio guard) carry
  the v1 arc error on arc stitches, larger on perturbed input (stitched arc edges, decoded against shown length, max
  47.2 mm and 43 over 3 mm in v1 perturbed on the 502 val, against 1.03 mm and 0 in v2). Those rows are compared across
  encodings only with the reference geometry named, and the generator v1 reference for them is read on clean input
  (`reports/arc_length.md` §9).

## 6. Build notes
- Memory: our user slice on the server is capped at 128 GiB (`memory.max` of user-1010.slice). One full-shard
  `build_sft_data.py` run holds about 93 GB resident (the whole of `shards_full` in memory), so full builds run one at
  a time; probe builds (5,968 garments) are small and may run beside one. On 9 Nov 00:07 EST three full v2 builds at
  once were killed at the cap (clean and perturbed; sparse survived) and were rebuilt one after the other. Any job
  started in parallel with a full build is checked against the cap first.
- CPU builds run at nice 19 with one thread (OMP / MKL / OPENBLAS = 1) while a training of ours runs (D-040, D-043).
