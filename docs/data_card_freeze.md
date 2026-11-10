# Data card, 20 Nov freeze build (D-032, D-033, D-034)

Status: frozen 9 Nov 2026 (D-046) on vocabulary sgsl-2 and the sixteen v2 files of §7, by sha256. A change to the
frozen data is a decision in the log; a rebuild for any other reason must reproduce the §7 sha256.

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
- v2 freeze sets against their v1 twins (D-042 iii, D-045). Every set has the same ids, targets and perturbation
  record as its v1 twin, and `meta.vocab` sgsl-2 on every record. The record-level check passes on the structural
  criterion (with arc and line items both masked, every record equals its twin). The edge-level check (`edgecheck.py`,
  9 Nov 20:43 EST) parses both geometry objects of every record. Panel names, vertices and everything outside the
  edge lists are identical in every record. Every edge is the identical item, an arc in both, or an arc in v1 written
  as a line in v2. For an arc written as a line, |s| is recomputed from the v1 text. That text rounds endpoints and
  radius to 1 mm, so an edge whose recomputed |s| is 0.05 mm or more passes only if the smallest sagitta consistent
  with that rounding (half chord −0.71 mm, radius +0.5 mm) is under 0.05 mm. 0.1 mm or more fails outright. No edge
  failed.

| set | split | records | records with an arc written as a line | arcs written as lines | of them passed within rounding | largest recomputed \|s\| (mm) |
|---|---|---|---|---|---|---|
| freeze_v2_len | train | 211,374 | 1,535 | 4,598 | 64 | 0.054 |
| freeze_v2_len | val | 5,722 | 45 | 90 | 0 | 0.050 |
| freeze_v2_len | test | 5,732 | 39 | 78 | 2 | 0.051 |
| freeze_v2_len | probe seen | 5,337 | 41 | 158 | 0 | 0.050 |
| freeze_v2_len | probe unseen | 584 | 6 | 26 | 0 | 0.043 |
| freeze_v2_pert | train | 211,374 | 1,366 | 4,226 | 64 | 0.054 |
| freeze_v2_pert | val | 5,722 | 36 | 72 | 4 | 0.051 |
| freeze_v2_pert | test | 5,732 | 30 | 60 | 0 | 0.050 |
| freeze_v2_pert | probe seen | 5,337 | 41 | 154 | 0 | 0.050 |
| freeze_v2_pert | probe unseen | 584 | 6 | 26 | 2 | 0.050 |
| freeze_v2_sparse | val | 5,722 | 45 | 90 | 0 | 0.050 |
| freeze_v2_sparse | test | 5,732 | 37 | 74 | 2 | 0.051 |
| freeze_v2_sparse | probe seen | 5,337 | 44 | 164 | 0 | 0.050 |
| freeze_v2_sparse | probe unseen | 584 | 6 | 26 | 0 | 0.043 |

  Edges are counted over both geometry objects of a record. The sparse train split has no v1 twin. Arcs kept as arcs
  (2,578,566 edges in len train) differ from the v1 item by the v1 arc error, up to 46.3 mm in sagitta, which is the
  cost v2 removes.

## 6. Build notes
- Memory: our user slice on the server is capped at 128 GiB (`memory.max` of user-1010.slice). One full-shard
  `build_sft_data.py` run holds about 93 GB resident (the whole of `shards_full` in memory), so full builds run one at
  a time; probe builds (5,968 garments) are small and may run beside one. On 9 Nov 00:07 EST three full v2 builds at
  once were killed at the cap (clean and perturbed; sparse survived) and were rebuilt one after the other. Any job
  started in parallel with a full build is checked against the cap first.
- CPU builds run at nice 19 with one thread (OMP / MKL / OPENBLAS = 1) while a training of ours runs (D-040, D-043).

## 7. Freeze files (vocabulary v2, sgsl-2)
Under `sim_outputs/sft/` on the server, built at commit faf6159 with `configs/sft_qwen3vl_4b_freeze_len.yaml`
(`--perturb-geometry` for pert, the sparse settings of D-039 for sparse), checked 9 Nov 20:57 EST
(`v2_freeze_check.py`, structural criterion) and 20:48 EST (`edgecheck.py`). sha256 recorded 9 Nov 21:00 EST.

| file | records | sha256 |
|---|---|---|
| freeze_v2_len/sft.train.jsonl | 211,374 | 19cf9c32b8225998236b3e5e1fa2bdd680a53ff456a1f61c461425a1e5f80391 |
| freeze_v2_len/sft.val.jsonl | 5,722 | 29448a64adda7b2719b898dda49e02b0fc3187b5c5532f31cff8ae9460aa5266 |
| freeze_v2_len/sft.test.jsonl | 5,732 | b14d1fb11f1d9fdcac953a768d0e567e92e6479afc55d3b477996b0b48ec2be2 |
| freeze_v2_len_probe_seen/sft.test.jsonl | 5,337 | 2b7c0c79bf4201f9c3da5caacf01903cf0c93d1c274c0a7f467902daeb7a7ecb |
| freeze_v2_len_probe_unseen/sft.test.jsonl | 584 | fafebd17f024e4426267cefb85c76d67fff157537f59869e8bbe8c064fbb11f4 |
| freeze_v2_pert/sft.train.jsonl | 211,374 | 36c16a97712fd02813d6e529ef4cf4a10c90a1f4774e59fd56f4936653d00a69 |
| freeze_v2_pert/sft.val.jsonl | 5,722 | f213dc5b5fa88ccb733931c5c8732021f16b315e9bb3038271dfbd83492f35fe |
| freeze_v2_pert/sft.test.jsonl | 5,732 | 9c2ddcedff09fff03ae0840ebc620e1014b995c5f83746055da945dc464276f7 |
| freeze_v2_pert_probe_seen/sft.test.jsonl | 5,337 | bf321a691af1d961f1f988e9cb651782086aa37b7ab4c455a18bdbd3d2f276be |
| freeze_v2_pert_probe_unseen/sft.test.jsonl | 584 | f9bd02349eaa54a259d93f76e108091f0c35e5aec3dce13dc625d722b26e9c9b |
| freeze_v2_sparse/sft.train.jsonl | 211,374 | d7fe55cd762470d9a80544e71a650a2b10546633f015d137908653ea3daf28bc |
| freeze_v2_sparse/sft.val.jsonl | 5,722 | d52f0477ff153a294207d5fbd9b818debf43f6266701220e676c9ebceb7b2a8a |
| freeze_v2_sparse/sft.test.jsonl | 5,732 | 5bfa7efe34eed2819bf61391f62bc99694f3f22203fe94fa9a91a6769791ff20 |
| freeze_v2_sparse_probe_seen/sft.test.jsonl | 5,337 | db8926fe2bc001c08d40ac995c5be81998924060e71d873073c71b8c571a0d86 |
| freeze_v2_sparse_probe_unseen/sft.test.jsonl | 584 | 2d33f98ae496fa0394246c4f10cb985d49665d083c28b1bc220f5cbe0bd9da1b |
| freeze_v2_mix/sft.train.jsonl | 211,374 | 453fd18f4c372b43ff6ac081b9f56cbd9eb122e1d00f0713aaf4845abf6ff5b4 |

- `freeze_v2_mix` takes a record from `freeze_v2_pert` when the first hex digit of sha1(id) is odd (105,748), otherwise
  from `freeze_v2_len` (105,626), the same half as `freeze_mix`. Generator v2 trains on it (D-045).
- The probe sets' train and val files are empty by construction. The sparse train split is not used (D-039).

## 8. Encoding-v1 files deleted (D-045, 9 Nov 21:01 EST)
Deleted after the edge check and the structural recheck, with no process holding them open. The builder code and
data settings did not change between their builds (4 and 5 Nov) and commit 6315744, so each is rebuilt from 6315744.

| file | records | sha256 | rebuild at 6315744 |
|---|---|---|---|
| freeze/sft.train.jsonl | 211,374 | 9dccf5c75d0b67e7a6ad0eb31b05af715c2f590be52839112359ecc8956c581a | (a) |
| freeze/sft.val.jsonl | 5,722 | d0a9a526d1de2751ce479ec25f5ff09bd671f9c530b92d0dc2db6b03fc61f0b3 | (a) |
| freeze/sft.test.jsonl | 5,732 | 255e13fc318699d9b0ac694b6b951b5e0572a33dc6b8ca1b40eab8eb87e78a42 | (a) |
| freeze_len/sft.train.jsonl | 211,374 | e89e36f1705f02363759cbd3aa95585bfc9daddd174740e2bfab7d776d10e038 | (b) |
| freeze_pert/sft.train.jsonl | 211,374 | 9223e226512302b4802be857ad86d331e79adadb6691077cb8618ada0dd1100d | (c) |
| freeze_mix/sft.train.jsonl | 211,374 | fa5f84f387f4d11dd33fb67cfaa2a092404f44eebc3ad1b87676eb6f926b1ed0 | (d) |
| abl/f1p_v2_pert/grade_v2_cleanview_WRONG.json | – | 89cfb180dc636e7783de87fcfc4c74efa1d6c117ec4522b7c67d270f722eeae4 | not rebuilt (wrong grading view, arc report §9) |

With `IDX` the 37 harvest indexes (`harvest_b*/harvest_index.jsonl` sorted, then `harvest_fix39`) and
`S=sim_outputs/shards_full/shards`:
- (a) `python scripts/build_sft_data.py --config configs/sft_qwen3vl_4b_freeze.yaml --shards $S --gcd-index $IDX --out sft/freeze/sft.jsonl`
- (b) the same with `configs/sft_qwen3vl_4b_freeze_len.yaml --out sft/freeze_len/sft.jsonl`
- (c) as (b) with `--perturb-geometry --out sft/freeze_pert/sft.jsonl`
- (d) records from (c) where sha1(id)[0] is odd, else from (b), in sorted id order, one JSON per line (`json.dumps`)

Kept in encoding v1: the val and test files of freeze_len, freeze_pert and freeze_sparse, all v1 probe sets, every
10K ablation set, all predictions, grades and the v1 adapters.
