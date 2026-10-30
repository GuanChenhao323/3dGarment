# E0 spike — interim (2026-10-30, harvest part only)

Gate date 13 Nov. This interim covers the harvest gate and the ground-truth seam census on a 200-garment pilot.
The 4B constraint pilot and the free-form census arms have not run (no predictions / no baseline weights yet), so
those gates are `unknown` (never `no-go`). Gate definitions as revised in `docs/DECISIONS.md` D-001..D-005.

## Setup (reproducible)
| item | value |
|---|---|
| code | `e1617dd` (main), HARVEST_VERSION 0.1.1, SOLVER_VERSION solver-1.1.0 |
| pygarment | GarmentCode d449629 (2025-06-29), pygarment 2.0.2, `PYTHONPATH=~/GarmentCode` |
| pilot set | `scripts/make_pilot_subset.py --batch garments_5000_0 --n-per-body 100 --seed 0` (100 default + 100 random body, symlinks, manifest in `~/cache/gcd_pilot200/pilot_manifest.json`) |
| harvest | `python scripts/harvest_gcd.py harvest --backend pygarment --workers 16 --limit-dir ~/cache/gcd_pilot200 --out ~/sim_outputs/harvest_pilot200` |
| E0 | `python scripts/eval_e0.py --config configs/eval_e0_pilot200.yaml` -> `~/sim_outputs/e0_pilot200/` |
| analysis | `python scripts/analyse_harvest.py --harvest ~/sim_outputs/harvest_pilot200` |
| seeds | pilot selection seed 0; harvest is deterministic |

## Gates
| gate | value | threshold | status |
|---|---|---|---|
| harvest seam coverage, harvested provenance (D-001) | **0.940** (5,627 / 5,985 stitches) | >= 0.90 | go |
| — same, any provenance (reference) | 1.000 | — | — |
| pilot recall, micro + 5-type macro (D-002) | not run | 0.80 / 0.60 | unknown |
| GT plain seams with abs ΔL > 3 mm | **0.049** (221 / 4,494) | < 0.02 | **would fail** |
| free-form transferred-intent fail fraction (D-003) | no arm | >= 0.10 | unknown |
| overall | | | incomplete |

## Harvest (200 garments)
- Runtime 97.8 s on 16 workers = **7.8 core-s per garment** (budget assumed 5). Full GCD ×2 bodies ≈ 230k garments ≈
  500 core-hours, not 160; still about 4 h on 128 cores.
- Hooks ran on 200/200 after two crash fixes (first run: 27/200 crashed: TrackedFloat ints 14, fallback gather < 1.10
  13). TARGETS: all 11 resolve; no grain/fold semantics exist in GarmentCode (only render textures), so no new
  hooks (D-005).
- Re-instantiation vs stored spec: 144/200 match; 49 vertex deviations (p95 6.5 mm), 7 vertex-count differences.
  Constraints are always evaluated on the **stored** geometry.
- Constraint counts by type × provenance (D-005):

| type | harvested | derived |
|---|---|---|
| seam_equal | 4,202 | 358 |
| gather | 1,062 | 0 |
| ease | 429 | 0 |
| mirror | 687 | 0 |
| dart | 44 | 0 |
| dimension | 1,138 | 0 |
| tangent, notch_pair, grain, fold | 0 | 0 |

- Self-consistency (every evaluated constraint within 0.5 mm): **49/200 garments (24.5 %)**. Per type:
  dart 44/44, dimension 1,109/1,138, mirror 630/687, ease 381/429, gather 760/1,062, seam_equal harvested
  3,568/4,202, seam_equal derived 293/358.
- Unresolved hook events (reported, not dropped): dimension 1,043, projection 607, stitch 186, mirror 32.

## Where the residuals come from (failure families, `seam_equal`/`gather`/`ease` fails)
**A. Small systematic mismatches in GCD geometry (0.5–2.5 mm).** Loader agrees with pygarment to 0.002 mm
(`docs/data_audit.md` §9), so these are in the stored data. pygarment's `StitchingRule` only *warns* when interface
lengths differ.
- FittedShirt front/back side seams: 401 seams, median 1.72 mm.
- waistband ↔ torso 0.55–2.1 mm (left/right asymmetric), skirt ↔ torso 1.6 mm, sleeve front/back 1.0 mm.
- sleeve ↔ cuff gathers: declared r = 1.311 vs measured 1.325 → 2.2 mm.

**B. Large residuals (20–380 mm) = harvest semantics not yet right (hypothesis).**
- SkirtLevels tiers (`skirt_front_k` ↔ `skirt_front_k+1`) gathers: median 370–380 mm.
- `sl_*_cuff_skirt_*` gathers 53–57 mm, pant cuffs 68–104 mm, collars 23–43 mm.
- waistband ↔ many skirt panels (uncovered, derived seam_equal) 20–23 mm.
These coincide with the unresolved projection/stitch events: multi-section ruffles (`[{coeff, sec}]` over several
edges) and composite projections. Next step: fix the per-section ruffle mapping and recount A vs B.

## Sleeve cap / armhole (D-005, harvest checklist item 7)
`~/sim_outputs/e0_pilot200/sleeve_cap_residuals.{csv,png}`; signed sleeve-side minus body-side length.

| relation | n | median | p05 | p95 | share abs > 3 mm |
|---|---|---|---|---|---|
| seam_equal / harvested | 144 | −0.01 mm | −0.12 | 0.07 | 0 % |
| ease / harvested | 46 | 9.9 mm | 0.2 | 19.5 | 70 % |
| gather / harvested | 189 | 95.7 mm | 1.5 | 224.8 | 87 % |

The feared failure (eased caps mislabelled `seam_equal` because `cut_corner` has no ease argument) does **not** show:
caps labelled seam_equal match within 0.12 mm. Eased and gathered caps are declared through interface ruffles; their
large signed differences are expected for gathers, and their consistency residuals feed family B above.

## GT seam census (intent from harvested graphs)
4,494 plain seams in 196 patterns: abs ΔL > 1 mm 12.0 %, > 3 mm 4.9 %, median 0, p95 2.9 mm, p99 48.8 mm; 32.7 % of
patterns have a plain seam > 3 mm. Unverifiable (derived, intent missing): 6.0 % of seams. 1.08–1.10 band: 0.8 %.
Family B inflates the > 3 mm tail; family A drives the 1–3 mm band.

## Open
- Fix multi-section ruffle / composite projection harvesting (family B), then rerun this report.
- 4B pilot (needs `scripts/build_sft_data.py` on harvested shards + training, clean and perturbed).
- Free-form arm: AIpparel weights needed on the shared disk.
- Decisions requested from the supervisor: `reports/status_2026-10-30.md` §5.
