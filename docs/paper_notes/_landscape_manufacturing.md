# Group 4 landscape: manufacturability verification loop for AI-generated sewing patterns

Survey date: 2026-10-25. Scope: AAMA/ASTM DXF compliance, marker/nesting efficiency, sewing-process feasibility, feedback into generation. Company project: "Automated 3D Garment Simulation Pipeline from 2D Pattern Pieces using XPBD".

Legend: **[THREAT]** = prior work that overlaps a claimed contribution; **[OPEN]** = no prior work found after targeted search.

---

## A. Industrial format facts

### ASTM D6673-10 (withdrawn 2019, still the de-facto spec; based on AutoCAD DXF R13)
Layer table (verified against the ASTM text excerpt at https://dorthehansen.com/wp-content/uploads/2014/10/ePattern-ASTM-Standard.pdf and https://fabricesalvaire.github.io/Patro/resources/file-format/dxf-astm.html; standard page: https://standards.iteh.ai/catalog/standards/astm/3ea6d7eb-457d-4601-8b2a-568fe262a910/astm-d6673-10):

| Layer | Content |
|---|---|
| 1 | Piece boundary (cut line) + Style/Piece System Text |
| 2 | Turn points (for layers 1, 8, 11, 14) |
| 3 | Curve points (same) |
| 4 | Notches (slit, V) and alignment marks |
| 5 | Grade reference lines / grade points |
| 6 | **Mirror (fold) line** |
| 7 | Grain line |
| 8 | **Internal lines, not cut** (draw/plot) |
| 9 / 10 | Stripe / plaid reference lines and match points |
| 11 | **Internal cutouts** (cut) |
| 12 | Intentionally blank |
| 13 | Drill holes |
| 14 | Sew lines |
| 15 | Annotation text |
| 80–83 | T / castle / check / U notch points |
| 84–87 | Quality-validation curves for layers 1 / 8 / 11 / 14 |

Correction to the brief: mirror is layer **6** (not 8); layer 8 = internal non-cut lines; layer 11 = internal cutouts; layers 80–83 are notch *types*, not grade rules (grading lives on layer 5 + a separate ASCII `.RUL` file with `RULE:` / `DELTA` entries). Layers must be referenced by number, not name. Each piece = one DXF block (no nested blocks); one style per file; Style System Text at (0,0) with keys `Style Name, Creation Date/Time, Author, Sample Size, Grade Rule Table, Units, ASTM/D13 Proposal 1 Version, Curve Tolerance`; Piece System Text keys `Piece Name, Quantity, Rotation, Flip, Tilt, Fold, Material` (case-sensitive; 20-char name limit on Gerber). Units: METRIC mm (2 dp) or ENGLISH inches (4 dp). Notch encoding has three legal methods (layer-8 draw line, cutout in layer-1 boundary, or typed notch points on 4/80–83 with DXF group codes 30=depth, 39=width, 50=angle) — this ambiguity is itself a source of silent import failures. Lectra's variant (table in Browzwear help, https://help.browzwear.com/hc/en-us/articles/4921417374617) adds 9/10 as horizontal/vertical material axis, 12 cutter instructions, 19 text; only layers 1 and 14 are mandatory there.

### Importer behaviour and known failure modes
- **CLO3D** (https://support.clo3d.com/hc/en-us/articles/115000493067): user must pick Standard/AAMA/ASTM on import (no longer auto-detected); options "Swap Cutting Line and Sewing Line", notches onto allowance/outline/both (fixed or ratio), "Auto-Trace as Internal Line", annotation import optional; since 2026.1 DXF seam allowance is auto-converted to a locked Custom Seam Allowance; "Optimize All Curve Points" changes curve shape; Illustrator curves distort; one size group per export. Community reports: CLO AAMA to Lectra Modaris gives misaligned pieces, invisible notches, polylines exported as dots (https://support.clo3d.com/hc/en-us/community/posts/26130123971097-DXF-AAMA-export-to-Lectra).
- **Browzwear VStitcher**: reads only R10 AAMA from Seamly2D and "notches and grainlines are not imported" (Seamly forum, https://forum.seamly.io/t/exporting-dxf-pattern-to-be-imported-into-lectra/17010). Lectra imported only grainlines from newer Seamly exports.
- **Style3D Studio** (https://help.style3d.com/studio/en/c2c8/6cc0/60d0/a589): imports ASTM and AAMA only; "Copy Cutting Notch to Sewing Line", "Fix Sewline", "Split at Notch" on export (to avoid CAD misinterpretation), size-count must match for graded files, encoding issues (UTF-8/GBK/BIG5).
- **Optitex** help is behind login (https://help.optitex.com/1382687/Content/FAQ/Converter_Questions.htm); not verified.
- Generic failure catalogue (MPattern guide, https://www.mpattern.app/en/blog/exportar-patrones-cad-formato-dxf-aama-astm-guia-completa; Minerva, https://minervapatterns.com/blog/are-ai-generated-patterns-ready-for-real-production): notch type collapsed/misread, grainline lost in generic DXF or rotated (3 deg example), header units ignored (scale x25.4), Y-flip, origin mismatch, coarse precision steps, open corners/duplicate vertices/micro-segments/self-intersections stalling cutter heads, DXF extension without AAMA block structure ("format is necessary, not sufficient"). Minerva's blog explicitly lists AI-pattern failure modes (inconsistent allowance, decorative notches, missing grainline, no grading, mismatched seam lengths) but it is a vendor blog with no data — useful motivation, not prior art.

### Open-source parsers / exporters
- **ksons/astm-parser** (https://github.com/ksons/astm-parser): TypeScript monorepo "Open Patterns"; parses ASTM D6673 / AAMA-292 DXF (layers 1–15, 80–83, 84–87, grading, grainlines, notches, drills, annotations) to **Open Pattern Format (OPF)** JSON with JSON Schema; CLI to SVG/PNG. Closest thing to a reference reader; license not shown. Good candidate for a compliance oracle or to port to Python.
- **Patro** (Python, Fabrice Salvaire) documents DXF-ASTM and has a Valentina reader.
- **Seamly2D/Valentina**: exports DXF-AAMA and DXF-ASTM via libdxfrw (feature issue https://bitbucket.org/dismine/valentina/issues/391); known interop bugs above.
- **FreeSewing**: SVG/PDF-centric; no AAMA/ASTM export found.
- **GarmentCode/pygarment**: JSON + SVG/PNG only; **no DXF export** in paper or repo (https://arxiv.org/html/2306.03642v2, https://github.com/maria-korosteleva/GarmentCode). GarmentCodeData also has no CAD export and no seam allowance/notch/grainline.
- **ezdxf** (Python) is a generic DXF R12–R2018 library; no AAMA layer semantics, but adequate as the writer/reader substrate.

## B. Novelty check: has anyone evaluated AI patterns for CAD importability / DXF / allowance / grainline / notches / physical sewing?

Short answer: **no paper evaluates DXF/AAMA compliance or CAD importability of AI-generated patterns**. What exists:

- **[THREAT, conceptual only] Textile IR** (Teikari & Fuenmayor, Jan 2026, https://arxiv.org/html/2601.02792v1): proposes a "Verification Ladder" (7 layers: geometric validity, allowance match, grain alignment, "does it fit on a fabric roll", sewing order/seam accessibility, LCA). Explicitly an architecture paper, "no new empirical data", no implementation, no DXF handling. Cite it, position yours as the first implemented/measured instance.
- **[THREAT, weak] Alsabhi, Frontiers in AI 2026** (https://www.frontiersin.org/journals/artificial-intelligence/articles/10.3389/frai.2026.1828627/full): ViT+BERT+GAN pattern generator; imports outputs into CLO3D for "virtual pre-production feasibility"; post-hoc seam/notch/allowance modules; no DXF compliance test, no physical sewing, pseudo-ground-truth from DeepFashion. Low rigor; shows the gap is recognized.
- **[THREAT, partial] Garment Particles** (SIGGRAPH 2026, Nakayama, Shen, Liu, Wang, Wetzstein, Igarashi; https://garment-particles.github.io/, https://arxiv.org/html/2605.26391): "hire a tailor and fabricate two garments"; no manufacturability checks ("we do not guarantee hard constraints"), no DXF, no feedback. Physical fabrication as a demo, not an evaluation.
- **[THREAT, partial] Dress Anyone** (Meta, SIGGRAPH/TOG 2025, https://arxiv.org/html/2405.19148v1): differentiable XPBD (DiffXPBD-style adjoint) pattern refitting with a **seam-length matching loss** (Eq. 10) "to avoid gathering", conformal cage deformation, flip symmetry; fabricated one T-shirt and compared drape. This is the closest prior for "seam-length matching as a sewability constraint inside a sim loop". Not generative, no DXF, no grainline, single layer, 1–5 min per iteration.
- **Design2GarmentCode** (CVPR 2025, https://arxiv.org/pdf/2412.08603): metrics = Simulation Success Rate, CLIP, F-score/CD, 30-pattern-maker user study; claims "integrates with Style3D Studio"; "sewn/DXF/manufactur" do not appear. **ChatGarment** (CVPR 2025), **NGL** (MPI, Feb 2026, https://arxiv.org/pdf/2602.20700), **DressWild**, **GarmentDiffusion**, **SewingLDM/Multimodal Latent Diffusion** (ICCV 2025), **AIpparel** (CVPR 2025), **GarmageNet** (SIGGRAPH Asia 2025), **Latent Flow Matching of Implicit Fields** (SIGGRAPH 2026): all evaluate with panel/edge/stitch accuracy, Chamfer, SSR; none test CAD import, allowance, grainline, notches or production.
- **[THREAT, loop design] DressAgent / Inverse Garment Design with Visual Agents** (Oct 2026, Jiang, ..., Jiajun Wu, Yin Yang, Chenfanfu Jiang; https://arxiv.org/abs/2610.15582): Tailor/Critic/Orchestrator agents, closed loop "edit pattern -> simulate -> judge with visual and measured evidence", extended GarmentCode with layers. Same loop architecture as a verification loop, but the critic judges visual fidelity, not manufacturability. Must be cited and differentiated (their signal = image match; yours = DXF validity, marker efficiency, sewability).
- **Stitch inference from industrial patterns** (relevant because real DXFs carry no stitch data): Style3D "Learning-based Seam Correspondence Reconstruction" (Jul 2026, https://arxiv.org/html/2607.21213; excludes notches/grain explicitly), AutoSew (URJC/Adobe, Feb 2026, https://arxiv.org/pdf/2602.22052; GNN+Sinkhorn, 96.2% F1, 73.3% fully-sewn), "Towards automatic digital garment assembly" (Rodriguez, Oct 2026, https://arxiv.org/abs/2610.20651; predicts seams, allowances, stitch types, panel placement; 63.3% exact topology). These solve DXF->stitched garment, i.e. the inverse of your compliance direction; none check manufacturability.
- Older physical-fabrication precedents (not AI-generation evaluation): Pietroni et al. "Computational Pattern Making from 3D Garment Models" (SIGGRAPH 2022, sewn prototypes), Montes et al. skintight (2020); Bartol et al. AUTEX 2025 (https://link.springer.com/chapter/10.1007/978-3-032-26592-0_7) "mesh parameterization with manufacturing requirements" — textile-engineering venue, abstract only, no fabrication.
- Industry blogs (Style3D "production-ready DXF", Minerva) define the checklist informally: graded sizes, allowances, grainlines+notches, labels/metadata, closed boundaries. No academic benchmark exists.

**[OPEN]** (a) A DXF/ASTM compliance + multi-CAD import benchmark (CLO/VStitcher/Style3D/AccuMark/Modaris) over generated patterns; (b) measured failure taxonomy of AI patterns (notch loss, grain missing, open boundaries, allowance mismatch); (c) feeding compliance/manufacturability scores back into a generator; (d) any seam-length / notch-alignment / ease tolerance study on generated patterns at scale; (e) physical sewing as a controlled evaluation (n > 2) rather than a demo.

## C. Marker making / nesting

- **Benchmarks**: woven markers typically "low-to-high 80s"; >80–85% considered good; fabric = 60–70% of garment cost (Apparel Resources https://apparelresources.com/business-news/manufacturing/performance-measurement-tools-3-cutting-production-planning/; Minerva https://minervapatterns.com/blog/reading-a-nesting-and-marker-efficiency-report). No peer-reviewed per-category table found; marker-efficiency prediction papers exist (Salama et al. Textile Research J. 2023 https://doi.org/10.1177/00405175231171720; neuro-fuzzy CAD descriptors, Eng 2025 https://doi.org/10.3390/eng6120368). Classic garment instances for strip packing: SHIRTS, TROUSERS, SWIM, ALBANO, MAO, MARQUES (ESICUP).
- **Constraints**: grain 0/180 only (optionally +-tilt tolerance, the ASTM Piece System Text `Tilt`/`Rotation`/`Flip` fields encode exactly this), one-way nap, stripe/plaid matching, left/right pairing, buffer gaps. Commercial nesters: Lectra Diamino, Gerber AccuNest (multi-core), Optitex Nest++, Nest&Cut (web SaaS). Vendor efficiency claims not independently verified.
- **Open source SOTA**: **sparrow** (Gardeyn, Vanden Berghe, Wauters, KU Leuven, arXiv 2509.13329, https://arxiv.org/abs/2509.13329v3) — "consistently outperforms the state of the art", 10 new real-world instances, Rust; SVGnest/Deepnest (NFP + GA) are now clearly behind (PoT paper: SVGnest 68–72% vs sparrow 81–85% on their P4/P8 sets).
- **Learned nesting**: GFPack (SIGGRAPH Asia 2023, https://arxiv.org/pdf/2310.19814) — garment dataset of 314 polygons, 65.7–68.2% util vs xatlas 64.8%, translation only; **GFPack++** (ICCV 2025) adds continuous rotation and gradient-field packing; PoT "Geometry-Aware RL for 2D Irregular Nesting" (Valeo, Jun 2026, https://www.alphaxiv.org/abs/2606.10611.md) — PPO on NFP boundary, free rotation, 240 GPU-h training, trails sparrow at 8 pieces; "Nest smarter, not harder" vision-DRL (J. Intell. Manuf. 2025, https://link.springer.com/article/10.1007/s10845-025-02620-6). None model grain/nap constraints.
- **Nesting as a design-time signal**: **[OPEN]**. Found only: SNU-ZWP zero-waste tool (Heo & Kim, J. Eng. Fibers Fabrics Dec 2025, https://www.researchgate.net/publication/398739936) which dilates pattern pieces to fill the fabric (no objective, no nesting algorithm, 10-person Likert study); zero-waste patent US 12,422,826 (2025); InStitches (CHI 2023) material-efficient practice layouts. No paper uses marker utilization as a loss/reward/critic for garment generation or parametric design. GFPack++ gradient fields are the natural differentiable surrogate if you want a loss; sparrow is the natural oracle.

## D. Sewing sequence / process planning / sewability

- **LLM sewing-sequence planning**: **[OPEN]**. No 2025–2026 paper found that plans assembly order / operation breakdown with LLMs or agents. Nearest: DressAgent (agents for pattern fitting), EP3854925A1 (Style3D-adjacent patent on automatic sewing-line determination), the stitch-inference papers in B (correspondence, not order).
- **GST/GSD**: GSD (General Sewing Data) is a proprietary PMTS (GSDCost); SMV prediction via ML exists in textile journals (IPSO-BP, AUTEX Research J. 2023 https://www.degruyterbrill.com/document/doi/10.1515/aut-2023-0034/html; Prediction of SMV using ML, MMU). No public operation-code dataset; a proxy GST from seam length x seam type x curvature is defensible as "estimated", not GSD-certified.
- **Computational sewability checks**: only Dress Anyone's seam-length matching loss and GarmentCode's structural validity-by-construction. No published tolerance study (seam-length mismatch tolerance, ease distribution bounds, notch alignment) for generated patterns. Industry heuristics (fashion-incubator grading checks) and a Gerber patent on notch/miter identification for sew-line generation (US10318657) exist. Robotic sewing alignment (Global-Local weighted ICP, Aug 2026, https://arxiv.org/pdf/2608.09528) is adjacent.

## E. Differentiable / fast cloth sim for the loop

- **GarmentCodeData** pipeline (ECCV 2024, https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/07721.pdf): NVIDIA Warp XPBD with added self-collision; ~30 s per drape on RTX 3090, cap 5 min / 2400 frames, ~72% pass rate; filters = self-intersecting panels, non-equilibrium, excessive collisions. Your XPBD pipeline is methodologically the same family; throughput target to beat/cite: 30 s per garment.
- **Differentiable**: DiffCloth (Li et al. TOG 2022, projective dynamics), DiffXPBD (Stuyck & Chen, SCA 2023, https://arxiv.org/pdf/2301.01396), DiffAvatar (CVPR 2024, pattern + material from scans), Dress Anyone (SIGGRAPH 2025, differentiable XPBD, 1–5 min/iter), Dress-1-to-3 (TOG 2025, differentiable physics for sim-ready outfits), Yu et al. CGF 2024 inverse pattern modeling. Differentiable XPBD per-iteration cost (minutes) is far slower than forward Warp (30 s), which argues for a forward-sim + black-box/critic loop rather than gradient-through-sim.
- Other engines: XRTailor (OpenXRLab, Apache-2.0, GPU, dataset generation, no sewing-pattern/DXF input stated); GarmentDynamics / RGBench (SJTU + Style3D, Nov 2025, https://arxiv.org/html/2511.06434): FEM GPU, 2.7 ms/step at 40k verts, built from **production-grade DXF patterns at 1:1** with seam lines — evidence that industry-grade DXF->sim is being used, but for robotics benchmarks.

## F. Feasibility-index templates in adjacent fields

- Protolabs instant DFM analysis for 3D printing / CNC (thin walls, overhangs, tolerances) — commercial, rule-based, returns colour-coded flags not a scalar.
- Picard, Edwards, ..., Ahmed (MIT), "From Concept to Manufacturing: Evaluating VLMs for Engineering Design" (arXiv 2311.12668): includes manufacturability assessment as a VLM task — template for an LLM/VLM "critic" that rates manufacturability.
- Known DfAM scoring templates (from memory, verify before citing): Booth et al. 2017 DfAM worksheet (weighted rubric), Budinoff & McMains 2021 manufacturability-driven design of AM parts. Pattern: weighted sum of normalised rule violations + hard fails. A garment analogue (hard: open boundary, missing grain, seam mismatch > tol; soft: marker utilisation, GST estimate, notch count) would be new.

## G. Venue read: SIGGRAPH / SIGGRAPH Asia 2025–2026 garment papers (titles verified)

- SIGGRAPH 2025: GarmentImage: Raster Encoding of Garment Sewing Patterns with Diverse Topologies (Igarashi lab); Dress Anyone: Automatic Physically-Based Garment Pattern Refitting (Meta, TOG); Dress-1-to-3: Single Image to Simulation-Ready 3D Outfit with Diffusion Prior and Differentiable Physics (TOG); Single View Garment Reconstruction Using Diffusion Mapping via Pattern Coordinates; Real-Time Knit Deformation and Rendering; High-performance CPU Cloth Simulation Using Domain-decomposed Projective Dynamics; Physics-inspired Estimation of Optimal Cloth Mesh Resolution; Automated Task Scheduling for Cloth and Deformable Body Simulations.
- SIGGRAPH Asia 2025: GarmageNet: A Multimodal Generative Framework for Sewing Pattern Design and Generic Garment Modeling (Style3D); (poster) TryIto hybrid cloth sim. Full proceedings TOC not retrievable (ACM DL blocked); Ke-Sen page shows no other pattern papers.
- SIGGRAPH 2026 (has a dedicated "Garments" session): Garment Particles: A 2D–3D Symmetric Garment Representation for Generation and Editing; Learning Sewing Patterns via Latent Flow Matching of Implicit Fields (Hao Li group); FabricTryOn: Taming Image Editing Models for Garment Re-Texturing; FreeShell (fabrication session). Other Garments-session titles not retrievable.
- Pattern: the venue accepts representation/generation papers evaluated by SSR/Chamfer + user study, plus simulation/fabrication-systems papers. A "systems + benchmark + physical validation" paper (cf. Pietroni 2022, Dress Anyone) fits the Fabrication/Garments sessions; a pure checker without a generative or simulation contribution would be weak.

---

## Verdict

**Already done (threats):** (1) Textile IR's verification-ladder framing (conceptual, cite and supersede); (2) DressAgent's closed critic loop (visual, not manufacturability); (3) Dress Anyone's seam-length loss + one fabricated T-shirt; (4) Garment Particles' two tailor-made garments; (5) sparrow / GFPack++ as nesting engines; (6) stitch-inference-from-industrial-DXF line (Style3D, AutoSew, Rodriguez) which shows reviewers know DXFs lack stitch data.

**Clearly open:** DXF/ASTM compliance + multi-CAD import benchmark on generated patterns; measured failure taxonomy; marker-utilisation and GST as design-time signals/critics; grain/nap-constrained nesting of generated pieces; a composite garment manufacturability index with hard/soft terms; controlled physical sewing study; and closing the loop into GarmentCode-style or diffusion generators with these signals. No one has combined these; even individually, items 1–4 have zero academic precedent.
