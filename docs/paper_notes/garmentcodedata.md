# GarmentCodeData — writing-structure analysis (FULL)

## 0. Metadata
- Title: GarmentCodeData: A Dataset of 3D Made-to-Measure Garments With Sewing Patterns
- Authors: Maria Korosteleva (first) ... Olga Sorkine-Hornung (last); ETH Zurich + TU Dortmund (Botsch group)
- Venue: ECCV 2024; arXiv 2405.17609 (v3, https://arxiv.org/abs/2405.17609)
- One line: 115k synthetic made-to-measure garments (GarmentCode designs × sampled CAESAR-based bodies) with sewing patterns, plus the open generation pipeline (design-space sampling, automatic tailor measurements, Warp/XPBD draping with collision fixes).
- Source used: arXiv HTML v3 via HF papers mirror (full text).

## 1. Abstract — sentence by sentence (4 sentences)
- S1 [context + gap in one sentence] "Recent research interest in learning-based processing of garments, from virtual fitting to generation and reconstruction, stumbles on a scarcity of high-quality public data in the domain."
- S2 [we present X + pipeline; "first" claim] "We contribute to resolving this need by presenting the first large-scale synthetic dataset of 3D made-to-measure garments with sewing patterns, as well as its generation pipeline."
- S3 [what it contains: size, categories, body shapes, materials] "GarmentCodeData contains 115,000 data points that cover a variety of designs in many common garment categories: tops, shirts, dresses, jumpsuits, skirts, pants, etc., fitted to a variety of body shapes sampled from a custom statistical body model based on CAESAR, as well as a standard reference body shape, applying three different textile materials."
- S4 [technical contributions enabling it: three algorithms] "To enable the creation of datasets of such complexity, we introduce a set of algorithms for automatically taking tailor’s measures on sampled body shapes, sampling strategies for sewing pattern design, and propose an automatic, open-source 3D garment draping pipeline based on a fast XPBD simulator, while contributing several solutions for collision resolution and drape correctness to enable scalability."

Logic chain: learning on garments needs data → data scarce → first large-scale made-to-measure dataset + pipeline → contents (115k, categories, bodies, materials) → "to enable this" technical algorithms (measurement, sampling, draping/collisions).

Note: no numbers besides dataset size; no evaluation claim in the abstract. Dataset-paper abstract template: gap → artifact → contents → enabling tech.

## 2. Introduction — paragraph by paragraph
P1 — "Reconstructing CAD representation of garments – sewing patterns – is an increasingly relevant problem."
- Why sewing patterns matter (connect design & production; fitting; editing; fabrics); downstream drivers (generative models, virtual fitting rooms, avatars) need rest shapes from images/3D; learning-based solutions appear but "progress is hindered by the lack of open, large-scale datasets of 3D garments labeled with sewing patterns."
- Function: background + importance + the gap.
- Transition into P2: implicit — P2 asks "why not real data?"

P2 — "Gathering datasets of the required scale and diversity from real-world data faces major challenges w.r.t. copyright, paywalls and general unavailability of garment-pattern pairs."
- Real data infeasible → synthetic alternative (high quality, predictable coverage) → "However, generating a reasonably representative set is still a difficult problem." → "In this work we address the problem of design and body shape variation in synthetic garment generation, creating the first large-scale open dataset of made-to-measure garments with our generation pipeline."
- Function: prior approach A (real) limit → approach B (synthetic) → remaining difficulty → our scope statement.
- Transition: "However," then "In this work we address".

P3 — "Our design sampling process is based on the parametric modeling approach of GarmentCode, with the addition of sampling probabilities to the design variation parameters and the editing of the design space itself to reduce the chances of randomly creating invalid samples (e.g., skirts twice as long as the height of a person)."
- Method overview: GarmentCode + sampling probabilities + design-space edits; designer consultation improved patterns, added hoods; statistical body model + automatic measurements; draping via XPBD (Warp); collision constraints; "For each generation step, we implement quality control conditions to exclude bad samples from the data."
- Function: our method (one paragraph walk-through of the pipeline).
- Transition: none explicit; P4 shifts to the artifact.

P4 — "The final dataset consists of 115,000 design samples, each fitted to a random body shape and a canonical neutral body model (gender-neutral statistical average), labeled with a ground truth sewing pattern and a 3D draped mesh, alongside segmentation labels, a UV map corresponding to initial panel shapes, body measurements, design parameters and basic renders for visualization."
- Function: what the artifact contains.
- Transition: "Our work presents the following contributions:"

Contributions (verbatim bullets):
- "Controllable parametric design space of quality sewing patterns, suitable for garment design sampling."
- "Fit-aware automatic body measurement method."
- "Open-source pipeline for generating 3D garment models from sewing patterns at scale."
- "The first open, large-scale dataset of made-to-measure garments. It covers a variety of complex designs and body shapes, and provides 3D models and corresponding sewing patterns with each data point."

Intro logic chain: patterns matter → learning needs data → real data blocked (copyright/paywalls) → synthetic is the alternative but representativeness is hard → we vary design AND body shape → pipeline (GarmentCode + probabilities + QC + measurements + XPBD) → dataset contents → 4 contributions.

## 3. Related work (paragraph-style with bold lead-ins, no numbered subsections)
- "3D garment datasets." opens: "Existing datasets of 3D garments or clothed humans can be put into three categories: those based on 3D scans of physical garments, synthetic, and datasets with garments manually created by professional designers." Grouping = taxonomy of 3 categories, each with its limit (scans: expensive, noisy, copyright, low design variety, "unusable for sewing pattern reconstruction since they do not provide the sewing patterns"; designer-made: hard to scale, proprietary formats; synthetic: mostly no patterns or few styles). Closing positions against the two closest works: "Korosteleva and Lee and Liu et al. are the closest works to our new dataset ..." then "Inspired by this work, we aim to address its issues. We introduce made-to-measure design samples fitted to a variety of body shapes, increase the complexity of garment designs, add small variations to poses for robustness, and implement the generation pipeline using an open-source GPU-based simulator"; ends with the size comparison "115,000 designs compared to 23,500".
- "Automatic body measurements." opens: "To accurately generate clothing for a specific body shape, the fitting of the sewing patterns should be informed by anthropometric measurements on the body." Groups: VR-controller, point-cloud, template-landmark/polyline methods, image regression. Closing: "Our body shape measurements are taken in a similar fashion, but we additionally optimize the predefined polylines to adjust them to the given body."

## 4. Method (Sec. 3 Data Generation Pipeline)
- Overview (3.1) first two sentences: "The data generation process consists of three steps: body shape sampling, sewing pattern sampling, and draping. We sample 5,000 body shapes from a custom statistical body model, and then automatically evaluate the body measurements for each sample with a collection of algorithms designed for different types of body measurements (Sec. 3.3)." No figure referenced in the overview itself (Fig. 1 is the teaser). Order previewed: bodies+measurements (3.3) → design sampling (3.2) → fit to neutral + random body → drape with Warp (3.4). Note the preview order differs from section order and they still cross-reference each.
- Subsections: 3.1 Overview · 3.2 Design space preparation and sampling (bold lead-ins: Aligning the design parameters / Sampling probability / Updating the template patterns / [placement paragraph] / Quality control) · 3.3 Automatic body measurements (Body shape sampling / Body measurements / per-measurement paragraphs) · 3.4 Draping (Draping setup / Resolving initial collisions / Attachment constraints / Material properties / Quality control / Generation speed).
- Definition introduced (half-space attachment constraint): "To simplify attachment constraint specification, we propose what we call a half-space attachment constraint, where instead of specifying a desired location for each vertex participating in the constraint, we specify the target half-space, defined by a plane and its normal direction." Followed by a concrete instance (waist vertices above waistline) and the justification "which is agnostic to the mesh topology of the body model".
- Formula motivated-then-stated (sampling probability — stated in prose, no display math): motivation "we notice that usually, most of the design elements in daily wear follow a common style convention, with only some elements varying in style to add uniqueness to a particular piece." → mechanism "We flip a coin with a probability p_i to draw the default value of P_i. If the default value is not selected, we draw a non-default value from the corresponding parameter range uniformly." → consequence (thirds upper/lower/full-body; p_i=0.8 for symmetry).
- Design choice justified (simulator): "We choose Warp, specifically its XPBD implementation, as our backbone simulator, since it is one of very few open-source and GPU-based simulators, providing the speed and scalability necessary for data generation. However, Warp includes only basic functionality, not specifically targeted for garment draping, so we have to solve multiple challenges ..." (choice → reason → resulting problems → the rest of the section solves them). Another: collision pull constraint — "Granted, this simple approach may match the garment point to the body surface incorrectly ... but we found it helpful on average in our design drapes, see Sec. 4.3."

## 5. Evaluation design (Sec. 4 Analysis)
- 4.1 Body measurements quality: compare automatic measurements with CAESAR tailor-taken measurements (ground truth); report mean over/under-estimation per measurement; qualitative retargeting of a fitted jumpsuit to extreme PCA bodies (Fig. 8).
- 4.2 Simulation failure cases: qualitative taxonomy of failures (sliding, self-intersection, dressing failures, erroneous collision constraint); argues some failures are "legitimate" because the design is impractical.
- 4.3 Simulation pipeline ablation: 100 samples with/without collision constraints; Tab. 1 reports body-cloth and cloth-cloth collision counts (percentiles) on neutral and random bodies.
- Validity / success definitions (verbatim):
  - Pattern-level QC (3.2): "We exclude garment samples that contain self-intersecting panels, full-body garments whose total length exceeds the floor length (distance from the base of the neck to the bottom of the feet) for a given body shape, empty patterns, garments that only consist of a belt, and lower garments with a high chance of sliding off."
  - Drape-level QC (3.4): "We limit the simulation of each sample by time (5 minutes) and number of frames (2400). If the static equilibrium is not achieved, e.g., a lower garment has slid off and keeps falling, the example is marked as a fail." and "We also filter out examples with a high number of cloth-body and self-collisions, counted as the number of garment mesh edges intersecting the body mesh or the garment mesh itself, respectively."
  - Static equilibrium: fewer than 1.5% of vertices move more than 0.04 cm between frames.
- No baselines, no downstream-task benchmark, no user study (designer consultation is part of the method, not evaluation).

## 6. Numbers and claims worth citing
- 115,000 design samples; each fitted to a random body AND the neutral body (Abstract, Sec. 1, 3.1). Compared to 23,500 in K&L 2021 (Sec. 2).
- 5,000 body shapes from PCA model fit to 1,700 European CAESAR scans (3.3); 25 body measurements.
- Symmetry preference p_i = 0.8 on the left-right asymmetry parameter; ~1/3 upper, 1/3 lower, 1/3 full-body (3.2).
- Simulation success rate ≈ 72% including mesh-generation failures and QC (3.4 Quality control).
- Speed: ~7 h per 5,000 designs (10,000 patterns) on one CPU core for pattern sampling; 30 s/drape on RTX 3090, ~44 h per 5,000 drapes; ≈3,200 final designs pass QC per 5,000-batch (3.4 Generation speed).
- Measurement error vs. CAESAR: bust +2.81 cm, hip +1.99 cm, leg +3.49 cm, shoulder width −4.57 cm (4.1).
- Garment ~30k triangles; body 47.5k triangles (3.4).
- Limitations (Sec. 5): inherited GarmentCode limits — no fabric layers, sharp pleats, hardware (zippers/buttons), full outfits; minimal material model; CAESAR bias toward healthy European/North-American adults.

## 7. Relevance to OUR idea
- Enforcement at generation time: validity is enforced by (a) hand-edited design space ("lower body elements’ lengths are kept within the leg length, and cuff elements’ lengths are kept smaller than the length of corresponding sleeve or pant elements"), (b) biased sampling toward defaults/symmetry, (c) post-hoc rejection (self-intersecting panels, over-length, sliding). Seam-length equality is inherited from GarmentCode programs — not an explicit constraint. Symmetry is a sampling prior, not a hard constraint. Darts come from GarmentCode's fitted bodice.
- Validity statement that supports our gap: "Incompatibility of some parameter combinations is a common pitfall of complex parametric modeling systems, ours included." (3.2) and "These failure cases demonstrate limitations of hand-crafted design spaces" (4.2). → hand-coded parametric spaces still produce invalid patterns; a constraint solver that checks validity structurally is a principled alternative.
- Sewability/manufacturing/CAD: not addressed; output is JSON patterns for simulation. Editing: not addressed (dataset paper). Mentions design retargeting as a future application (Sec. 5).
- Threat to novelty: minimal — they do not generate from sketches or free-form inputs. But note they define a usable "simulation success rate" and collision-count QC that we should adopt or cite as the standard validity proxy.
- Useful for our proposal: GarmentCodeData is the natural source of (sketch, pattern) pairs and of harvested constraint statistics from pygarment.

## 8. Reusable sentence skeletons
1. "Recent research interest in [task family], from [A] to [B] and [C], stumbles on a scarcity of [resource] in the domain."
2. "We contribute to resolving this need by presenting the first [scale] [artifact] of [X] with [labels], as well as its [generation pipeline]."
3. "To enable the creation of [artifacts] of such complexity, we introduce [algorithm 1], [strategy 2], and propose [system 3], while contributing several solutions for [problem] to enable [scalability]."
4. "Gathering [data] of the required scale and diversity from real-world data faces major challenges w.r.t. [copyright], [paywalls] and [unavailability]. [Synthetic alternative] does not face these issues, while offering [quality] and [coverage]. However, [remaining difficulty]."
5. "[Closest work] laid significant groundwork for [X], but their [artifact] lacks [A] and does not provide [B]. Inspired by this work, we aim to address its issues."
6. "We choose [tool], since it is one of very few [open-source/GPU-based] options providing the [speed/scalability] necessary for [goal]. However, [tool] includes only basic functionality, so we have to solve multiple challenges to [goal] at scale."
7. "[Failure type] is a common pitfall of complex parametric modeling systems, ours included. After a sample is drawn, we employ additional quality control procedures to remove inadequate samples that could not be prevented with the measures above."
8. "We exclude [samples] that contain [defect 1], [defect 2], ... ; the success rate of [process], accounting for [failure sources], is about [N]%."
