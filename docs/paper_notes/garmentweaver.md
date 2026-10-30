# GarmentWeaver — writing-structure analysis

Status: PARTIAL. Full text not downloadable (arXiv blocked from shell; not on HF papers). Extracted via three targeted WebFetch passes (abs page + https://arxiv.org/html/2608.30550v1); quotes capped at ~120 chars by the fetch tool ("..." + bracketed paraphrase). Structure, metrics and all table numbers are complete.

## 0. Metadata
- Title: GarmentWeaver: Schema-Aware Structured Synthesis for Multimodal Sewing Patterns
- Authors: Yinwen Lu (first), Weihao Luo, Yueqi Zhong (last)
- Venue: ACM Multimedia 2026 (per task brief; fetched text header reads "MM '26"). arXiv 2608.30550 (v1, 2026-08-31), https://arxiv.org/abs/2608.30550
- One line: LoRA-fine-tuned LLaVA-7B that, from sketch + text (+ optional body info), first predicts a GarmentCode-style structure template (which component branches are active, with <FILL> placeholders), then fills parameters only for active slots; a "feasibility-aware" loss pushes inactive-branch values to zero and keeps active values inside schema ranges; executability is measured by Simulation Success Rate.

## 1. Abstract — sentence by sentence (120-char cap)
- S1 [task definition] "Multimodal Sewing pattern generation aims to infer executable sewing patterns from design cues such as sketches and text..."
- S2 [why this representation] "As an interpretable and simulation-compatible representation, sewing patterns are particularly valuable for digital gar..." [digital garment modeling]
- S3 [limitation of prior work: flat sequences] "However, existing methods often model garment specifications as flat long sequences, which entangles garment structure" [with detailed parameters]
- S4 [we present X] "In this paper, we present GarmentWeaver, a schema-aware framework for multimodal Sewing pattern generation."
- S5 [core mechanism] "GarmentWeaver constructs compact hierarchical targets by activating garment-relevant structural branches and predicts e..." [predicts them in a structured, two-stage manner]
- S6 [three technical pieces: "Specifically,"] "Specifically, we introduce a schema-aware target construction strategy, build the generator on top of a pretrained vision" [-language model, and add feasibility-aware regularization]
- S7 [results: accuracy + executability] "Extensive experiments show that GarmentWeaver produces more accurate and more executable sewing patterns than strong bas..." [baselines, with better simulation outcomes]
- S8 [significance] "These findings demonstrate the effectiveness of schema-aware structured generation for reliable multimodal Sewing patter..." [pattern generation]

Logic chain: task → why patterns (interpretable, simulation-compatible) → prior methods flatten structure into long sequences → schema-aware framework → activate branches + structured prediction → three components → more accurate AND more executable → schema-aware generation is the lesson. Notable: "executable" appears in S1 and S7 — executability is the paper's chosen validity word and is defined operationally as simulation success.

## 2. Introduction — paragraph by paragraph
- P1 — "Garment digitalization has become increasingly important in multimedia applications such as virtual try-on, digital fashi..." [fashion design, gaming]. Structured patterns are interpretable, simulation-ready; surveys recent work moving to them. [importance / background]. Transition: none.
- P2 — "Despite this progress, generating valid sewing patterns for complex garments remains challenging." Garments are hierarchical; flat sequence prediction → redundant components, inaccurate details, poor simulation compatibility. [root cause]. Transition: "Despite this progress,".
- P3 — "This issue becomes even more evident in multimodal Sewing pattern generation." Sketch and text are complementary but full-sequence generation cannot exploit them jointly. [problem sharpened for the multimodal case]. Transition: "This issue" (anaphoric).
- P4 — "To address this issue, we propose GarmentWeaver, a schema-aware framework for multimodal Sewing pattern generation." Two-stage (structure template → parameters), branch-aware target construction, feasibility regularization on a pretrained VLM. [our method]. Transition: "To address this issue,".
- P5 — "Extensive experiments demonstrate the effectiveness of GarmentWeaver." Qualitative, quantitative, ablation. [results]. Transition: none. Then "Our contributions are summarized as follows:".

Contributions (120-char cap):
- "We reformulate multimodal Sewing pattern generation as a structure-aware prediction problem, where hierarchical garment..." [structure is modeled explicitly instead of entangled in flat sequences]
- "We propose a schema-aware two-stage generation paradigm that first predicts a structure template and then instantiates" [its parameters, reducing ambiguity]
- "We introduce feasibility-aware regularization to constrain the predicted parameters within structure-valid branches and" [value ranges, improving executability]

Intro logic chain: importance → "valid patterns for complex garments remain challenging" because garments are hierarchical and sequences are flat → worse with multimodal cues → schema-aware two-stage + regularizer → experiments → 3 contributions (reformulation / paradigm / regularizer). Five short paragraphs; a "reformulate the problem" contribution bullet is used as the first bullet.

## 3. Related work
- 2.1 Garment Reconstruction and Sewing Pattern Estimation — opens "Garment modeling has long been studied in computer vision and graphics." Groups: geometry/body-aware reconstruction; implicit clothed-human; pattern estimation from geometry/images. Closes: "However, these approaches still mainly treat pattern recovery as estimation from geometry or images, rather than struc..." [structured generation from sketches/text; no explicit hierarchy].
- 2.2 Structured Garment Representations and Program-Based Modeling — opens "Another important direction is to represent garments in an executable structured form." Groups: programmatic representations/datasets (GarmentCode, GarmentCodeData); program synthesis / topology-aware (Design2Garment etc.). Closes: "In contrast, our method adopts a schema-aware formulation in which garment structure is predicted first and detailed" [parameters are restricted to valid branches].
- 2.3 Multimodal Garment Generation with Structured Priors — opens "Recent progress in multimodal generative modeling has pushed garment generation toward more controllable and practical" [settings]. Groups: garment-specific multimodal generators (AIpparel, ChatGarment, SewingLDM, GarmageNet, GarmentDiffusion); general pretrained multimodal/3D models. Closes: "Different from these approaches, our method uses a pretrained vision-language model together with schema-aware structured" [generation].
Device: three subsections = three axes of the contribution (task framing / representation / backbone), each closed with "However … rather than", "In contrast, our method", "Different from these approaches".

## 4. Method
- Overview: "We propose GarmentWeaver, a schema-aware framework for multimodal Sewing pattern generation." "Given a garment sketch I, a textual description T, and optional body-related information B, the goal is to predict an..." [executable, simulatable garment representation]. No figure reference inside Sec. 3 (Fig. 2 pipeline sits before it); no explicit roadmap sentence.
- Subsections: 3.1 Problem Formulation → 3.2 Schema-Aware Dynamic Encoding → 3.3 Two-Stage Structured Generation → 3.4 Feasibility-Aware Regularization.
- Definitions: schema = full set of m parameter slots with an activation mask M(C) ("Here, m denotes the number of parameter slots in the full garment schema."); structural component C "determines the active garment branches and component configurations"; target = structure template with <FILL> placeholders, then filled; outputs converted to GarmentCode (exact syntax not given).
- Formula motivation: "garment representations naturally contain two different types of variables" → Eq. 2 decomposes target into structure C and parameters P (two-variable-type argument → two-stage model).
- Design justification: "To further improve executability, we introduce a feasibility-aware regularization that constrains the completed..." [representation to the structure-valid space].
- Regularizer precisely: for inactive slots (M_j(C)=0) L_inv = squared L2 of predicted value (push to 0); for active slots L_range = squared violation below lower bound l_j or above upper bound u_j (zero inside range); added to two autoregressive losses with λ_inv = 0.1, λ_range = 0.05.
- Writing weaknesses observed (useful as "don't do this"): λ values mentioned in 3.3 before the regularizer is defined in 3.4; regularizer written over continuous values although the model emits tokens — the mapping is not explained; L_inv duplicates what masking already does.

## 5. Evaluation design
- Sec. 4 has no lead paragraph; 4.1 opens "Experiments are conducted on a large-scale garment dataset derived from GarmentCodeData [13] and related multimodal gar..." [~120,000 samples]. Sketches via PiDiNet, text via Qwen2-VL. Splits not reported.
- Backbone LLaVA-7B + LoRA; 1×32 GB vGPU, 3 epochs, lr 2e-5, batch 128, seq 2048, 30% independent modality dropout.
- Baselines: AIpparel, Design2Garment(Code), SewingLDM, ChatGarment.
- 4.2 Qualitative; 4.3 Quantitative (Table 1): Panel IoU — "Panel IoU measures the IoU between predicted and ground-truth 2D garment panels, and Trans L2 measures the L2 de..." [distance of panel translations]; "#Panel and #Edge evaluate whether the predicted numbers of panels and panel edges match the ground truth." Table 2: compactness (full vs effective sequence length). Table 3: Simulation Success Rate.
- Validity metric, verbatim: "We additionally evaluate Simulation Success Rate to measure the executability of generated sewing patterns." Table 3 caption: "We report the percentage of samples that can be successfully simulated in 3D without failure." Computed by converting outputs to GarmentCode and running the GarmentCode simulator on 1,000 randomly sampled results per method; failure criteria not specified. "Valid"/"executable" themselves are never formally defined; validity is only enforced softly (L_inv, L_range) and only measured via SSR.
- 4.4 Ablation (qualitative only, Fig. 5): w/o sketch; LLaVA-13B; w/o feasibility regularization (→ "redundant structures"); direct full-sequence prediction (→ distorted panels, some unsimulatable).
- Sec. 5 Application: instruction-based editing of sketch-generated patterns. No user study.

## 6. Numbers and claims worth citing
- Dataset ~120,000 samples from GarmentCodeData + related (Sec. 4.1).
- Table 1 (IoU↑ / TransL2↓ / #Panel↑ / #Edge↑): AIpparel 0.834 / 1.783 / 91.3% / 86.53%; Design2Garment 0.852 / 1.169 / 94.5% / 88.36%; SewingLDM 0.793 / 1.200 / 97.8% / 82.71%; ChatGarment 0.864 / 1.147 / 98.4% / 89.03%; Ours 0.869 / 1.130 / 97.2% / 89.52%. (Ours not best on #Panel.)
- Table 3 Simulation Success Rate (%): AIpparel 73.9; Design2Garment 87.1; SewingLDM 61.4; ChatGarment 97.9; Ours 98.3 (1,000 samples/method).
- Table 2 compactness: overall full length 118.24 → effective 59.75 (49.53% reduction); bottom-only 87.01% reduction.
- SSR ranking mirrors "how programmatic the output is": SVG/vector generators (SewingLDM 61.4, AIpparel 73.9) < program generators (D2GC 87.1, ChatGarment 97.9, Ours 98.3).
- Limitation: "The main limitation comes from the underlying structured garment representation." — pockets, belt loops, attachments outside the schema cannot be produced.

## 7. Relevance to OUR idea
- Enforcement at generation time: soft, schema-level only. Two mechanisms: (i) structure-first prediction with an activation mask so inactive branches get no parameters; (ii) a loss penalizing out-of-range values. No seam-length equality, symmetry, darts or ease constraints beyond what GarmentCode's parametric templates already encode internally; the "feasibility" is about staying inside GarmentCode's parameter boxes, not about geometric sewability. This is the closest existing "validity-by-structure" argument — our proposal should name it and say that range-boxed template parameters are a weaker form of feasibility than a solved constraint graph.
- Validity measurement: SSR = GarmentCode simulation completes; no 2D geometric check; executability conflated with simulatability.
- Editing: instruction-based re-generation (Sec. 5), no constraint preservation guarantee.
- CAD/manufacturing: output is GarmentCode → simulation; no DXF/export, fabrication, or notches.
- Supports our gap (120-char cap): "Despite this progress, generating valid sewing patterns for complex garments remains challenging." and the limitation "The main limitation comes from the underlying structured garment representation." — template-bound schema cannot express pockets/attachments; our constraint graph is not template-bound.
- Threat to novelty: "schema-aware structured generation" + VLM backbone + "structure-valid branches" + "feasibility-aware regularization" overlaps lexically with "VLM → constraint graph → solver". Differentiators to state explicitly: (a) our constraints are geometric relations (equal seam lengths, symmetry, dart closure, ease), solved exactly, not a parameter range loss; (b) sewability is guaranteed by the solver, not encouraged by a loss and measured post hoc by SSR; (c) edits are re-solves, not regenerations.

## 8. Reusable sentence skeletons
1. "[Task] aims to infer executable [artifacts] from design cues such as [A] and [B]. As an interpretable and [tool]-compatible representation, [artifacts] are particularly valuable for [domain]."
2. "However, existing methods often model [object] as [flat/unstructured form], which entangles [structure] with [details]."
3. "Despite this progress, generating valid [artifacts] for complex [objects] remains challenging. [Objects] are inherently hierarchical, yet [prior formulation] treats them as …, leading to [failure 1], [failure 2] and [failure 3]."
4. "This issue becomes even more evident in [harder setting], where [cue A] and [cue B] provide complementary information that [prior formulation] struggles to exploit jointly."
5. "We reformulate [task] as a [adjective]-aware prediction problem, where [structure] is modeled explicitly rather than entangled in [prior form]." (contribution bullet that claims a reformulation)
6. "[Representations] naturally contain two different types of variables: [discrete structure] and [continuous parameters]. We therefore decompose …" (motivate a two-stage design from variable types)
7. "To further improve [property], we introduce a [name] regularization that constrains the [output] to remain within the [valid space]."
8. "We additionally evaluate [Metric] to measure the [property] of generated [artifacts]: the percentage of samples that can be successfully [executed] without failure." (operational validity metric — to extend with our stricter geometric checks)
