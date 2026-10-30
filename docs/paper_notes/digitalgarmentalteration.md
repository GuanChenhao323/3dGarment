# Digital Garment Alteration — writing-structure analysis (PARTIAL)

**Status: PARTIAL.** Full text could not be obtained in this session: the paper is not on arXiv (arXiv 2312.08386 is a different paper, PerfectTailor by Qi & Igarashi); the open-access PDFs (UTS OPUS, 61.6 MB; Wiley CC-BY; EG DigLib) all refused automated fetching, and the local browser bridge disconnected mid-task. What follows is built from the abstract (ETH CDL project page, EG DigLib record, Semantic Scholar/OpenAlex metadata) and the acknowledgements. Sections 2–4 and 6 are therefore thin and explicitly marked as inferred where applicable. Verbatim abstract quotes are limited to the first 6–8 words of each sentence (the fetch layer returned only that much); the rest is close paraphrase.

Re-fetch targets when a browser is available: https://opus.lib.uts.edu.au/bitstream/10453/182359/2/Digital%20Garment%20Alteration.pdf (accepted version, CC BY 4.0) or https://doi.org/10.1111/cgf.15248.

## 0. Metadata
- Title: Digital Garment Alteration
- Authors: Anna Maria Eggler (first; ETH Zurich), Raphael Falque, Mark Liu, Teresa Vidal-Calleja (UTS Sydney), Olga Sorkine-Hornung (ETH), Nico Pietroni (last; UTS Sydney)
- Venue: Pacific Graphics 2024 / Computer Graphics Forum 43(7), e15248; DOI 10.1111/cgf.15248; section "Garment Modeling and Simulation"; CC BY 4.0; 16 pages
- Funding: ERC Consolidator Grant MYCLOTH (101003104); Australian Space Research Network seed grant on automating fit in spacesuit design/manufacturing
- One line: automates tailor-style garment alteration — assess fit on a reference body, then compute pattern modifications (via a linear program, alternating global geometric optimization and physical simulation, with anisotropic woven-fabric modeling, seam matching, darts, gussets) that reproduce that fit on a target body; validated with digital AND physical garments.

## 1. Abstract — sentence by sentence (7 sentences; first words verbatim, remainder paraphrased)
- S1 [context: what alteration is] "Garment alteration is a practical technique to adapt ..." — an existing garment is adjusted to fit a different body.
- S2 [how it is done today / implicit gap: skilled manual labor] "Typically executed by skilled tailors, this process involves a series ..." — tailors plan a sequence of fabric removals/additions to achieve the intended fit.
- S3 [we propose X] "We propose an innovative approach to automate this process ..." — automatically compute feasible pattern modifications so the garment fits another body.
- S4 [mechanism, step 1→2] "We first assess the garment's fit on a ..." — fit is assessed on a reference body, then reproduced on the target body by solving a linear program for pattern edits.
- S5 [mechanism, solver structure] "We compute these alterations by employing an iterative ..." — iterative scheme alternating global geometric optimization and physical simulation.
- S6 [mechanism, domain fidelity] "Our method utilizes geometry-based simulation of woven fabric's ..." — models anisotropic woven-fabric behavior; incorporates tailoring constraints such as seam matching; supports darts and gussets.
- S7 [evidence: digital + physical] "We validate our technique by producing digital and ..." — digital and physical garments demonstrate practical, achievable alterations.

Logic chain: alteration is useful → done manually by skilled tailors → we automate it → assess fit on reference, transfer via LP → alternate geometry optimization & simulation → respect fabric anisotropy, seam matching, darts, gussets → validated digitally and physically.

Observations on the writing: (i) no explicit "However, prior work ..." sentence — the gap is carried by "Typically executed by skilled tailors"; (ii) three consecutive mechanism sentences, each adding one layer (pipeline → solver → domain constraints); (iii) the evidence sentence foregrounds PHYSICAL fabrication, which is the Pacific Graphics / CGF credibility move for a sewability claim.

## 2. Introduction — paragraph by paragraph
NOT OBTAINED. Expected structure from the abstract and venue conventions (inferred, unverified): P1 made-to-measure / alteration practice and its value (sustainability, reuse of existing garments); P2 how tailors alter (seams, darts, gussets) and why it needs expertise; P3 digital pattern-adjustment prior work (3D-edit-driven 2D adjustment, e.g. PerfectTailor; flattening-based pattern making; retargeting/grading) and its limits (ignores tailoring constraints, uniform flattening, no physical validation); P4 our method; P5 contributions. Fill in from the PDF.

## 3. Related work
NOT OBTAINED. From the abstract's framing, the expected groupings are: garment retargeting/grading across body shapes; pattern adjustment driven by 3D edits; computational pattern making/flattening with woven-fabric anisotropy (the last author's earlier SIGGRAPH line); fit evaluation and cloth simulation. Verify against the PDF.

## 4. Method
NOT OBTAINED in text. From the abstract: pipeline = (1) fit assessment on the reference body; (2) linear program over pattern modifications to reproduce that fit on the target; (3) outer iteration alternating global geometric optimization with physical simulation; (4) constraint set includes seam matching (equal seam lengths after alteration), darts, gussets; (5) fabric model is anisotropic woven (warp/weft/shear). The LP formulation strongly suggests alterations are parameterized as a small set of linear "let out / take in" amounts along alteration lines, with seam-matching as linear equality constraints — this is the part most relevant to us and must be checked verbatim.

## 5. Evaluation design
From abstract/record only: validation by producing digital garments (simulation on target bodies) and physical garments (sewn and worn). No metric names available. Check the PDF for: fit metrics (strain/pressure/ease maps), comparison to manual tailor alterations, number of garments and bodies, and whether seam-length mismatch is reported as a validity statistic.

## 6. Numbers and claims worth citing
- 16-page CGF article, Pacific Graphics 2024 (EG DigLib record).
- Validated with physical garments (abstract S7) — one of the few pattern-editing works with fabricated output.
- Supports darts and gussets as alteration primitives (abstract S6).
- Seam matching is treated as an explicit tailoring constraint (abstract S6).
- OpenAlex: 63 referenced works; cited by ~9 (Oct 2026).
- Spacesuit-fit automation listed as an application context (acknowledgements).

## 7. Relevance to OUR idea
- Enforcement at generation time: yes for the ALTERATION step — seam matching and dart/gusset handling are constraints inside an LP, i.e., sewability is maintained by a solver rather than by a program. This is the closest methodological cousin to our "constraint graph → solver" stage, but applied to a given, already-valid pattern and a fit target, not to VLM-proposed rough geometry.
- Validity/sewability/manufacturing: physical garments were sewn → sewability demonstrated by construction. Editing: the whole paper is an edit operation (alter to new body). CAD export: unknown.
- Supports our gap (paraphrased from abstract): alteration is "typically executed by skilled tailors" through a planned sequence of fabric changes — i.e., expertise-bound and manual; automation of the constraint logic is the contribution. We can cite it as evidence that (a) seam matching / darts / gussets are the right constraint vocabulary, and (b) LP/convex solvers over pattern edits are a viable, fabrication-validated route.
- Threatens novelty: a solver-based, seam-matching-aware pattern modifier already exists for the retargeting case. Our differentiation must be: input is a free-form sketch + VLM proposal (no valid starting pattern), constraints are harvested automatically from pygarment rather than hand-specified, and the solve produces a new design rather than re-fitting an existing one. Verify from the PDF whether they ever start from an invalid or hand-drawn pattern.

## 8. Reusable sentence skeletons (from the abstract's structure)
1. "[Practice] is a practical technique to adapt [existing artifact] to [new target]."
2. "Typically executed by skilled [experts], this process involves a series of [operations] to achieve [goal]."
3. "We propose an innovative approach to automate this process by computing [feasible modifications] that [achieve goal]."
4. "We first assess [property] on a [reference], and then reproduce it on [target] by solving a [linear program / constrained optimization] over [modifications]."
5. "We compute these [modifications] by employing an iterative process that alternates between [global geometric optimization] and [physical simulation]."
6. "Our method utilizes [domain-faithful model], incorporates [domain constraints such as seam matching], and supports [domain primitives such as darts and gussets]."
7. "We validate our technique by producing both digital and physical [artifacts], demonstrating practical and achievable [results]."
