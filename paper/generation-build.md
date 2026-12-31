# Build the image-to-pattern development paper

The [short paper](brief.md) focuses on the 8B comparison, tests of correspondence and transfer to cloth. Its four figures include [paired uncertainty by image and contour](seam_contrasts.svg). It shares the long paper's source register and uses only the cited entries. The image-only proposal study is a separate diagnostic in Section 5.3. No reserved predictions enter the document.

```sh
python -B paper/plot_seam_contrasts.py
python -B paper/build_generation.py --brief seam-relations.pdf
python -B -m pytest -q -p no:cacheprovider tests/test_brief_paper.py tests/test_grouped_generation.py tests/test_development_manuscript.py tests/test_article_supplement.py tests/test_boundary_paper.py
```

Run from the repository root. The plot reads the two archived paired comparisons and the contour resampling table, checking the original gains, losses and point estimates. The tests compare the main table to the extended manuscript and published scores, check the plot against the aggregates and cover the target replay, unseen graphs and external images. Only aggregate data enter the build.

The editable article is [manuscript.md](manuscript.md). Its [source register](generation_sources.json) records the linked versions used in the text, including preprints. The manuscript is an identified development draft. Its links lead to public evidence on the research branch. The 2,000-image reserved evaluation remains pending. The separate repair and editing manuscripts retain their original TeX sources.

From the repository root with Python 3.10 or later, PyMuPDF, pdfLaTeX and the acmart class installed, run

```sh
python -B paper/build_generation.py ../3dGarment_Generation_Development.pdf
python -B -m pytest -q -p no:cacheprovider tests/test_grouped_generation.py tests/test_development_manuscript.py tests/test_article_supplement.py tests/test_boundary_paper.py
```

Run `python -B paper/plot_fidelity_survival.py` to rebuild the paired fidelity comparison from the public threshold grid. The builder embeds ten vector figures and typesets the article twice in a self-cleaning temporary directory. It requires neither the research server nor per-design records. Local links must resolve, every listed source must be cited, and the reader can follow the bibliography titles to the source pages. No submission metadata or acceptance claim is supplied. The development analysis includes target-assisted controls and several post hoc comparisons.

Check the subdivision diagram with `python -B scripts/plot_sewn_transfer.py --check`. The training count measures availability of unique chord labels. The development counts measure geometric transfer for a planner using training-derived panel slots. Its 14 matches on unfamiliar contours belong to a separate comparison from the two 8B generators.

Recreate the paired graph and closure comparison with `python -B paper/plot_closure_transfer.py`. The plot reads only aggregate CSVs. Check that regenerating it leaves the SVG unchanged.

The [grouped check](../docs/grouped-generation.md) uses both contour and sewn-order resampling. Its graph-level intervals supplement the original paired design-level intervals.
