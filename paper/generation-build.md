# Build the image-to-pattern development paper

The editable article is [manuscript.md](manuscript.md). Its [source register](generation_sources.json) records the linked versions used in the text, including preprints. The manuscript is an identified development draft. Its links lead to public evidence on the research branch. The 2,000-image reserved evaluation remains pending. The separate repair and editing manuscripts retain their original TeX sources.

From the repository root with Python 3.10 or later, PyMuPDF, pdfLaTeX and the acmart class installed, run

```sh
python -B paper/build_generation.py ../3dGarment_Generation_Development.pdf
python -B -m pytest -q -p no:cacheprovider tests/test_grouped_generation.py tests/test_development_manuscript.py tests/test_article_supplement.py
```

The builder embeds the five existing vector figures and typesets the article twice in a self-cleaning temporary directory. It requires neither the research server nor per-design records. Local links must resolve, every listed source must be cited, and the reader can follow the bibliography titles to the source pages. No submission metadata or acceptance claim is supplied. The development analysis includes target-assisted controls and several post hoc comparisons.

Recreate the paired graph and closure comparison with `python -B paper/plot_closure_transfer.py`. The plot reads only aggregate CSVs. Check that regenerating it leaves the SVG unchanged.

The [grouped check](../docs/grouped-generation.md) uses both contour and sewn-order resampling. Its graph-level intervals supplement the original paired design-level intervals.
