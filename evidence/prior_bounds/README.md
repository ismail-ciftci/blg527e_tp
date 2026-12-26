# Prior bounds behind the paper's figures

The paper does not give the bounds of its uniform prior. These scripts infer them from the plotted errors; the conclusion is in the [notes](../../docs/paper_and_book_notes.md#prior-bounds).

| Script | Does |
|---|---|
| `extract_figures.py` | Reads the plotted values of Figures 1 to 4 from the PDF's vector graphics into `figure_values.csv` |
| `scan_bounds.py` | Simulates the two MMSE estimators for 672 candidate boxes, five formula variants and seven noise levels; prints how often each bound wins under resampling |
| `summarize_scan.py` | Ranks the boxes by misfit to the paper |
| `check_box.py` | Compares one box with all the distance curves on fresh datasets |

The estimates come from summing over a grid, so they contain no annealing or sampling error. "half" is the marginal likelihood with its factor one half and "printed" is the paper's eq. 3. "correct", "eq8" and "kfold" are the three forms of the PCV normalizer.

Run from this folder. The scan takes about 50 seconds with 11 workers:

```
uv run --no-project --with pymupdf python extract_figures.py ../../Martino17eusipcoPCV.pdf figure_values.csv
uv run --no-project --with numpy python scan_bounds.py figure_values.csv scan.csv 300 11
python summarize_scan.py scan.csv
uv run --no-project --with numpy python check_box.py figure_values.csv 2 12 0.002 5 130 6
```

`results/` holds the printed output of these commands. `scan.csv` is not kept, since the scan is seeded and rebuilds it.
