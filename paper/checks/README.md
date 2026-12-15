# Auditing the paper

Run the commands at the repository root.

```sh
python paper/source/verify_paper_numbers.py
python paper/source/figures/generate_figures.py
```

The audit reads the [published tables](../tables/) and [episode_metrics.csv](episode_metrics.csv). This compact extract contains source-camera jitter and initial and final physics predicates from each simulation. These fields supplement the strict acceptance columns in Experiment 1. Transfer and policy statistics are recomputed directly from the CSV files.

The second command rebuilds the six plots into `paper/source/figures/generated/` and checks text placement. The released PDF sources remain unchanged. The inputs include compressed WebP versions of the selected human, composite and wide frames, plus frame IDs and visible scene labels. Image compression and font availability can affect the rendered PDFs. See the [media credits](../../ego2robot/corpus/README.md) for each source collection.
