# Processed ELSST pairs

These Parquet files are the ELSST train and test pairs used for calibration and for the held-out evaluation. They were built from `datasets/raw_datasets/ELSST_R5.rdf` with `python scripts/process_dataset.py elsst` (70/30 split by concept, seed 42).

Each split has `terms`, `concepts`, `positive_pairs`, `negative_pairs` and `hierarchy_pairs` files. Pairs store integer term ids (`idx1`, `idx2`) that point into the `terms` file of the same split.

Source: European Language Social Science Thesaurus (ELSST), CESSDA ERIC, Version 5, https://doi.org/10.5281/zenodo.13843400. Licensed under CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/). These derived files are shared under the same licence.

No APA data is included. The APA pairs can be rebuilt with the same script by anyone with access to the APA Thesaurus.
