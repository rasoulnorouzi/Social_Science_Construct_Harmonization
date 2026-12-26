# Social Science Construct Harmonization

This project benchmarks machine learning models for concept harmonization: merging heterogeneous social science terms (e.g., "Insomnia" and "Sleeping Disorders") into unified constructs. A factorial design crosses four embedding models with three harmonization strategies (HDBSCAN clustering, pairwise cosine thresholding, seeded clustering), next to a character 3-gram baseline without a language model. Each pipeline is evaluated on two expert thesauri and five diagnostic tests (embedding stability, lexical trap, rare-word bias, semantic decay, structural alignment).

The calibration of HDBSCAN also tested a UMAP reduction of the embeddings. The best F1 came without it for all four models, so the reported results cluster the full embeddings.

## Versions

| Tag | Commit | Corresponds to |
|-----|--------|----------------|
| `v1.0-submission` | `1db82da` | Results reported in the initial submission to *Communications Psychology* (archived on Zenodo, doi:10.5281/zenodo.24355576) |
| `v2.1` | (this tag) | Results reported in the revised manuscript: revised pair construction, seed sampler, character 3-gram baseline and diagnostics (archived on Zenodo, doi:10.5281/zenodo.25670028) |

Check out a tag to obtain the exact code, settings and results behind a manuscript version:

```bash
git checkout v1.0-submission   # initial submission
git checkout v2.1              # revised manuscript
```

## Data

| Dataset | Role | Licence / access |
|---------|------|------------------|
| ELSST (European Language Social Science Thesaurus), release used: `ELSST_R5.rdf` | Calibration (train split) and held-out test (test split) | CC BY-SA 4.0, included in `datasets/raw_datasets/`; also at https://elsst.cessda.eu |
| APA Thesaurus of Psychological Index Terms (Zthes XML), release file dated 4 February 2026 | Out-of-distribution evaluation only; never used for calibration | Rights belong to the American Psychological Association. Not redistributed here. Request access from psycdatabases@apa.org |

The processed ELSST pairs used in the paper are included in `datasets/processed_datasets/elsst/` (Parquet, CC BY-SA 4.0), so the ELSST analyses can start at step 3 below. To reproduce the APA analyses, place the APA Zthes export at `datasets/raw_datasets/APA.xml` and run step 2.

## Reproducing the results

1. **Environment:** Python 3.13. Install dependencies with `pip install -r requirements.txt`. The file is UTF-16 encoded; if your tooling rejects it, convert it first with `iconv -f utf-16 -t utf-8 requirements.txt > requirements-utf8.txt`. On Google Colab, torch, sentence-transformers, scikit-learn, pandas and pyarrow are preinstalled; install the rest with `pip install rdflib wordfreq umap-learn`.
2. **Build pair datasets:** `python scripts/process_dataset.py` (about one minute). It writes Parquet files to `datasets/processed_datasets/elsst/` (prefixes `train_` and `test_`) and `datasets/processed_datasets/apa/` (no prefix). Each split has `terms`, `concepts`, `positive_pairs`, `negative_pairs` and `hierarchy_pairs` files; pairs store integer term ids (`idx1`, `idx2`) that point into the `terms` file. `python scripts/process_dataset.py --count-only` prints the counts without writing; `python scripts/process_dataset.py elsst` (or `apa`) builds one data set only.
   - ELSST is split 70/30 by concept with seed 42. Concepts are grouped with union-find so that no term appears in both splits. APA is built once over the whole thesaurus (no split).
   - Positive pairs are label combinations within a concept.
   - Negative pairs are all label combinations (preferred labels and entry terms) of two concepts that are not on the same family line; each concept's ancestors and descendants, up to the root, are excluded.
   - Broader/narrower pairs (a concept with each of its ancestors) are written to a separate file and are not part of the benchmark.
3. **Calibrate (ELSST train split only):** run `analysis/pairwise_analysis.ipynb` (models and character 3-gram baseline), `analysis/clustering_analysis.ipynb` and `analysis/seed_clustering_analysis.ipynb`. Each notebook prints the selected values as a block to paste into `scripts/config.py` (`BEST_PAIRWISE_THRESHOLDS`, `BEST_NGRAM_THRESHOLD`, `BEST_CLUSTERING_PARAMS`, `BEST_SEEDED_PARAMS`).
4. **Evaluate and run diagnostics with the frozen settings:** run `analysis/elsst_diagnostic_analysis.ipynb` (ELSST test split) and `analysis/apa_diagnostic_analysis.ipynb` (full APA thesaurus). Both notebooks first check that `config.py` matches the calibration results. Numerical outputs go to `analysis/results/{elsst,apa}/`. Lists of APA term pairs go to `analysis/results/apa_pairs_local/`; git ignores this folder, because the APA terms are licensed and must not be shared. Set `FAST_DEBUG = True` in the configuration cell for a quick test run on a sample (not valid results).
5. **Tables:** `analysis/paper_tables.ipynb` reads the result CSVs of both diagnostic notebooks and writes every table of the paper and the numbers in Figure 2 to `analysis/results/paper/` (CSV and LaTeX). The file names follow the paper (`table1` to `table4b`, `figure2`, `S1` to `S5`); files that start with `extra` are not in the paper. The APA result files are included, so this step also runs without the APA Thesaurus.

**Device:** `scripts/config.py` uses the GPU when one is available (`HARMONIZATION_DEVICE=cpu` forces the CPU). The GPU only encodes the terms; similarity matrices, clustering, metrics and the bootstrap run on the CPU, so results do not depend on the device beyond the rounding of the encoder. The APA notebook holds about 60 million pairs in memory; use a runtime with at least 12 GB RAM (high-RAM on Colab).

### What each diagnostic computes

| Test | Pairs | Output |
|------|-------|--------|
| Embedding stability | all | Mean and SD of F1, mean change from the noise-free run, agreement of predicted matches (Jaccard overlap of predicted synonym pairs) under Gaussian embedding noise; seed variation of seeded clustering reported separately |
| Lexical trap | negatives with character 3-gram Jaccard > 0.5 vs = 0 | False-positive rates |
| Rare-word bias | positives in the bottom vs top decile of word frequency | Recall gap, overall and within three lexical-overlap bands |
| Semantic decay | positives with Jaccard > 0.5 vs = 0 | Recall gap |
| Structural alignment | negatives with a thesaurus path | (A) Spearman ρ between similarity and path length per model; (B) false-merge rate by path length per pipeline |

Further outputs: false-positive rate and F1 at the ELSST test prevalence, broader/narrower merge rates by depth, 95 % concept-level bootstrap intervals and paired F1 differences, top-k recall and correct matches among the top 100/500/1,000 ranked pairs.

Definitions of the techniques, metrics and diagnostic tests are in [`analysis/methodology.md`](analysis/methodology.md). The audit-set thresholds are explained in [`analysis/sampling_threshold_logic.md`](analysis/sampling_threshold_logic.md).

The result CSVs are in `analysis/results/` as regular files; Git LFS is not needed. The APA folder has numbers only: files that list APA term pairs are left out, and anyone with access to the thesaurus can make them again with step 4. The v1.0-submission tag still stores them with Git LFS.

## Testing your own vocabulary

You can run the same evaluation and the five diagnostic tests on your own terms. You need a list in which you already know which terms are synonyms.

1. **Write your terms in a CSV file** with the columns `concept`, `label` and `parent`, one row per term. Save it as `datasets/raw_datasets/own_vocabulary.csv` (UTF-8).

   ```csv
   concept,label,parent
   sleep,Sleep disorders,
   insomnia,Insomnia,sleep
   insomnia,Sleeplessness,sleep
   apnea,Sleep apnea,sleep
   apnea,Sleep apnoea,sleep
   ```

   - `concept`: an id you choose. Rows with the same id are synonyms, and the first one is the preferred label.
   - `label`: the term.
   - `parent`: the id of the broader concept. Leave it empty if there is none. Without parents, the structural alignment test has no results.

2. **Build the pairs:** `python scripts/process_dataset.py own`
3. **Run the tests:** open `analysis/apa_diagnostic_analysis.ipynb`, change `DATA_KEY = "apa"` to `DATA_KEY = "own"` near the top, and run all cells. The results go to `analysis/results/own/`.

The main files to read are `primary_performance.csv`, `lexical_trap.csv`, `semantic_decay.csv`, `rare_word.csv`, `stability.csv` and `structural_alignment.csv`. Compare them with the same files in `analysis/results/elsst/`.

Three things to keep in mind:

- The thresholds in `scripts/config.py` were calibrated on ELSST. They may not be the best ones for your terms.
- The tests need enough pairs. Look at the number of pairs in each test (`n_hard`, `n_easy`, `n_rare`, `n_common`) before you read a rate.
- Git ignores your CSV file, your pairs and your results, so they stay on your computer.

**Your own model:** add it to `MODELS` in `scripts/config.py`, run the three calibration notebooks (step 3 of [Reproducing the results](#reproducing-the-results)), copy the values they print into `scripts/config.py`, and add the model to `MODELS_TO_EVAL` in the diagnostic notebook.

## Interactive demo

`web-concept-clustering/` is a [browser app](https://rasoulnorouzi.github.io/Social_Science_Construct_Harmonization/) that harmonizes your own list of labels with pairwise thresholding or HDBSCAN clustering. The defaults are the calibrated settings of the paper. It runs with All-MPNet-Base-v2 and BERT Base; the compressed versions of these models were not evaluated. It can also search ELSST for the closest matches to a concept or short phrase; this search was not evaluated either.

## Citation

Norouzi, R., Kleinberg, B., Vermunt, J., & Van Lissa, C. J. (2026). *A Performance Evaluation and Error Mode Analysis of Psychological Concept Harmonization via Text Embeddings* (Version v2.1) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.25670028

## Licence

GNU General Public License v3.0. See [`LICENSE`](LICENSE).
