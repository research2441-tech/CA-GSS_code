# CA-GSS: acquisition-cost-aware grouped swarm search for phishing website detection

Code for the manuscript *Acquisition-Cost-Aware Joint Feature and Hyperparameter Search for Phishing Website
Detection under Duplicate-Controlled and Cross-Dataset Evaluation* (M. Arivukarasi).

The grouped swarm search (GSS) selects phishing indicators and tunes an XGBoost–CatBoost probability fusion jointly.
Feature inclusion is an angle-parameterised probability vector (the quantum-inspired representation, computed
classically). The subset penalty is the modelled acquisition cost of the network sources the indicators need, with
shared queries paid once.

## Files (single flat folder)

| File | Purpose |
|---|---|
| `get_data.py` | Downloads the three public corpora into this folder |
| `data_sources.py` | Loaders, grouping keys (feature vector / registered domain), source map and latency model |
| `search_core.py` | Search spaces, learners, inner-CV evaluator with cache, GSS, GA, PSO, random search |
| `metrics.py` | Classification, calibration and confusion-matrix metrics |
| `run_jobs.py` | All experiment jobs (protocols P1–P4, baselines, ablations, budget study, sensitivity); resumable |
| `url_features.py` | Shared lexical URL extractor for the cross-dataset test |
| `run_transfer.py` | Trains on the 2021 corpus, tests on 2022–2023 PhiUSIIL URLs |
| `posthoc.py` | Duplicate statistics, source permutation importance, deployment measurements, latency perturbation |
| `analyze.py` | Aggregation, corrected resampled t-test, Holm adjustment, non-inferiority tests |
| `make_diagrams.py`, `make_figs.py` | Figures 1–9 (grayscale) |
| `verify_refs.py`, `refs_lib.py` | Crossref check of every reference DOI |
| `results_runs.zip` | Run-level JSON outputs of the reported experiments |
| `analysis.json`, `posthoc.json`, `transfer.json`, `all_runs.csv` | Aggregated results used in the paper |

## Reproduce

```bash
pip install -r requirements.txt
python get_data.py                      # UCI 327, 2021 corpus, PhiUSIIL metadata
python run_jobs.py --out runs --workers 2
python run_transfer.py transfer.json
python posthoc.py runs posthoc.json
python analyze.py runs analysis
python make_diagrams.py figs
python make_figs.py . figs              # expects analysis/, posthoc.json, transfer.json in the given folder
```

The full job list (417 jobs) took about four and a half hours on two cores of an Intel Xeon at 2.30 GHz. Jobs write one JSON
file each and finished jobs are skipped on restart.

## Protocols

- **P1 grouped (primary):** StratifiedGroupKFold, 5 folds × 2 repeats, grouped by identical feature vector; inner
  3-fold CV grouped by the same key.
- **P2 duplicate-free:** exact duplicate rows removed, then P1.
- **P3 random:** five stratified 80/20 splits (seeds 11, 23, 37, 53, 71), for comparison with earlier work only.
- **P4 domain-grouped:** 2021 corpus, 5 folds grouped by registered domain.

Every optimiser spends exactly the same number of unique objective evaluations (cache hits do not count).

## Data sources

- UCI Phishing Websites, dataset 327, doi:10.24432/C51W2X (Hugging Face mirror `itsprofarul/dataset-phishing`).
- Hannousse & Yahiouche (2021) web-page phishing corpus, Hugging Face mirror `pirocheto/phishing-url` (CC BY 4.0).
- PhiUSIIL, cleaned release `it4lia/PhiUSIIL_cleaned` (CC BY 4.0); only the URLs are used.

The acquisition latencies in `data_sources.SOURCES` are modelling assumptions, not measurements.

## License

MIT.
