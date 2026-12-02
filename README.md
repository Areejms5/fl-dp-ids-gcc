# Federated threat detection for cross-border cyber cooperation in the GCC

Code and result files for the practicum report *Federated Threat Detection for Cross-Border Cyber Cooperation in the GCC: Evaluating Detection Performance, Privacy, Integrity and Data-Protection Requirements*. The scripts simulate several organizations that train a shared intrusion-detection model with FedAvg, with and without DP-SGD, on label-skewed partitions of the public UNSW-NB15 dataset.

The scripts and CSV files are the exact files used for the results in the report. They have not been edited since the runs.

## Setup

1. Install Python 3.12 and the packages in `requirements.txt` (`pip install -r requirements.txt`).
2. Download `UNSW_NB15_training-set.csv` from the [UNSW-NB15 dataset page](https://research.unsw.edu.au/projects/unsw-nb15-dataset) and place it in `data/`.

## Scripts

| Script | Report section | Output |
|---|---|---|
| `run_experiments.py` | E1, E2, E3 (Sections 6.1 to 6.3), tuning (Appendix C), full-data confirmation (Appendix E) | `results_final.csv`, `results_poison_sigma2.csv`, `results_poison_sigma4.csv`, `results_full_data.csv` |
| `run_node_sensitivity.py` | E4 (Section 6.4) | `results_node_sensitivity.csv` |
| `run_local_only.py` | E5 (Section 6.5) | `results_local_only.csv` |
| `run_mia.py` | E6 (Section 6.6) | `results_mia.csv`, `results_mia_canary.csv` |
| `run_centralised_only.py` | Centralized baseline at lr 0.2 | `results_centralised_lr0.2.csv`, `results_centralised_full_lr0.2.csv` |
| `replay_categories.py`, `cat_coverage.py` | Per-category recall (Appendix G) | `category_recall_replay.csv`, `replay_checks.csv` |

All other scripts import helper functions from `run_experiments.py`, so keep them in the same folder. `--seeds 5` runs the fixed seeds 0 to 4. Each seed sets the train/test split, the partition, the model initialization and batch order, and the flipped labels. The 20,000-row subset (`--max-rows 20000`) is drawn once with seed 0.

The docstring of `run_experiments.py` still contains a "STATUS: written without being executed" note from before the first run. It is out of date and was left in place so that the file stays identical to the one used for the results.

## Commands

Run from the repository root (Windows Command Prompt, one command per line).

```
:: Tuning (validation data only), repeat for each learning rate tested
python run_experiments.py --data ".\data\UNSW_NB15_training-set.csv" --label-col label --max-rows 20000 --eval-on val --seeds 3 --rounds 20 --alphas 100 --sigmas 1.0 --poison-flips 0.5 --lr 1.0 --lr-dp 1.0 --out tune4_lr1.csv

:: E1-E3 final run
python run_experiments.py --data ".\data\UNSW_NB15_training-set.csv" --label-col label --max-rows 20000 --seeds 5 --rounds 20 --lr 1.0 --lr-dp 2.0 --sigmas 1.0 2.0 4.0 8.0 --out results_final.csv

:: E3 poisoning at sigma 2 and 4
python run_experiments.py --data ".\data\UNSW_NB15_training-set.csv" --label-col label --max-rows 20000 --seeds 5 --rounds 20 --lr 1.0 --lr-dp 2.0 --alphas 1.0 --sigmas 2.0 --poison-sigma 2.0 --out results_poison_sigma2.csv
python run_experiments.py --data ".\data\UNSW_NB15_training-set.csv" --label-col label --max-rows 20000 --seeds 5 --rounds 20 --lr 1.0 --lr-dp 2.0 --alphas 1.0 --sigmas 4.0 --poison-sigma 4.0 --out results_poison_sigma4.csv

:: E4 number of nodes
python run_node_sensitivity.py --data ".\data\UNSW_NB15_training-set.csv" --label-col label --max-rows 20000 --seeds 5 --rounds 20 --lr 1.0 --lr-dp 2.0 --out results_node_sensitivity.csv

:: E5 local-only baseline
python run_local_only.py --data ".\data\UNSW_NB15_training-set.csv" --label-col label --max-rows 20000 --seeds 5 --rounds 20 --lr 1.0 --out results_local_only.csv

:: Centralized baseline at lr 0.2 (subset, then all rows)
python run_centralised_only.py --data ".\data\UNSW_NB15_training-set.csv" --label-col label --max-rows 20000 --seeds 5 --rounds 20 --lr 0.2 --out results_centralised_lr0.2.csv
python run_centralised_only.py --data ".\data\UNSW_NB15_training-set.csv" --label-col label --seeds 5 --rounds 20 --lr 0.2 --out results_centralised_full_lr0.2.csv

:: E6 membership inference
python run_mia.py --data ".\data\UNSW_NB15_training-set.csv" --max-rows 20000 --seeds 5 --rounds 20 --lr 1.0 --lr-dp 2.0 --alphas 100 1.0 0.1 --sigmas 1 2 4 8 --out results_mia.csv
python run_mia.py --data ".\data\UNSW_NB15_training-set.csv" --max-rows 20000 --seeds 5 --rounds 20 --lr 1.0 --lr-dp 2.0 --alphas 100 1.0 0.1 --sigmas 1 2 4 8 --canaries 200 --out results_mia_canary.csv

:: Full-data confirmation (Appendix E)
python run_experiments.py --data ".\data\UNSW_NB15_training-set.csv" --label-col label --seeds 5 --rounds 20 --lr 1.0 --lr-dp 2.0 --alphas 1.0 --sigmas 1.0 2.0 4.0 8.0 --poison-flips 0.0 --out results_full_data.csv

:: Per-category recall (Appendix G)
python replay_categories.py ".\data\UNSW_NB15_training-set.csv"
```

The tuning runs in `tuning/` are the files behind Appendix C (`tune_*` and `tune2_*`/`tune3_*` are the first sweep, `tune4_*` is the three-seed confirmation).

## Reproducibility

E1 to E5 and the tuning runs were run on a Windows laptop with the versions in `requirements.txt`. E6 and the full-data confirmation were run on a 4-core Linux machine (Python 3.13, PyTorch 2.15, pandas 3.0.5, the other versions as above). With the same seeds, results repeat exactly on the same environment. A different operating system or library version can change the last digits, because floating-point operations and random-number streams can differ.

## AI assistance

The scripts were written with an AI assistant (Claude) and reviewed and run by the author. Appendix B of the report describes AI use in full.
