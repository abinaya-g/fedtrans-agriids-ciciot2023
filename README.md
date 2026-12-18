# Federated feature-token Transformers and a simulated MAPPO mitigation controller on CICIoT2023

Experiment script for the repeated-run analyses of the study: multi-seed centralised and federated
comparison, tabular architecture comparison, Dirichlet and FedProx sensitivity, client dropout,
stragglers and update compression, eight-category imbalance handling, duplicate audit, CPU inference
benchmark and the stand-alone MAPPO simulator.

## Data
CICIoT2023 (Canadian Institute for Cybersecurity), Kaggle mirror
[himadri07/ciciot2023](https://www.kaggle.com/datasets/himadri07/ciciot2023). The data are not redistributed here.
The script samples at most 5,000 rows per fine-grained label and file (seed 42).

## Requirements
`pip install -r requirements.txt` (the reported runs used Python 3.13 and PyTorch 2.11, CPU).

## Usage
```
python fedtrans_revision.py --data <folder containing CICIOT23> --suites <suite> --seedlist 42 --out results
```
| Analysis | Arguments |
|---|---|
| Centralised vs FedAvg, full training size | `--suites full --seedlist 42,43,44,45,46` |
| Architecture comparison, 25% training subsample | `--suites core --frac 0.25 --seedlist 42,43,44,45,46,47` |
| Classical baselines | `--suites classic --seeds 10` (add `--frac 0.25` for the architecture comparison) |
| FedProx, alpha sweep, dropout, stragglers, compression | `--suites fedx --seedlist 42 --cfgs fedprox,a0.1,a1,a10,drop20,drop40,strag,strag_prox,fp16,int8,topk0.1` |
| Eight-category imbalance handling | `--suites eight --seedlist 42 --cfgs ce,focal,sqrt_sampling,hgb` |
| Duplicate audit and grouped split | `--suites dedup --seedlist 42` |
| CPU throughput and memory | `--suites bench --threads 2` |
| MAPPO simulator and reference policies | `--suites mappo` |

The single-run results of the primary experiment (344,711-row sample) come from an earlier session; this script
rebuilds the sample with the same rule, which gives 345,284 rows, so its values differ slightly from that run.
