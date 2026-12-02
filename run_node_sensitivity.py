#!/usr/bin/env python3
"""
Supplementary run: sensitivity to the number of nodes.

Repeats FedAvg and FedAvg+DP at a fixed label skew (default alpha = 1.0) with
3, 6 and 10 nodes, using the frozen learning rates (--lr 1.0 / --lr-dp 2.0).
Same data pipeline, test split, seeds and Dirichlet partitioning as
run_experiments.py (which is NOT modified).

Learning rates were tuned at 5 nodes and are reused here; this is a limitation
to state in the report. Epsilon changes with node count because smaller or
larger nodes change each node's DP sampling rate.

  python .\\run_node_sensitivity.py --data ".\\data\\UNSW_NB15_training-set.csv" \\
      --label-col label --max-rows 20000 --seeds 5 --rounds 20 \\
      --lr 1.0 --lr-dp 2.0 --out results_node_sensitivity.csv
"""
import argparse

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from run_experiments import dirichlet_partition, load_data, run_federated


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--label-col", default="label")
    ap.add_argument("--out", default="results_node_sensitivity.csv")
    ap.add_argument("--node-counts", type=int, nargs="+", default=[3, 6, 10])
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--sigmas", type=float, nargs="+", default=[1.0, 4.0])
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--local-epochs", type=int, default=1)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1.0)
    ap.add_argument("--lr-dp", type=float, default=2.0)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--delta", type=float, default=1e-5)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--max-rows", type=int, default=None)
    ap.add_argument("--eval-on", choices=["test", "val"], default="test")
    ap.add_argument("--val-frac", type=float, default=0.2)
    args = ap.parse_args()

    X, y = load_data(args.data, args.label_col, args.max_rows)
    print(f"Loaded {len(X)} rows, attack share {y.mean():.3f}")
    rows = []

    def log(exp, seed, nodes, sigma, res, eps):
        row = dict(exp=exp, seed=seed, alpha=args.alpha, sigma=sigma, flip=0.0,
                   nodes=nodes, epsilon=eps, eval_on=args.eval_on, lr=args.lr,
                   lr_dp=args.lr_dp, rounds=args.rounds, **res)
        rows.append(row)
        print({k: (round(v, 4) if isinstance(v, float) else v)
               for k, v in row.items()})
        pd.DataFrame(rows).to_csv(args.out, index=False)

    for seed in range(args.seeds):
        Xtr, Xte, ytr, yte = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=seed)
        if args.eval_on == "val":
            Xtr, Xte, ytr, yte = train_test_split(
                Xtr, ytr, test_size=args.val_frac, stratify=ytr,
                random_state=seed)
        sc = StandardScaler().fit(Xtr)
        Xtr_t = torch.tensor(sc.transform(Xtr), dtype=torch.float32)
        Xte_t = torch.tensor(sc.transform(Xte), dtype=torch.float32)
        ytr_t = torch.tensor(ytr, dtype=torch.long)
        yte_t = torch.tensor(yte, dtype=torch.long)
        for k in args.node_counts:
            rng = np.random.RandomState(seed)
            parts = dirichlet_partition(ytr, k, args.alpha, rng)
            res, eps = run_federated(parts, Xtr_t, ytr_t, Xte_t, yte_t, args,
                                     None, set(), 0.0, seed)
            log("fedavg", seed, k, None, res, eps)
            for sg in args.sigmas:
                res, eps = run_federated(parts, Xtr_t, ytr_t, Xte_t, yte_t,
                                         args, sg, set(), 0.0, seed)
                log("fedavg_dp", seed, k, sg, res, eps)
    print(f"Done. Wrote {args.out}")


if __name__ == "__main__":
    main()
