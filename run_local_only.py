#!/usr/bin/env python3
"""
Local-only baseline (H4) for the CS 6727 practicum.

Each simulated node trains ALONE on its own partition (no sharing at all) and
is evaluated on the SAME global held-out test set used for the federated arms.
This is the "no cooperation" reference that FedAvg / FedAvg+DP should beat.

It imports helpers from run_experiments.py (keep both files in the same
folder) and reproduces its data pipeline exactly: same subset, same stratified
test split, same scaler, same Dirichlet partitions per (seed, alpha), so the
comparison with results_final.csv is paired by seed and alpha.
run_experiments.py is NOT modified.

Compute budget: rounds * local_epochs epochs per node (default 20), same
optimiser, batch size and --lr as the non-private arms. No separate tuning.

Run (same data settings as the main run; use the frozen values):
  python .\\run_local_only.py --data ".\\data\\UNSW_NB15_training-set.csv" \\
      --label-col label --max-rows 20000 --seeds 5 --rounds 20 --lr 1.0 \\
      --out results_local_only.csv
For a tuning-style dry run on validation data add: --eval-on val
"""
import argparse

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from run_experiments import (Client, dirichlet_partition, evaluate, load_data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--label-col", default="label")
    ap.add_argument("--out", default="results_local_only.csv")
    ap.add_argument("--nodes", type=int, default=5)
    ap.add_argument("--alphas", type=float, nargs="+", default=[100.0, 1.0, 0.1])
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--local-epochs", type=int, default=1)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--clip", type=float, default=1.0)   # unused, API parity
    ap.add_argument("--delta", type=float, default=1e-5)  # unused, API parity
    ap.add_argument("--lr-dp", type=float, default=None)  # unused, API parity
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--max-rows", type=int, default=None)
    ap.add_argument("--eval-on", choices=["test", "val"], default="test")
    ap.add_argument("--val-frac", type=float, default=0.2)
    args = ap.parse_args()

    X, y = load_data(args.data, args.label_col, args.max_rows)
    print(f"Loaded {len(X)} rows, {X.shape[1]} features, "
          f"attack share {y.mean():.3f}")
    epochs = args.rounds * args.local_epochs
    rows = []

    for seed in range(args.seeds):
        # --- identical to run_experiments.main() ---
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
        # -------------------------------------------
        for alpha in args.alphas:
            rng = np.random.RandomState(seed)
            parts = dirichlet_partition(ytr, args.nodes, alpha, rng)
            for i, idx in enumerate(parts):
                torch.manual_seed(seed * 1000 + i)
                c = Client(Xtr_t[idx], ytr_t[idx], Xtr_t.shape[1], args, None)
                c.fit(epochs)
                res = evaluate(c.model, Xte_t, yte_t)
                row = dict(exp="local_only", seed=seed, alpha=alpha,
                           sigma=None, flip=0.0, nodes=args.nodes,
                           epsilon=None, eval_on=args.eval_on, lr=args.lr,
                           lr_dp=None, rounds=args.rounds, node=i,
                           n_local=len(idx),
                           local_attack_share=float(ytr[idx].mean()), **res)
                rows.append(row)
                print({k: (round(v, 4) if isinstance(v, float) else v)
                       for k, v in row.items()})
                pd.DataFrame(rows).to_csv(args.out, index=False)

    print(f"Done. Wrote {args.out}")


if __name__ == "__main__":
    main()
