#!/usr/bin/env python3
"""
Supplementary run: centralised (pooled) baseline at its own learning rate.

The pre-stated tuning rule picked lr 0.2 for the centralised arm, but the main
run used lr 1.0 (one shared --lr with FedAvg), and centralised seed 4 became
unstable. This script re-runs ONLY the centralised arm, with the same data
pipeline, split and seeds as run_experiments.py, at the rule-chosen lr, so both
results can be reported. run_experiments.py is NOT modified.

  python .\\run_centralised_only.py --data ".\\data\\UNSW_NB15_training-set.csv" \\
      --label-col label --max-rows 20000 --seeds 5 --rounds 20 --lr 0.2 \\
      --out results_centralised_lr0.2.csv
"""
import argparse

import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from run_experiments import load_data, run_centralised


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--label-col", default="label")
    ap.add_argument("--out", default="results_centralised.csv")
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--local-epochs", type=int, default=1)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=0.2)
    ap.add_argument("--lr-dp", type=float, default=None)  # API parity, unused
    ap.add_argument("--clip", type=float, default=1.0)    # API parity, unused
    ap.add_argument("--delta", type=float, default=1e-5)  # API parity, unused
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--max-rows", type=int, default=None)
    ap.add_argument("--eval-on", choices=["test", "val"], default="test")
    ap.add_argument("--val-frac", type=float, default=0.2)
    args = ap.parse_args()

    X, y = load_data(args.data, args.label_col, args.max_rows)
    print(f"Loaded {len(X)} rows, attack share {y.mean():.3f}")
    rows = []
    for seed in range(args.seeds):
        # identical to run_experiments.main()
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
        res, _ = run_centralised(Xtr_t, ytr_t, Xte_t, yte_t, args, seed)
        row = dict(exp="centralised", seed=seed, alpha=None, sigma=None,
                   flip=0.0, nodes=None, epsilon=None, eval_on=args.eval_on,
                   lr=args.lr, lr_dp=None, rounds=args.rounds, **res)
        rows.append(row)
        print({k: (round(v, 4) if isinstance(v, float) else v)
               for k, v in row.items()})
        pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"Done. Wrote {args.out}")


if __name__ == "__main__":
    main()
