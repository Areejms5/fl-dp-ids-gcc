#!/usr/bin/env python3
"""
Federated intrusion detection under privacy and robustness constraints.
Companion code for the CS 6727 practicum report.

Experiments (all on public data, simulated nodes):
  centralised : pooled training, no DP (upper-bound baseline)
  fedavg      : FedAvg, no DP
  fedavg_dp   : FedAvg, each node trains with DP-SGD (Opacus, RDP accountant)
  poison_*    : same as above, but node 0 flips a fraction of its labels

Install:   pip install torch opacus scikit-learn pandas numpy
Example:   python run_experiments.py --data UNSW_NB15_training-set.csv \
               --label-col label --out results.csv

STATUS: written without being executed (the authoring environment had no
PyTorch/Opacus). Smoke-test with --max-rows 20000 --seeds 1 --rounds 3 first.

Privacy semantics: each node gets example-level (epsilon, delta)-DP for the
sequence of model updates it releases, composed over all rounds by the RDP
accountant. This is NOT client-level DP and does NOT defend against poisoning.
"""
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

# Columns that identify flows or leak the label; dropped if present.
DROP_COLS = ["attack_cat", "id", "Flow ID", "Timestamp", "Source IP",
             "Destination IP", "Src IP", "Dst IP"]


# ----------------------------------------------------------------- data
def load_data(path, label_col, max_rows=None, seed=0):
    df = pd.read_csv(path, low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    label_col = label_col.strip()
    if max_rows and len(df) > max_rows:
        df = df.sample(max_rows, random_state=seed).reset_index(drop=True)
    lab = df[label_col]
    if lab.dtype == object:  # CIC-IDS2017 style: "BENIGN" / attack names
        y = (lab.astype(str).str.strip().str.upper() != "BENIGN").astype(int).values
    else:                    # UNSW-NB15 style: 0 / 1
        y = (lab.values != 0).astype(int)
    X = df.drop(columns=[label_col] + [c for c in DROP_COLS if c in df.columns])
    X = pd.get_dummies(X, dtype=float)
    X = X.replace([np.inf, -np.inf], np.nan)
    keep = X.notna().all(axis=1).values
    return X.values[keep].astype(np.float32), y[keep]


def dirichlet_partition(y, k, alpha, rng, min_size=100, max_tries=200):
    """Label-skew partition: per class, split across k nodes ~ Dirichlet(alpha)."""
    for _ in range(max_tries):
        idx = [[] for _ in range(k)]
        for c in np.unique(y):
            ids = np.where(y == c)[0]
            rng.shuffle(ids)
            p = rng.dirichlet(alpha * np.ones(k))
            cuts = (np.cumsum(p) * len(ids)).astype(int)[:-1]
            for i, part in enumerate(np.split(ids, cuts)):
                idx[i].extend(part.tolist())
        if min(len(i) for i in idx) >= min_size:
            return [np.array(i) for i in idx]
    raise RuntimeError(f"Could not build a partition with min_size={min_size} "
                       f"for alpha={alpha}; use a larger alpha or smaller min_size.")


# ---------------------------------------------------------------- model
def make_model(d):
    return nn.Sequential(nn.Linear(d, 64), nn.ReLU(),
                         nn.Linear(64, 32), nn.ReLU(),
                         nn.Linear(32, 2))


def evaluate(model, X, y):
    model.eval()
    with torch.no_grad():
        pred = model(X).argmax(1).numpy()
    yt = y.numpy()
    p, r, f1, _ = precision_recall_fscore_support(
        yt, pred, average="binary", pos_label=1, zero_division=0)
    tn, fp, fn, tp = confusion_matrix(yt, pred, labels=[0, 1]).ravel()
    return dict(acc=float((pred == yt).mean()), precision=float(p),
                recall=float(r), f1=float(f1), fpr=float(fp / max(fp + tn, 1)))


class Client:
    def __init__(self, X, y, d, args, sigma):
        self.n = len(X)
        self.dp = sigma is not None
        self.model = make_model(d)
        lr = args.lr_dp if (sigma is not None and args.lr_dp is not None) else args.lr
        self.opt = torch.optim.SGD(self.model.parameters(), lr=lr)
        self.dl = DataLoader(TensorDataset(X, y),
                             batch_size=min(args.batch, self.n), shuffle=True)
        if self.dp:
            from opacus import PrivacyEngine  # imported lazily
            self.pe = PrivacyEngine(accountant="rdp")
            # Poisson sampling is Opacus' default and is required by the accountant.
            self.model, self.opt, self.dl = self.pe.make_private(
                module=self.model, optimizer=self.opt, data_loader=self.dl,
                noise_multiplier=sigma, max_grad_norm=args.clip)

    def _inner(self):
        return self.model._module if self.dp else self.model

    def set_weights(self, sd):
        self._inner().load_state_dict(sd)

    def get_weights(self):
        return {k: v.detach().clone() for k, v in self._inner().state_dict().items()}

    def fit(self, epochs):
        self.model.train()
        for _ in range(epochs):
            for xb, yb in self.dl:
                self.opt.zero_grad()
                F.cross_entropy(self.model(xb), yb).backward()
                self.opt.step()

    def epsilon(self, delta):
        return float(self.pe.get_epsilon(delta)) if self.dp else None


# ---------------------------------------------------------- experiments
def run_centralised(Xtr, ytr, Xte, yte, args, seed):
    torch.manual_seed(seed)
    c = Client(Xtr, ytr, Xtr.shape[1], args, sigma=None)
    c.fit(args.rounds * args.local_epochs)
    return evaluate(c.model, Xte, yte), None


def run_federated(parts, Xtr, ytr, Xte, yte, args, sigma, malicious, flip, seed):
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    d = Xtr.shape[1]
    clients = []
    for i, idx in enumerate(parts):
        yi = ytr[idx].clone()
        if i in malicious and flip > 0:  # label-flipping attacker
            m = torch.from_numpy(rng.rand(len(yi)) < flip)
            yi[m] = 1 - yi[m]
        clients.append(Client(Xtr[idx], yi, d, args, sigma))
    gmodel = make_model(d)
    gsd = {k: v.clone() for k, v in gmodel.state_dict().items()}
    for _ in range(args.rounds):
        states, ns = [], []
        for c in clients:
            c.set_weights(gsd)
            c.fit(args.local_epochs)
            states.append(c.get_weights())
            ns.append(c.n)
        w = [n / sum(ns) for n in ns]
        gsd = {k: sum(float(w[i]) * states[i][k] for i in range(len(states)))
               for k in gsd}
    gmodel.load_state_dict(gsd)
    eps = None
    if sigma is not None:
        eps = max(c.epsilon(args.delta) for c in clients)
    return evaluate(gmodel, Xte, yte), eps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--label-col", default="label")
    ap.add_argument("--out", default="results.csv")
    ap.add_argument("--nodes", type=int, default=5)
    ap.add_argument("--alphas", type=float, nargs="+", default=[100.0, 1.0, 0.1])
    ap.add_argument("--sigmas", type=float, nargs="+", default=[0.5, 1.0, 2.0])
    ap.add_argument("--poison-flips", type=float, nargs="+", default=[0.5, 1.0])
    ap.add_argument("--poison-alpha", type=float, default=1.0)
    ap.add_argument("--poison-sigma", type=float, default=1.0)
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--local-epochs", type=int, default=1)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--lr-dp", type=float, default=None,
                    help="learning rate for DP-SGD arms (default: same as --lr)")
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--delta", type=float, default=1e-5)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--max-rows", type=int, default=None)
    ap.add_argument("--eval-on", choices=["test", "val"], default="test",
                    help="'val' carves a validation set out of the TRAINING "
                         "portion and evaluates on it; the test set is never "
                         "touched. Use 'val' for all tuning, 'test' only for "
                         "the final runs.")
    ap.add_argument("--val-frac", type=float, default=0.2)
    args = ap.parse_args()

    X, y = load_data(args.data, args.label_col, args.max_rows)
    print(f"Loaded {len(X)} rows, {X.shape[1]} features, "
          f"attack share {y.mean():.3f}")
    rows = []

    def log(exp, seed, alpha, sigma, flip, res, eps, **extra):
        row = dict(exp=exp, seed=seed, alpha=alpha, sigma=sigma, flip=flip,
                   nodes=args.nodes, epsilon=eps, eval_on=args.eval_on,
                   lr=args.lr, lr_dp=args.lr_dp, rounds=args.rounds,
                   **extra, **res)
        rows.append(row)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})
        pd.DataFrame(rows).to_csv(args.out, index=False)

    for seed in range(args.seeds):
        # Global held-out test set is split off BEFORE partitioning/scaling.
        Xtr, Xte, ytr, yte = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=seed)
        if args.eval_on == "val":
            # Tuning mode: the test split above is discarded unused; metrics
            # come from a validation set carved out of the training portion.
            Xtr, Xte, ytr, yte = train_test_split(
                Xtr, ytr, test_size=args.val_frac, stratify=ytr,
                random_state=seed)
        sc = StandardScaler().fit(Xtr)  # fit on training data only
        Xtr_t = torch.tensor(sc.transform(Xtr), dtype=torch.float32)
        Xte_t = torch.tensor(sc.transform(Xte), dtype=torch.float32)
        ytr_t = torch.tensor(ytr, dtype=torch.long)
        yte_t = torch.tensor(yte, dtype=torch.long)

        res, eps = run_centralised(Xtr_t, ytr_t, Xte_t, yte_t, args, seed)
        log("centralised", seed, None, None, 0.0, res, eps)

        for alpha in args.alphas:
            rng = np.random.RandomState(seed)
            parts = dirichlet_partition(ytr, args.nodes, alpha, rng)
            if args.delta >= 1.0 / min(len(p) for p in parts):
                warnings.warn("delta >= 1/min node size; choose a smaller --delta")
            res, eps = run_federated(parts, Xtr_t, ytr_t, Xte_t, yte_t, args,
                                     None, set(), 0.0, seed)
            log("fedavg", seed, alpha, None, 0.0, res, eps)
            for sigma in args.sigmas:
                res, eps = run_federated(parts, Xtr_t, ytr_t, Xte_t, yte_t, args,
                                         sigma, set(), 0.0, seed)
                log("fedavg_dp", seed, alpha, sigma, 0.0, res, eps)

        # Poisoning: node 0 flips a fraction of its local labels.
        rng = np.random.RandomState(seed)
        parts = dirichlet_partition(ytr, args.nodes, args.poison_alpha, rng)
        # Share of training data held by the attacker; FedAvg weights by size,
        # so this strongly affects how much damage node 0 can do.
        n0 = len(parts[0]) / len(ytr)
        for flip in args.poison_flips:
            res, eps = run_federated(parts, Xtr_t, ytr_t, Xte_t, yte_t, args,
                                     None, {0}, flip, seed)
            log("poison_fedavg", seed, args.poison_alpha, None, flip, res, eps,
                node0_frac=n0)
            res, eps = run_federated(parts, Xtr_t, ytr_t, Xte_t, yte_t, args,
                                     args.poison_sigma, {0}, flip, seed)
            log("poison_fedavg_dp", seed, args.poison_alpha, args.poison_sigma,
                flip, res, eps, node0_frac=n0)

    print(f"Done. Wrote {args.out}")


if __name__ == "__main__":
    main()
