#!/usr/bin/env python3
"""
Membership-inference test for the federated IDS (companion to run_experiments.py).

Threat model: an honest-but-curious coordinator. With no secure aggregation it
sees every node's update. In the final round it holds the global model it sent
(theta_g) and each node's returned model (theta_i). It wants to tell whether a
given flow record (with its label) was in node i's training data.

Attacks (no shadow models; both are standard and cheap):
  loss       : score = -loss(theta_i, x, y)                (Yeom et al., 2018)
  calibrated : score = loss(theta_g, x, y) - loss(theta_i, x, y)
               i.e. how much the node's local step lowered the loss on x,
               using the coordinator's own global model as the reference
               (difficulty calibration, Watson et al., 2022)
  global     : score = -loss(final global model, x, y), members = all training
               records, i.e. what any participant who receives the final
               model could try.
  canary     : (--canaries K) a worst-case audit. 2K held-out test records get
               their labels flipped; K are inserted into node 0's training
               data, K are kept out. The loss, calibrated and global scores
               then try to tell them apart. Mislabeled records are
               the kind a model memorizes, so this measures leakage for the
               most exposed records rather than the average one
               (Jagielski et al., 2020).

Members   : node i's training records.
Non-members: records from the held-out test split, never used in training.
Each per-node evaluation is class-balanced: members and non-members are
subsampled to the same count per class, so the node's label skew cannot be
used as a shortcut.

Metrics: ROC AUC (0.5 = guessing), membership advantage max(TPR - FPR),
and TPR at FPR = 1%.

Uses the same data, split, scaling, partition, model and hyperparameters as
run_experiments.py; the F1 of each run is logged so it can be checked against
results_final.csv.

Example:
  python run_mia.py --data data/UNSW_NB15_training-set.csv --max-rows 20000 \
      --seeds 5 --rounds 20 --lr 1.0 --lr-dp 2.0 --alphas 1.0 \
      --sigmas 1 2 4 8 --out results_mia.csv
  python run_mia.py ... --canaries 100 --out results_mia_canary.csv
"""
import argparse

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from run_experiments import (Client, dirichlet_partition, evaluate, load_data,
                             make_model)


def losses(model, X, y):
    model.eval()
    with torch.no_grad():
        return F.cross_entropy(model(X), y, reduction="none").numpy()


def model_from(sd, d):
    m = make_model(d)
    m.load_state_dict(sd)
    return m


def attack_metrics(score_in, score_out):
    s = np.concatenate([score_in, score_out])
    lab = np.concatenate([np.ones(len(score_in)), np.zeros(len(score_out))])
    fpr, tpr, _ = roc_curve(lab, s)
    return dict(auc=float(roc_auc_score(lab, s)),
                advantage=float(np.max(tpr - fpr)),
                tpr_at_1fpr=float(np.interp(0.01, fpr, tpr)))


def balanced_sets(y_mem, y_non, rng):
    """Indices into members / non-members with equal counts per class."""
    im, io = [], []
    for c in (0, 1):
        a = np.where(y_mem == c)[0]
        b = np.where(y_non == c)[0]
        k = min(len(a), len(b))
        if k == 0:
            continue
        im.append(rng.choice(a, k, replace=False))
        io.append(rng.choice(b, k, replace=False))
    return np.concatenate(im), np.concatenate(io)


def run_federated_mia(parts, Xtr, ytr, Xte, yte, args, sigma, seed, canary=None):
    """Same loop as run_experiments.run_federated, keeping the last round."""
    torch.manual_seed(seed)
    d = Xtr.shape[1]
    clients = []
    for i, idx in enumerate(parts):
        Xi, yi = Xtr[idx], ytr[idx].clone()
        if canary is not None and i == 0:
            Xi = torch.cat([Xi, canary[0]])
            yi = torch.cat([yi, canary[1]])
        clients.append(Client(Xi, yi, d, args, sigma))
    gsd = {k: v.clone() for k, v in make_model(d).state_dict().items()}
    for _ in range(args.rounds):
        g_prev = {k: v.clone() for k, v in gsd.items()}
        states, ns = [], []
        for c in clients:
            c.set_weights(gsd)
            c.fit(args.local_epochs)
            states.append(c.get_weights())
            ns.append(c.n)
        w = [n / sum(ns) for n in ns]
        gsd = {k: sum(float(w[i]) * states[i][k] for i in range(len(states)))
               for k in gsd}
    gmodel = model_from(gsd, d)
    eps = max(c.epsilon(args.delta) for c in clients) if sigma is not None else None

    rng = np.random.RandomState(1000 + seed)
    yte_np = yte.numpy()
    ref = model_from(g_prev, d)
    l_ref_te = losses(ref, Xte, yte)
    per_node = []
    for i, idx in enumerate(parts):
        local = model_from(states[i], d)
        l_loc_tr = losses(local, Xtr[idx], ytr[idx])
        l_ref_tr = losses(ref, Xtr[idx], ytr[idx])
        l_loc_te = losses(local, Xte, yte)
        im, io = balanced_sets(ytr[idx].numpy(), yte_np, rng)
        a = attack_metrics(-l_loc_tr[im], -l_loc_te[io])
        b = attack_metrics((l_ref_tr - l_loc_tr)[im], (l_ref_te - l_loc_te)[io])
        per_node.append(dict(node=i, n_eval=len(im), loss_auc=a["auc"],
                             loss_adv=a["advantage"], loss_tpr1=a["tpr_at_1fpr"],
                             cal_auc=b["auc"], cal_adv=b["advantage"],
                             cal_tpr1=b["tpr_at_1fpr"]))
    if canary is not None:
        local0 = model_from(states[0], d)
        out = {}
        for name, a, b in [
                ("loss", -losses(local0, *canary[:2]), -losses(local0, *canary[2:])),
                ("cal", losses(ref, *canary[:2]) - losses(local0, *canary[:2]),
                        losses(ref, *canary[2:]) - losses(local0, *canary[2:])),
                ("glob", -losses(gmodel, *canary[:2]), -losses(gmodel, *canary[2:]))]:
            m = attack_metrics(a, b)
            out.update({f"canary_{name}_auc": m["auc"],
                        f"canary_{name}_adv": m["advantage"],
                        f"canary_{name}_tpr1": m["tpr_at_1fpr"]})
        return evaluate(gmodel, Xte, yte), eps, out, None
    # Final global model, all training records vs test records.
    im, io = balanced_sets(ytr.numpy(), yte_np, rng)
    g = attack_metrics(-losses(gmodel, Xtr, ytr)[im], -losses(gmodel, Xte, yte)[io])
    return evaluate(gmodel, Xte, yte), eps, per_node, g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--label-col", default="label")
    ap.add_argument("--out", default="results_mia.csv")
    ap.add_argument("--nodes", type=int, default=5)
    ap.add_argument("--alphas", type=float, nargs="+", default=[1.0])
    ap.add_argument("--sigmas", type=float, nargs="+", default=[1.0, 2.0, 4.0, 8.0])
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--local-epochs", type=int, default=1)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1.0)
    ap.add_argument("--lr-dp", type=float, default=2.0)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--delta", type=float, default=1e-5)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--max-rows", type=int, default=20000)
    ap.add_argument("--canaries", type=int, default=0,
                    help="run the canary audit with K inserted records instead")
    args = ap.parse_args()

    X, y = load_data(args.data, args.label_col, args.max_rows)
    print(f"Loaded {len(X)} rows, {X.shape[1]} features")
    rows = []
    for seed in range(args.seeds):
        Xtr, Xte, ytr, yte = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=seed)
        sc = StandardScaler().fit(Xtr)
        Xtr_t = torch.tensor(sc.transform(Xtr), dtype=torch.float32)
        Xte_t = torch.tensor(sc.transform(Xte), dtype=torch.float32)
        ytr_t = torch.tensor(ytr, dtype=torch.long)
        yte_t = torch.tensor(yte, dtype=torch.long)
        if args.canaries:
            k = args.canaries
            rng = np.random.RandomState(2000 + seed)
            pick = rng.choice(len(yte_t), 2 * k, replace=False)
            keep = np.setdiff1d(np.arange(len(yte_t)), pick)
            cX, cy = Xte_t[pick], 1 - yte_t[pick]          # flipped labels
            canary = (cX[:k], cy[:k], cX[k:], cy[k:])
            Xev, yev = Xte_t[keep], yte_t[keep]            # canaries not scored for F1
            for alpha in args.alphas:
                parts = dirichlet_partition(ytr, args.nodes, alpha,
                                            np.random.RandomState(seed))
                for sigma in [None] + args.sigmas:
                    res, eps, m, _ = run_federated_mia(
                        parts, Xtr_t, ytr_t, Xev, yev, args, sigma, seed, canary)
                    rows.append(dict(seed=seed, alpha=alpha, sigma=sigma,
                                     epsilon=eps, f1=res["f1"], canaries=k, **m))
                    print(f"seed={seed} alpha={alpha} sigma={sigma} eps={eps} "
                          f"f1={res['f1']:.4f} " + " ".join(
                              f"{n}={v:.4f}" for n, v in m.items() if n.endswith("auc")),
                          flush=True)
                    pd.DataFrame(rows).to_csv(args.out, index=False)
            continue
        for alpha in args.alphas:
            parts = dirichlet_partition(ytr, args.nodes, alpha,
                                        np.random.RandomState(seed))
            for sigma in [None] + args.sigmas:
                res, eps, per_node, g = run_federated_mia(
                    parts, Xtr_t, ytr_t, Xte_t, yte_t, args, sigma, seed)
                for pn in per_node:
                    rows.append(dict(seed=seed, alpha=alpha, sigma=sigma,
                                     epsilon=eps, f1=res["f1"],
                                     glob_auc=g["auc"], glob_adv=g["advantage"],
                                     glob_tpr1=g["tpr_at_1fpr"], **pn))
                df = pd.DataFrame(rows)
                cur = df[(df.seed == seed) & (df.alpha == alpha) &
                         (df.sigma.isna() if sigma is None else df.sigma == sigma)]
                print(f"seed={seed} alpha={alpha} sigma={sigma} eps={eps} "
                      f"f1={res['f1']:.4f} loss_auc={cur.loss_auc.mean():.4f} "
                      f"cal_auc={cur.cal_auc.mean():.4f} glob_auc={g['auc']:.4f}",
                      flush=True)
                df.to_csv(args.out, index=False)
    print(f"Done. Wrote {args.out}")


if __name__ == "__main__":
    main()
