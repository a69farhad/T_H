# -*- coding: utf-8 -*-
"""
Mine Safety IoT — End‑to‑End Simulation (Data → ML → Alerts)

Usage:
    pip install numpy matplotlib pandas
    python mine_safety_sim.py --minutes 240 --seed 1 --train_frac 0.6 --lr 0.05 --epochs 300 --thr 0.5 --l2 1e-3

Outputs (saved next to the script when run):
  - mine_data.csv
  - fig_sensors_and_alerts.png
  - fig_roc.png
  - fig_loss.png
"""
import numpy as np
import matplotlib.pyplot as plt
import argparse
import os
import pandas as pd
from dataclasses import dataclass

# --------- math helpers ----------
def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))

def cross_entropy(y, p, eps=1e-12):
    p = np.clip(p, eps, 1.0 - eps)
    return -np.mean(y*np.log(p) + (1-y)*np.log(1-p))

def binary_metrics(y_true, y_pred, y_score):
    """Return acc, prec, rec, f1, auc, (fpr, tpr)"""
    eps = 1e-12
    acc = np.mean(y_true == y_pred)
    tp = np.sum((y_true==1) & (y_pred==1))
    fp = np.sum((y_true==0) & (y_pred==1))
    fn = np.sum((y_true==1) & (y_pred==0))
    prec = tp / (tp + fp + eps)
    rec  = tp / (tp + fn + eps)
    f1   = 2*prec*rec / (prec + rec + eps)

    # ROC AUC (trapezoid)
    order = np.argsort(y_score)[::-1]
    y_true_sorted = y_true[order]
    y_score_sorted = y_score[order]
    P = np.sum(y_true==1); N = np.sum(y_true==0)
    tps = np.cumsum(y_true_sorted==1)
    fps = np.cumsum(y_true_sorted==0)
    tpr = tps / (P + 1e-12)
    fpr = fps / (N + 1e-12)
    auc = np.trapz(tpr, fpr)
    return acc, prec, rec, f1, auc, (fpr, tpr)

# --------- data sim ----------
@dataclass
class SimConfig:
    minutes: int = 240
    seed: int = 0
    dt: float = 1.0  # minutes
    # baselines
    base_ch4: float = 0.6
    base_co: float  = 15.0
    base_temp: float = 25.0
    base_vib: float  = 0.5
    # noise stds
    noise_ch4: float = 0.03
    noise_co: float  = 1.5
    noise_temp: float= 0.2
    noise_vib: float = 0.05
    # hazards
    num_events: int = 4
    event_len_mean: int = 25
    event_len_std: int  = 8

def simulate_data(cfg: SimConfig):
    rng = np.random.default_rng(cfg.seed)
    T = cfg.minutes
    t = np.arange(T)

    # random walks
    ch4 = cfg.base_ch4 + np.cumsum(rng.normal(0, cfg.noise_ch4, T))
    co  = cfg.base_co  + np.cumsum(rng.normal(0, cfg.noise_co,  T))
    temp= cfg.base_temp+ np.cumsum(rng.normal(0, cfg.noise_temp,T))
    vib = cfg.base_vib + np.cumsum(rng.normal(0, cfg.noise_vib, T))

    # hazard windows
    hazard = np.zeros(T, dtype=int)
    for _ in range(cfg.num_events):
        start = rng.integers(10, max(11, T-40))
        length = max(8, int(rng.normal(cfg.event_len_mean, cfg.event_len_std)))
        end = min(T, start+length)
        idx = np.arange(start, end)
        ch4[idx] += np.linspace(0.05, 0.25, len(idx)) + rng.normal(0, cfg.noise_ch4*2, len(idx))
        co[idx]  += np.linspace(5, 30, len(idx)) + rng.normal(0, cfg.noise_co*2, len(idx))
        temp[idx]+= np.linspace(0.5, 1.8, len(idx)) + rng.normal(0, cfg.noise_temp*2, len(idx))
        vib[idx] += np.linspace(0.1, 0.4, len(idx)) + rng.normal(0, cfg.noise_vib*2, len(idx))
        hazard[idx] = 1

    X_raw = np.vstack([ch4, co, temp, vib]).T
    mu = X_raw.mean(axis=0); std = X_raw.std(axis=0) + 1e-9
    Xz = (X_raw - mu) / std
    # slopes (first differences, normalized)
    slopes = np.zeros_like(X_raw)
    slopes[1:] = X_raw[1:] - X_raw[:-1]
    slopes /= (std + 1e-9)
    X = np.hstack([Xz, slopes])  # 8 features

    return t, X_raw, X, hazard

# --------- logistic regression (GD) ----------
class LogisticGD:
    def __init__(self, dim, lr=0.05, l2=0.0):
        self.w = np.zeros((dim, 1))
        self.b = 0.0
        self.lr = lr
        self.l2 = l2
        self.loss_history = []

    def fit(self, X, y, epochs=200, verbose=False):
        m, d = X.shape
        y = y.reshape(-1,1)
        for ep in range(epochs):
            z = X @ self.w + self.b
            p = sigmoid(z)
            loss = cross_entropy(y, p) + 0.5*self.l2*np.sum(self.w**2)
            self.loss_history.append(loss)
            dz = (p - y) / m
            dw = X.T @ dz + self.l2 * self.w
            db = np.sum(dz)
            self.w -= self.lr * dw
            self.b -= self.lr * db
            if verbose and (ep+1)%50 == 0:
                print(f"epoch {ep+1}/{epochs} | loss={loss:.4f}")
        return self

    def predict_proba(self, X):
        return sigmoid(X @ self.w + self.b).ravel()

    def predict(self, X, thr=0.5):
        return (self.predict_proba(X) >= thr).astype(int)

# --------- run pipeline ----------
def run(minutes=240, seed=1, train_frac=0.6, lr=0.05, epochs=300, thr=0.5, l2=1e-3, out_dir="."):
    os.makedirs(out_dir, exist_ok=True)
    t, X_raw, X, y = simulate_data(SimConfig(minutes=minutes, seed=seed))
    T = len(t); cut = int(train_frac*T)
    Xtr, Xte = X[:cut], X[cut:]
    ytr, yte = y[:cut], y[cut:]
    ttr, tte = t[:cut], t[cut:]

    clf = LogisticGD(dim=X.shape[1], lr=lr, l2=l2)
    clf.fit(Xtr, ytr, epochs=epochs, verbose=False)

    p_tr = clf.predict_proba(Xtr)
    p_te = clf.predict_proba(Xte)
    yhat_te = (p_te >= thr).astype(int)
    acc, prec, rec, f1, auc, (fpr, tpr) = binary_metrics(yte, yhat_te, p_te)

    # save CSV
    df = pd.DataFrame({
        "t": t,
        "CH4": X_raw[:,0],
        "CO": X_raw[:,1],
        "Temp": X_raw[:,2],
        "Vib": X_raw[:,3],
        "hazard": y,
        "score": np.r_[p_tr, p_te]
    })
    df.to_csv(os.path.join(out_dir, "mine_data.csv"), index=False)

    # plot sensors + hazards + predicted alerts
    fig, axs = plt.subplots(4, 1, figsize=(12,8), sharex=True)
    labels = ["CH4 (%)", "CO (ppm)", "Temp (°C)", "Vibration (g)"]
    for i in range(4):
        axs[i].plot(t, X_raw[:,i], linewidth=1.0)
        axs[i].set_ylabel(labels[i])
        axs[i].fill_between(t, axs[i].get_ylim()[0], axs[i].get_ylim()[1],
                            where=(y==1), alpha=0.08)
        alerts = (p_te >= thr).astype(int)
        axs[i].scatter(tte[alerts==1],
                       X_raw[cut:,:][alerts==1, i],
                       s=10, marker='x')
    axs[-1].set_xlabel("time (min)")
    axs[0].set_title("Sensors over time — shaded=hazard, X=test alerts")
    fig.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig_sensors_and_alerts.png"), dpi=140)
    plt.close()

    # ROC
    plt.figure(figsize=(5.5,5))
    plt.plot([0,1],[0,1],'--')
    plt.plot(fpr, tpr, linewidth=2)
    plt.xlabel("FPR"); plt.ylabel("TPR")
    plt.title(f"ROC (test) — AUC={auc:.3f}")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig_roc.png"), dpi=140)
    plt.close()

    # loss
    plt.figure(figsize=(6,3.5))
    plt.plot(clf.loss_history)
    plt.xlabel("epoch"); plt.ylabel("loss")
    plt.title("Training loss (logistic GD)")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig_loss.png"), dpi=140)
    plt.close()

    print(f"Metrics (test): acc={acc:.3f}, prec={prec:.3f}, rec={rec:.3f}, f1={f1:.3f}, auc={auc:.3f}")

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=int, default=240)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--train_frac", type=float, default=0.6)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--l2", type=float, default=1e-3)
    ap.add_argument("--out_dir", type=str, default=".")
    return ap.parse_args()

if __name__ == "__main__":
    args = parse_args()
    run(minutes=args.minutes, seed=args.seed, train_frac=args.train_frac,
        lr=args.lr, epochs=args.epochs, thr=args.thr, l2=args.l2, out_dir=args.out_dir)
