"""LVEF inference utilities."""
import os
import subprocess
import numpy as np
import pandas as pd




# ----------------------------- ridge utils ---------------------------------


def ridge_predict(X, coef):
    return np.hstack([X, np.ones((len(X), 1))]) @ coef










# ----------------------- CAMUS-augmented OOF + val -------------------------


# ----------------------- signal alignment helpers --------------------------
def _key(pid, tp):
    return np.array([f'{a}|{b}' for a, b in zip(pid, tp)])


def _align(geom, col_pid, col_tp, col_val, keys):
    idx = {f'{a}|{b}': i for i, (a, b) in enumerate(zip(geom[col_pid], geom[col_tp]))}
    return np.array([geom[col_val][idx[x]] if x in idx else np.nan for x in keys])




# ------------------------- PSA (sibling anchor) ----------------------------
def _tp_dist(a, b):
    return abs(int(a[1:]) - int(b[1:]))


def _time_anchor(pat_tp, sib_tps, sib_preds, mode):
    if len(sib_tps) == 0:
        return np.nan
    if mode == 'mean':
        w = np.ones(len(sib_tps))
    elif mode == 'inv_d':
        w = np.array([1.0 / max(_tp_dist(pat_tp, st), 1) for st in sib_tps])
    elif mode == 'inv_d2':
        w = np.array([1.0 / max(_tp_dist(pat_tp, st), 1) ** 2 for st in sib_tps])
    else:  # closest
        w = np.array([1.0 if _tp_dist(pat_tp, st) == 1 else 0.0 for st in sib_tps])
    if w.sum() == 0:
        w = np.ones(len(sib_tps))
    return float((w * sib_preds).sum() / w.sum())


# ============================== main ======================================




def _apply_psa(pid, tp, bi_mask, pred, bi_pred, mode, alpha):
    sib = {}
    for i in np.where(np.isfinite(bi_pred))[0]:
        sib.setdefault(pid[i], []).append((tp[i], bi_pred[i]))
    out = pred.copy()
    for i in range(len(pred)):
        if (not bi_mask[i]) and pid[i] in sib:
            stps = [s[0] for s in sib[pid[i]]]; spr = np.array([s[1] for s in sib[pid[i]]])
            anc = _time_anchor(tp[i], stps, spr, mode)
            out[i] = alpha * anc + (1 - alpha) * pred[i]
    return out


