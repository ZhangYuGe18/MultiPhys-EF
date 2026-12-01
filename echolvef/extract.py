"""LVEF inference utilities."""
import os
import numpy as np
import torch
import torch.nn as nn
import cv2
import torchvision
from scipy.ndimage import uniform_filter1d, label as cc_label

from .models import Stage2MTLModel, load_segmenter
from .data import (extract_uniform_clips, N_CLIPS, miccai_exam_rows,
                   parse_cfg, load_camus_seq)

_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))






# ============================ appearance ===================================
@torch.no_grad()
def _statpool(enc, arr, device):
    clips = extract_uniform_clips(arr.astype(np.float32), N_CLIPS, False).to(device)
    with torch.autocast('cuda'):
        f = enc(clips).reshape(N_CLIPS, 512).float()
    return torch.cat([f.mean(0), f.amax(0), f.std(0)]).cpu().numpy()






# ============================ geometry =====================================
def _lv_disks(mask, n=20):
    ys, xs = np.where(mask > 0)
    if len(ys) < 20:
        return None
    P = np.stack([xs, ys], 1).astype(np.float32); P -= P.mean(0)
    _, _, vt = np.linalg.svd(P, full_matrices=False)
    t = P @ vt[0]; w = P @ vt[1]; L = t.max() - t.min()
    edges = np.linspace(t.min(), t.max(), n + 1); d = np.zeros(n)
    for i in range(n):
        mm = (t >= edges[i]) & (t < edges[i + 1])
        if mm.sum() >= 2:
            d[i] = w[mm].max() - w[mm].min()
    if d[:n // 2].mean() > d[n // 2:].mean():
        d = d[::-1]
    return L, d


def _simpson_single(mk, n=20):
    a = _lv_disks(mk, n)
    return float(np.sum(np.pi / 4 * a[1] ** 2 * (a[0] / n))) if a else None


def _simpson_bi(m4, m2, n=20):
    a4 = _lv_disks(m4, n); a2 = _lv_disks(m2, n)
    if not (a4 and a2):
        return None
    L = (a4[0] + a2[0]) / 2
    return float(np.sum(np.pi / 4 * a4[1] * a2[1] * (L / n)))


def _largest_cc(mk):
    lab, nn_ = cc_label(mk)
    if nn_ <= 1:
        return mk
    s = np.bincount(lab.ravel()); s[0] = 0
    return lab == s.argmax()










# ============================ motion =======================================


# ============================ orchestrator =================================
