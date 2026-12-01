"""LVEF inference utilities."""
import os, sys, argparse
import numpy as np, pandas as pd
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import config as cfg
from echolvef import turbo_core as core
from echolvef.heads_bundle import load_bundle


def list_exams(labels_csv, dicom_root):
    df = pd.read_csv(labels_csv)
    has_lvef = 'lvef' in df.columns
    if has_lvef:
        df = df.dropna(subset=['lvef']).reset_index(drop=True)
    exams = []
    for _, r in df.iterrows():
        def pth(v):
            return os.path.join(dicom_root, v) if isinstance(v, str) and v else None
        y = float(r['lvef']) if has_lvef and not pd.isna(r.get('lvef')) else np.nan
        exams.append(dict(pid=str(r.patient_id), tp=str(r.timepoint), y=y,
                          a4c=pth(r.video_a4c), a2c=pth(r.video_a2c)))
    return exams


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', default='val', choices=['val', 'test'])
    ap.add_argument('--labels', default=None)
    ap.add_argument('--dicom-root', default=None)
    ap.add_argument('--bundle', default=cfg.BUNDLE)
    ap.add_argument('--mode', default='exact', choices=['exact', 'batched'])
    ap.add_argument('--workers', type=int, default=20,
                    help='parallel DICOM decode workers; use 0 for adaptive (cpu_count-2, cap 32)')
    ap.add_argument('--batch', type=int, default=20, help='exams per GPU batch / log interval')
    ap.add_argument('--out', default=None)
    ap.add_argument('--n', type=int, default=0)
    a = ap.parse_args()

    if not a.labels or not a.dicom_root:
        ap.error('--labels and --dicom-root are required')
    labels = a.labels or cfg.GT_VAL
    dicom_root = a.dicom_root or os.path.join(cfg.DICOM_ROOT, a.split)
    out = a.out or os.path.join(cfg.SUBMISSIONS, f'submission_{a.split}.csv')
    workers = a.workers or max(1, min((os.cpu_count() or 4) - 2, 32))

    core.log('=' * 64)
    core.log(f'EchoRisk model cold-start inference — split={a.split}  mode={a.mode}')
    core.log('=' * 64)
    core.log(f'  labels={labels}')
    core.log(f'  dicom_root={dicom_root}')
    core.log(f'  bundle={a.bundle}  workers={workers}  batch={a.batch}')

    exams = list_exams(labels, dicom_root)
    if a.n:
        exams = exams[:a.n]
    bundle = load_bundle(a.bundle)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    preds, t = core.run(exams, bundle, workers, a.batch, label=a.split, mode=a.mode)
    if torch.cuda.is_available():
        allocated = torch.cuda.max_memory_allocated() / 2**30
        reserved = torch.cuda.max_memory_reserved() / 2**30
        core.log(f'  peak CUDA memory: allocated={allocated:.2f} GiB  reserved={reserved:.2f} GiB')
    preds = np.asarray(preds, dtype=np.float64)

    sub = pd.DataFrame({'patient_id': [e['pid'] for e in exams],
                        'timepoint': [e['tp'] for e in exams],
                        'lvef_pred': np.clip(preds, 0, 100)})
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    sub.to_csv(out, index=False)
    core.log(f'  wrote {out}')

    y = np.array([e['y'] for e in exams])
    if np.isfinite(y).all() and len(y):
        err = preds - y; ae = np.abs(err)
        r = float(np.corrcoef(preds, y)[0, 1])
        core.log(f'  ==== n={len(y)}  MAE={ae.mean():.4f}  RMSE={np.sqrt((err**2).mean()):.4f}  '
                 f'r={r:.4f}  bias={err.mean():+.3f} ====')

    ntest = 340
    proj = t['total'] / t['n'] * ntest
    core.log(f'  ==== TIMING: wall {t["total"]:.1f}s for {t["n"]} exams ({t["nviews"]} videos) ====')
    core.log(f'       gpu {t["gpu"]:.1f}s | apply {t["apply"]*1000:.1f}ms')
    core.log(f'       -> test ({ntest} exams) projection: {proj:.0f}s = {proj/60:.1f} min  '
             f'(15-min budget: {"OK" if proj < 900 else "OVER"})')


if __name__ == '__main__':
    main()
