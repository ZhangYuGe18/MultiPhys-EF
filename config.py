"""Paths for model weights and inference output."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WEIGHTS = Path(os.environ.get("ECHO_WEIGHTS_ROOT", ROOT / "model"))
BACKBONE = WEIGHTS / "full_training" / "backbone.pt"
BUNDLE = WEIGHTS / "full_training" / "infer_bundle.npz"
SEG_A = WEIGHTS / "lv_seg_a.pt"
SEG_B = WEIGHTS / "lv_seg_b.pt"
R2P1D = WEIGHTS / "echonet_r2plus1d_18.pt"
GT_VAL = ROOT / "data" / "labels.csv"
DICOM_ROOT = ROOT / "data"
SUBMISSIONS = ROOT / "output"
SCORE = ROOT / "score.py"
S2_LORA_R = 8
