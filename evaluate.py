"""Run inference on labelled exams and score the resulting predictions."""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--labels', required=True, help='labelled CSV containing lvef')
    parser.add_argument('--dicom-root', required=True)
    parser.add_argument('--out', required=True, help='prediction CSV output path')
    parser.add_argument('--mode', choices=('exact', 'batched'), default='exact')
    parser.add_argument('--bundle', help='optional path to fitted inference bundle')
    args = parser.parse_args()
    cmd = [sys.executable, str(ROOT / 'infer.py'), '--split', 'val', '--labels', args.labels,
           '--dicom-root', args.dicom_root, '--out', args.out, '--mode', args.mode]
    if args.bundle:
        cmd += ['--bundle', args.bundle]
    subprocess.run(cmd, check=True)
    subprocess.run([sys.executable, str(ROOT / 'score.py'), args.out, args.labels], check=True)


if __name__ == '__main__':
    main()
