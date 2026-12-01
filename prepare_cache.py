"""Preprocess DICOM videos to NumPy arrays for appearance-model training."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from echolvef.data_dicom import load_and_preprocess_dicom


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--labels', required=True)
    parser.add_argument('--dicom-root', required=True)
    parser.add_argument('--cache-dir', required=True)
    args = parser.parse_args()
    data = pd.read_csv(args.labels)
    files = set()
    for column in ('video_a4c', 'video_a2c'):
        files.update(str(v) for v in data[column].dropna() if str(v))
    root = Path(args.dicom_root).resolve()
    cache = Path(args.cache_dir).resolve()
    for name in sorted(files):
        source = (root / name).resolve()
        output = (cache / name.replace('.dcm', '.npy')).resolve()
        if not source.is_relative_to(root) or not output.is_relative_to(cache):
            raise ValueError(f'Video path must stay within its root: {name}')
        output.parent.mkdir(parents=True, exist_ok=True)
        np.save(output, load_and_preprocess_dicom(str(source)))
        print(f'{name} -> {output}', flush=True)


if __name__ == '__main__':
    main()
