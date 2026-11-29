"""Bundle the train/val/test split (and the trained YOLO26 weights) into one zip for Google Colab.

Run after data_splitting.py:
    python training_tools/package_for_colab.py
Then upload data/gatorviz_data.zip to MyDrive/gatorviz/ and run the notebooks in models/.
"""
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / 'data'
YOLO26_WEIGHTS = REPO / 'models/YOLO26/runs/detect/train/yolo26n_UF/weights/best.pt'


def main():
    out = DATA / 'gatorviz_data.zip'
    counts = {}
    # ZIP_STORED: the jpgs are already compressed, so deflating them only wastes time
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_STORED) as z:
        for sub in ('images', 'labels'):
            for split in ('train', 'val', 'test'):
                files = sorted((DATA / sub / split).glob('*.*'))
                if not files:
                    raise SystemExit(f'data/{sub}/{split} is empty - run data_splitting.py first')
                for f in files:
                    z.write(f, f'{sub}/{split}/{f.name}')
                counts[f'{sub}/{split}'] = len(files)
        if YOLO26_WEIGHTS.exists():
            z.write(YOLO26_WEIGHTS, 'weights/yolo26n_UF_best.pt')
            counts['weights'] = 1

    for k, v in counts.items():
        print(f'{k}: {v}')
    print(f'Wrote {out} ({out.stat().st_size / 1e6:.0f} MB)')


if __name__ == '__main__':
    main()
