"""Experimental offline YOLO fine-tuning on a small, locally labeled dataset.

The input YAML must contain local directory paths, one `person` class and no
`download` directive. Original images and labels are copied into a new run
directory; model weights, source labels and the held-out test set are untouched.
Run only with trusted checkpoint files: .pt files can execute Python code.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import sys

WORKSPACE = Path(__file__).resolve().parents[2]
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png'}


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def within(path, root):
    return path.resolve().is_relative_to(root.resolve())


def validate_labels(label):
    for number, row in enumerate(label.read_text().splitlines(), 1):
        parts = row.split()
        if len(parts) != 5 or parts[0] != '0':
            raise ValueError(f'Invalid person label at {label.name}:{number}')
        try:
            x, y, w, h = map(float, parts[1:])
        except ValueError as exc:
            raise ValueError(f'Invalid coordinates at {label.name}:{number}') from exc
        if not all(0 <= v <= 1 for v in (x, y, w, h)) or w <= 0 or h <= 0:
            raise ValueError(f'Invalid normalized box at {label.name}:{number}')
        if x-w/2 < -1e-5 or y-h/2 < -1e-5 or x+w/2 > 1+1e-5 or y+h/2 > 1+1e-5:
            raise ValueError(f'Box exceeds image at {label.name}:{number}')


def inspect_dataset(manifest):
    import yaml
    data = yaml.safe_load(manifest.read_text())
    if not isinstance(data, dict) or data.get('download') is not None:
        raise ValueError('Dataset must be local and must not contain a download directive')
    if data.get('names') not in ({0: 'person'}, ['person']):
        raise ValueError('This experiment requires exactly one class named person')
    root = Path(data.get('path') or manifest.parent).expanduser()
    if not root.is_absolute():
        root = manifest.parent / root
    root = root.resolve()
    if not root.is_dir() or not within(root, WORKSPACE):
        raise ValueError('Dataset root must be an existing local workspace directory')
    splits = {}
    hashes = {}
    for split in ('train', 'val'):
        value = data.get(split)
        if not isinstance(value, str) or '://' in value:
            raise ValueError(f'{split} must be a local image directory')
        images = (root / value).resolve()
        if not within(images, root) or not images.is_dir() or images.parent.name != 'images':
            raise ValueError(f'{split} must be a local images/<split> directory inside the dataset')
        label_dir = root / 'labels' / images.name
        items = []
        for image in sorted(images.iterdir()):
            if image.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            if not image.is_file() or not within(image, root):
                raise ValueError(f'Image outside dataset: {image.name}')
            label = label_dir / (image.stem + '.txt')
            if not label.is_file() or not within(label, root):
                raise ValueError(f'Missing reviewed label, including for negatives: {image.name}')
            validate_labels(label)
            image_hash = sha256(image)
            if image_hash in hashes and hashes[image_hash] != split:
                raise ValueError('Identical image content appears in train and validation')
            hashes[image_hash] = split
            items.append((image, label, image_hash, sha256(label)))
        if not items:
            raise ValueError(f'No images in {split}')
        splits[split] = items
    return splits


def block_network(*_args, **_kwargs):
    raise OSError('Network access disabled during offline model training')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True, help='Local dataset YAML')
    parser.add_argument('--weights', type=Path, required=True, help='Trusted local pretrained .pt file')
    parser.add_argument('--output', type=Path, required=True, help='New run directory inside workspace')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--batch', type=int, default=2)
    parser.add_argument('--device', choices=('cpu', 'mps'), default='cpu')
    parser.add_argument('--seed', type=int, default=17)
    args = parser.parse_args()
    manifest, weights, output = args.data.resolve(), args.weights.resolve(), args.output.resolve()
    if not manifest.is_file() or not within(manifest, WORKSPACE):
        parser.error('Dataset YAML must exist inside the workspace')
    if not weights.is_file() or weights.suffix != '.pt' or not within(weights, WORKSPACE):
        parser.error('Trusted local .pt weights must exist inside the workspace')
    if not within(output, WORKSPACE) or output.exists():
        parser.error('Output must be a new path inside the workspace')
    if args.epochs < 1 or not 320 <= args.imgsz <= 1920 or args.batch < 1:
        parser.error('Invalid epochs, image size or batch')
    try:
        splits = inspect_dataset(manifest)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    # No subprocesses, pretrained weights or labels may be fetched from a network.
    socket.socket.connect = block_network
    socket.socket.connect_ex = block_network
    os.environ['YOLO_AUTOINSTALL'] = 'false'
    os.environ['WANDB_MODE'] = 'disabled'
    output.mkdir(parents=True, exist_ok=False)
    os.environ['YOLO_CONFIG_DIR'] = str(output / 'config')
    os.environ['MPLCONFIGDIR'] = str(output / 'matplotlib')
    (output / 'config').mkdir()
    (output / 'matplotlib').mkdir()
    staged = output / 'dataset'
    records = {}
    for split, items in splits.items():
        images = staged / 'images' / split
        labels = staged / 'labels' / split
        images.mkdir(parents=True)
        labels.mkdir(parents=True)
        records[split] = []
        for image, label, image_hash, label_hash in items:
            shutil.copy2(image, images / image.name)
            shutil.copy2(label, labels / label.name)
            records[split].append({'image': image.name, 'image_sha256': image_hash, 'label_sha256': label_hash})
    import yaml
    staged_yaml = output / 'dataset.yaml'
    staged_yaml.write_text(yaml.safe_dump({'path': str(staged), 'train': 'images/train', 'val': 'images/val', 'names': {0: 'person'}}))
    import torch
    if args.device == 'mps' and not torch.backends.mps.is_available():
        raise RuntimeError('MPS is unavailable in this process; choose cpu or run in a suitable environment')
    import ultralytics
    from ultralytics import YOLO
    # No font/network download is needed for plots=False.
    import ultralytics.data.utils as data_utils
    data_utils.check_font = lambda *_a, **_k: None
    metadata = {'warning': 'Exploratory run: approximate labels require independent verification',
                'dataset_manifest': str(manifest), 'dataset_yaml_sha256': sha256(manifest),
                'weights': str(weights), 'weights_sha256': sha256(weights),
                'settings': {'epochs': args.epochs, 'imgsz': args.imgsz, 'batch': args.batch, 'device': args.device, 'seed': args.seed},
                'versions': {'torch': torch.__version__, 'ultralytics': ultralytics.__version__}, 'files': records}
    (output / 'provenance.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(f'Training experiment: {len(splits["train"])} train frames, {len(splits["val"])} validation frames; output={output}', flush=True)
    model = YOLO(str(weights))
    model.train(data=str(staged_yaml), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                device=args.device, workers=0, amp=False, plots=False, mosaic=0.0, seed=args.seed,
                project=str(output / 'training'), name='run', exist_ok=False, verbose=False)
    print(f'Experiment finished. Review metrics and validate independently before any deployment: {output}', flush=True)


if __name__ == '__main__':
    main()
