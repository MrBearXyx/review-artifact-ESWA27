"""Read-only registration from checksummed, frozen revision data manifests."""
import hashlib
import json
import os
from pathlib import Path
import re


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def load_manifest(path):
    path = Path(path).resolve(strict=True)
    manifest = json.loads(path.read_text())
    datasets = manifest.get('datasets', {})
    if not datasets or set(datasets) - {'ccnu', 'scb'}:
        raise ValueError('Manifest datasets must contain ccnu and/or scb')
    for dataset, record in datasets.items():
        expected = 10 if dataset == 'ccnu' else 14
        if record.get('num_classes') != expected or len(record.get('class_names', [])) != expected:
            raise ValueError(f'Unexpected class specification for {dataset}')
        if len(set(record['class_names'])) != expected:
            raise ValueError(f'Duplicate class names in {dataset}')
        if set(record.get('splits', {})) != {'train', 'dev', 'test'}:
            raise ValueError(f'{dataset} requires explicit train/dev/test splits')
        image_sets = []
        for split, spec in record['splits'].items():
            annotation = Path(spec['json'])
            image_root = Path(spec['image_root'])
            if not annotation.is_absolute() or not image_root.is_absolute():
                raise ValueError('Manifest JSON and image_root paths must be absolute')
            if not re.fullmatch('[0-9a-f]{64}', spec.get('sha256', '')):
                raise ValueError(f'Missing SHA-256 for {dataset}/{split}')
            if sha256_file(annotation) != spec['sha256']:
                raise ValueError(f'Annotation hash changed: {dataset}/{split}')
            coco = json.loads(annotation.read_text())
            categories = sorted(coco['categories'], key=lambda row: row['id'])
            if [row['name'] for row in categories] != record['class_names']:
                raise ValueError(f'Category order differs for {dataset}/{split}')
            image_ids = [row['id'] for row in coco['images']]
            if not image_ids or len(set(image_ids)) != len(image_ids):
                raise ValueError(f'Empty or duplicate image IDs in {dataset}/{split}')
            category_ids = {row['id'] for row in categories}
            image_id_set = set(image_ids)
            if len(category_ids) != expected:
                raise ValueError(f'Duplicate category IDs for {dataset}/{split}')
            for annotation_record in coco['annotations']:
                if annotation_record['image_id'] not in image_id_set or annotation_record['category_id'] not in category_ids:
                    raise ValueError(f'Invalid annotation reference for {dataset}/{split}')
            names = {str((image_root / image['file_name']).resolve()) for image in coco['images']}
            if len(names) != len(image_ids):
                raise ValueError(f'Duplicate image paths in {dataset}/{split}')
            if any(names & previous for previous in image_sets):
                raise ValueError(f'Overlapping image paths across {dataset} splits')
            image_sets.append(names)
    return manifest


def register_revision_datasets(path=None):
    from detectron2.data import DatasetCatalog, MetadataCatalog
    from detectron2.data.datasets import register_coco_instances
    path = path or os.environ['BADR_DATA_MANIFEST']
    manifest = load_manifest(path)
    for dataset, record in manifest['datasets'].items():
        for split, spec in record['splits'].items():
            name = f'eswa_{dataset}_{split}'
            if name in DatasetCatalog.list():
                metadata = MetadataCatalog.get(name)
                if metadata.json_file != spec['json'] or metadata.image_root != spec['image_root']:
                    raise ValueError(f'Dataset {name} was already registered with different input')
                continue
            register_coco_instances(name, {'thing_classes': record['class_names'], 'revision_sha256': spec['sha256']},
                                    spec['json'], spec['image_root'])
    return manifest
