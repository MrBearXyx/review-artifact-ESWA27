"""One COCO metric implementation shared by all exported model predictions."""
from __future__ import annotations

import argparse
from pathlib import Path

from release_io import atomic_json, read_json, sha256


def export_metrics(annotation, predictions, output):
    import numpy as np
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    ground_truth = COCO(str(annotation))
    rows = read_json(predictions)
    image_ids = set(ground_truth.imgs)
    category_ids = set(ground_truth.cats)
    for row in rows:
        if row['image_id'] not in image_ids or row['category_id'] not in category_ids:
            raise ValueError('Predictions contain an unknown image or category')
        if (len(row['bbox']) != 4 or not np.isfinite(row['bbox']).all()
                or not np.isfinite(row['score']) or min(row['bbox'][2:]) < 0):
            raise ValueError('Invalid prediction coordinates or confidence')
    if rows:
        detected = ground_truth.loadRes(rows)
    else:
        detected = COCO()
        detected.dataset = {'images': list(ground_truth.imgs.values()),
                            'categories': list(ground_truth.cats.values()), 'annotations': []}
        detected.createIndex()
    evaluator = COCOeval(ground_truth, detected, 'bbox')
    evaluator.params.maxDets = [1, 10, 100]
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    names = ['AP', 'AP50', 'AP75', 'APs', 'APm', 'APl', 'AR1', 'AR10', 'AR100', 'ARs', 'ARm', 'ARl']
    result = {name: float(value * 100) if value >= 0 else None
              for name, value in zip(names, evaluator.stats)}
    result['per_class_AP'] = {}
    precision = evaluator.eval['precision']
    for index, category in enumerate(evaluator.params.catIds):
        values = precision[:, :, index, 0, -1]
        values = values[values > -1]
        result['per_class_AP'][str(category)] = {
            'name': ground_truth.cats[category]['name'],
            'AP': float(np.mean(values) * 100) if values.size else None,
            'instances': len(ground_truth.getAnnIds(catIds=[category], iscrowd=False)),
        }
    result['area_groups'] = {
        name: {'bounds': bounds, 'instances': sum(
            bounds[0] <= row['area'] <= bounds[1] and not row.get('iscrowd', 0)
            for row in ground_truth.anns.values())}
        for name, bounds in zip(evaluator.params.areaRngLbl, evaluator.params.areaRng)
    }
    result.update(annotation_sha256=sha256(annotation), predictions_sha256=sha256(predictions),
                  evaluator='pycocotools.COCOeval', max_detections=[1, 10, 100],
                  image_count=len(image_ids), prediction_count=len(rows), units='percentage_points')
    atomic_json(output, result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--annotations', type=Path, required=True)
    parser.add_argument('--predictions', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    export_metrics(args.annotations, args.predictions, args.output)
