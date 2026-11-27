"""Score the reported retrospective list from predictions on the entire held-out pool."""
import argparse
from pathlib import Path
import tempfile

from coco_metrics import export_metrics
from release_io import atomic_json, read_json, sha256

PROTOCOL = Path(__file__).resolve().parents[1] / "protocol"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("ccnu", "scb"), required=True)
    parser.add_argument("--prepared", type=Path, required=True, help="Output directory of prepare_data.py")
    parser.add_argument("--evaluation", type=Path, required=True, help="Pool evaluation directory of revision_entry.py")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    gt_file = args.prepared / "test.json"
    receipt = read_json(args.evaluation / "metrics.json")
    if (receipt["split"] != "test" or receipt["dataset"] != args.dataset
            or receipt["annotation_sha256"] != sha256(gt_file) or receipt["complete"] is not True
            or receipt["eval_seed"] != 104729 or receipt["eval_weights"] != "ema"):
        raise ValueError("Evaluation receipt does not match the requested test pool or EMA protocol")
    truth = read_json(gt_file)
    ids = set(read_json(PROTOCOL / f"{args.dataset}_reported_test_ids.json"))
    all_ids = {r["id"] for r in truth["images"]}
    weights = receipt["checkpoint_sha256"]
    predict_file = args.evaluation / "predictions.json"
    predictions = read_json(predict_file)
    if not ids <= all_ids or any(r["image_id"] not in all_ids for r in predictions):
        raise ValueError("Unknown image ID")
    truth["images"] = [r for r in truth["images"] if r["id"] in ids]
    truth["annotations"] = [r for r in truth["annotations"] if r["image_id"] in ids]
    if [len(ids),len(truth["annotations"])] != read_json(PROTOCOL/"split_counts.json")[args.dataset]["reported"]:
        raise ValueError("Reported-list counts changed")
    with tempfile.TemporaryDirectory() as temp:
        ann, pred = Path(temp)/"truth.json", Path(temp)/"predictions.json"
        atomic_json(ann, truth)
        atomic_json(pred, [r for r in predictions if r["image_id"] in ids])
        result = export_metrics(ann, pred, Path(temp)/"scores.json")
    result.update(dataset=args.dataset, checkpoint_sha256=weights,
                  pool_predictions_sha256=sha256(predict_file), scope="retrospective_reported_test")
    atomic_json(args.output,result)


if __name__ == "__main__":
    main()
