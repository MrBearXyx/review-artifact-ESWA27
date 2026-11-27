#!/usr/bin/env python3
"""One-GPU BADR revision training, canonical initialization and frozen evaluation."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import tempfile

from revision_data import register_revision_datasets, sha256_file


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temporary.replace(path)


def source_digest():
    root = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for path in sorted(root.rglob('*.py')):
        if '__pycache__' in path.parts or 'tests' in path.relative_to(root).parts:
            continue
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config-file', required=True)
    parser.add_argument('--data-manifest', required=True)
    parser.add_argument('--init-checkpoint')
    parser.add_argument('--create-init', metavar='PATH')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--eval-only', action='store_true')
    parser.add_argument('--weights')
    parser.add_argument('--eval-split', choices=('dev', 'test'), default='dev')
    parser.add_argument('--eval-output')
    parser.add_argument('--eval-seed', type=int, default=104729)
    parser.add_argument('opts', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if sum(bool(value) for value in (args.create_init, args.eval_only, args.resume)) > 1:
        parser.error('create-init, eval-only and resume are mutually exclusive')
    if args.eval_only and not args.weights:
        parser.error('--eval-only requires --weights')
    if not args.create_init and not args.eval_only and not args.init_checkpoint:
        parser.error('Training requires a canonical --init-checkpoint, including on resume')
    if args.eval_seed < 0:
        parser.error('--eval-seed must be nonnegative')
    # These names keep default_setup's command-line provenance compatible.
    args.num_gpus = 1
    args.num_machines = 1
    args.machine_rank = 0
    args.dist_url = 'auto'
    return args


def main():
    args = parse_args()
    manifest_path = Path(args.data_manifest).resolve(strict=True)
    manifest = register_revision_datasets(manifest_path)
    os.environ['BADR_DATA_MANIFEST'] = str(manifest_path)

    import torch
    from detectron2.config import CfgNode, get_cfg
    from detectron2.engine import default_setup
    from detectron2.utils.env import seed_all_rng
    from detectron2.utils.logger import setup_logger
    from detectron2.evaluation import COCOEvaluator
    from detectron2.checkpoint import DetectionCheckpointer
    from diffusiondet_dnpos import add_diffusiondet_dnpos_config, CopyPasteDatasetMapper
    from diffusiondet import DiffusionDetDatasetMapper
    from diffusiondet.util.model_ema import add_model_ema_configs, EMADetectionCheckpointer, may_get_ema_checkpointer
    from train_net import Trainer
    from revision_loader import build_revision_loader, resume_loader
    from revision_runtime import common_state_digest, isolated_rng, derived_seed

    class RevisionTrainer(Trainer):
        @classmethod
        def build_train_loader(cls, cfg):
            mapper_type = CopyPasteDatasetMapper if cfg.INPUT.COPYPASTE.ENABLED else DiffusionDetDatasetMapper
            return build_revision_loader(cfg, mapper_type(cfg, is_train=True))

        def resume_or_load(self, resume=True):
            super().resume_or_load(resume=resume)
            resume_loader(self, self.start_iter)

    cfg = get_cfg()
    add_diffusiondet_dnpos_config(cfg)
    add_model_ema_configs(cfg)
    cfg.DATALOADER.PIN_MEMORY = True
    cfg.DATALOADER.PERSISTENT_WORKERS = True
    cfg.DATALOADER.PREFETCH_FACTOR = 2
    cfg.REVISION = CfgNode({'EVAL_SEED': args.eval_seed, 'EVAL_WEIGHTS': 'ema'})
    cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)
    cfg.REVISION.EVAL_SEED = args.eval_seed
    if cfg.SEED < 0:
        raise ValueError('An explicit nonnegative run SEED is required')
    if len(cfg.DATASETS.TRAIN) != 1:
        raise ValueError('One frozen training dataset is required')
    train_name = cfg.DATASETS.TRAIN[0]
    dataset = next((name for name in manifest['datasets'] if train_name == f'eswa_{name}_train'), None)
    if dataset is None:
        raise ValueError(f'Training dataset is outside the immutable manifest: {train_name}')
    if cfg.MODEL.DiffusionDet.NUM_CLASSES != manifest['datasets'][dataset]['num_classes']:
        raise ValueError('Model class count differs from manifest')
    if not cfg.MODEL_EMA.ENABLED:
        raise ValueError('The revision protocol selects and evaluates EMA weights')
    if cfg.MODEL.DiffusionDet.DNPOS_FUSION:
        raise ValueError('DNPOS_FUSION is outside the frozen revision matrix')
    cfg.MODEL.META_ARCHITECTURE = 'DiffusionDetDNPos'
    cfg.DATASETS.TEST = (f'eswa_{dataset}_{args.eval_split if args.eval_only else "dev"}',)
    if cfg.TEST.AUG.ENABLED:
        raise ValueError('Test-time augmentation is outside the frozen revision protocol')
    # Only initialization and training use the COCO weights. An independent
    # evaluation loads its selected BADR checkpoint directly.
    pretrained_path = Path(cfg.MODEL.WEIGHTS)
    if args.create_init:
        cfg.MODEL.DiffusionDet.BOX_POS_ENABLED = False
        cfg.MODEL.DiffusionDet.DNPOS_ENABLED = False
        cfg.INPUT.COPYPASTE.ENABLED = False
    elif args.eval_only:
        cfg.MODEL.WEIGHTS = str(Path(args.weights).resolve(strict=True))
    else:
        cfg.MODEL.WEIGHTS = str(Path(args.init_checkpoint).resolve(strict=True))
    cfg.freeze()
    seed_all_rng(cfg.SEED)
    setup_logger()
    output = Path(cfg.OUTPUT_DIR).resolve()
    output.mkdir(parents=True, exist_ok=True)

    if args.create_init:
        target = Path(args.create_init).resolve()
        if target.exists():
            raise FileExistsError(f'Canonical initialization already exists: {target}')
        devices = [torch.cuda.current_device()] if cfg.MODEL.DEVICE.startswith('cuda') else []
        with isolated_rng(cfg.SEED, devices):
            model = RevisionTrainer.build_model(cfg)
            DetectionCheckpointer(model).load(str(pretrained_path))
        state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        metadata = {'format': 'badr-canonical-init-v1', 'dataset': dataset, 'seed': cfg.SEED,
                    'num_classes': cfg.MODEL.DiffusionDet.NUM_CLASSES,
                    'pretrained_sha256': sha256_file(pretrained_path), 'source_sha256': source_digest(),
                    'common_state_sha256': common_state_digest(state)}
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.name + '.tmp')
        torch.save({'model': state, 'canonical_init': metadata}, temporary)
        temporary.replace(target)
        atomic_json(target.with_suffix(target.suffix + '.json'), dict(metadata, checkpoint_sha256=sha256_file(target)))
        print(json.dumps({'canonical_init': str(target), **metadata}, indent=2))
        return

    if args.eval_only:
        evaluation_path = Path(args.eval_output).resolve() if args.eval_output else output / f'{args.eval_split}_eval'
        if evaluation_path.exists():
            raise FileExistsError(f'Evaluation output already exists: {evaluation_path}')
        evaluation_path.parent.mkdir(parents=True, exist_ok=True)
        stage = Path(tempfile.mkdtemp(prefix=f'.{args.eval_split}_eval-', dir=evaluation_path.parent))
        model = RevisionTrainer.build_model(cfg)
        checkpointer = EMADetectionCheckpointer(model, **may_get_ema_checkpointer(cfg, model))
        checkpointer.resume_or_load(cfg.MODEL.WEIGHTS, resume=False)
        if not model.ema_state.has_inited():
            raise ValueError('Selected checkpoint has no EMA state')
        evaluator = COCOEvaluator(cfg.DATASETS.TEST[0], cfg, True, str(stage))
        results = RevisionTrainer.ema_test(cfg, model, evaluators=[evaluator])
        predictions = stage / 'coco_instances_results.json'
        if not predictions.is_file():
            raise RuntimeError('COCO evaluator did not produce predictions')
        shutil.copyfile(predictions, stage / 'predictions.json')
        # COCO uses NaN for absent area/class groups; preserve them as JSON null.
        def finite_json(value):
            if isinstance(value, dict):
                return {key: finite_json(item) for key, item in value.items()}
            if isinstance(value, (float, int)) and not math.isfinite(value):
                return None
            return value
        receipt = {'metrics': finite_json(results), 'split': args.eval_split, 'dataset': dataset,
                   'checkpoint': cfg.MODEL.WEIGHTS, 'checkpoint_sha256': sha256_file(cfg.MODEL.WEIGHTS),
                   'eval_seed': args.eval_seed, 'eval_weights': 'ema', 'complete': True,
                   'data_manifest_sha256': sha256_file(manifest_path),
                   'annotation_sha256': manifest['datasets'][dataset]['splits'][args.eval_split]['sha256']}
        atomic_json(stage / 'metrics.json', receipt)
        stage.rename(evaluation_path)
        print(json.dumps(receipt, indent=2))
        return

    # Canonical input is locally produced and trusted, including its metadata.
    canonical = torch.load(cfg.MODEL.WEIGHTS, map_location='cpu', weights_only=False)
    metadata = canonical.get('canonical_init', {})
    if metadata.get('format') != 'badr-canonical-init-v1' or metadata.get('dataset') != dataset or metadata.get('seed') != cfg.SEED:
        raise ValueError('Canonical initialization dataset/seed mismatch')
    if metadata.get('pretrained_sha256') != sha256_file(pretrained_path):
        raise ValueError('Pretrained weight bytes changed since canonical initialization')
    if common_state_digest(canonical['model']) != metadata['common_state_sha256']:
        raise ValueError('Canonical common tensors failed their checksum')
    contract = {'config_sha256': hashlib.sha256(cfg.dump().encode()).hexdigest(),
                'data_manifest_sha256': sha256_file(manifest_path),
                'init_checkpoint_sha256': sha256_file(cfg.MODEL.WEIGHTS),
                'source_sha256': source_digest(), 'eval_seed': args.eval_seed, 'eval_weights': 'ema'}
    contract_path = output / 'entry_contract.json'
    if args.resume:
        if not contract_path.is_file() or json.loads(contract_path.read_text()) != contract:
            raise ValueError('Resume contract differs from the original run')
        if not (output / 'last_checkpoint').is_file():
            raise ValueError('Resume requested without an existing last_checkpoint')
    elif contract_path.exists() or (output / 'last_checkpoint').exists():
        raise FileExistsError('Existing training state requires an explicit --resume')
    default_setup(cfg, args)
    atomic_json(contract_path, contract)
    trainer = RevisionTrainer(cfg)
    trainer.resume_or_load(resume=args.resume)
    if not args.resume:
        actual_digest = common_state_digest(trainer.model.state_dict())
        if actual_digest != metadata['common_state_sha256']:
            raise RuntimeError('Variant common parameters differ from canonical initialization')
        atomic_json(output / 'initialization.json', dict(metadata, **contract))
        # Architecture-specific construction must not advance the training random stream.
        seed_all_rng(derived_seed(cfg.SEED, 'training-main') % (2**31 - 1))
    del canonical
    trainer.train()
    if trainer.iter < cfg.SOLVER.MAX_ITER - 1:
        raise RuntimeError('Training returned before the scheduled final update')
    rows = []
    for line in (output / 'metrics.json').read_text().splitlines():
        record = json.loads(line)
        if 'bbox/AP' in record:
            rows.append(record)
    if not rows or max(row['iteration'] for row in rows) < cfg.SOLVER.MAX_ITER - 1:
        raise RuntimeError('Final development evaluation is missing')
    best_checkpoint = output / 'model_best.pth'
    if not best_checkpoint.is_file():
        raise RuntimeError('A development best checkpoint is required')
    saved_best = torch.load(best_checkpoint, map_location='cpu', weights_only=False)
    best_iteration = saved_best.get('iteration')
    corresponding_rows = [row for row in rows if row['iteration'] == best_iteration]
    if not corresponding_rows:
        raise RuntimeError('Best checkpoint iteration is absent from development metrics')
    best = corresponding_rows[-1]
    if not math.isfinite(best['bbox/AP']) or best['bbox/AP'] + 1e-7 < max(row['bbox/AP'] for row in rows):
        raise RuntimeError('Saved checkpoint and recorded development-best AP disagree')
    del saved_best
    atomic_json(output / 'entry_train.json', {
        'completed_steps': cfg.SOLVER.MAX_ITER, 'dev_evaluation_complete': True,
        'best_checkpoint': str(best_checkpoint), 'best_checkpoint_sha256': sha256_file(best_checkpoint),
        'best_dev_ap': best['bbox/AP'], 'eval_weights': 'ema', 'best_iteration': best['iteration'],
        'data_manifest_sha256': contract['data_manifest_sha256'], 'eval_seed': args.eval_seed,
    })


if __name__ == '__main__':
    main()
