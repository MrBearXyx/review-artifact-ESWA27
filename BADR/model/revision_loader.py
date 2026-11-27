"""Single-GPU loader with reproducible, resumeable sample and augmentation order."""
import copy

import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from revision_runtime import derived_seed, isolated_rng


class RevisionDataset(Dataset):
    def __init__(self, records, mapper, seed):
        self.records = records
        self.mapper = mapper
        self.seed = seed

    def __len__(self):
        return len(self.records)

    def __getitem__(self, key):
        index, position = key
        seed = derived_seed(self.seed, 'sample', position)
        if hasattr(self.mapper, 'set_sample_seed'):
            self.mapper.set_sample_seed(seed)
        with isolated_rng(seed):
            result = self.mapper(copy.deepcopy(self.records[index]))
        result['revision_sample_position'] = position
        return result


class RevisionBatchSampler(Sampler):
    """An infinite shuffled sampler whose completed batches can be replay-skipped."""
    def __init__(self, records, batch_size, seed, aspect_ratio_grouping=True):
        if not records or batch_size < 1:
            raise ValueError('A positive batch size and non-empty training set are required')
        self.records = records
        self.batch_size = batch_size
        self.seed = seed
        self.aspect_ratio_grouping = aspect_ratio_grouping
        self.start_batch = 0

    def __iter__(self):
        generator = torch.Generator().manual_seed(derived_seed(self.seed, 'training-sampler'))
        buckets = [[], []]
        position = 0
        batch_number = 0
        while True:
            for index in torch.randperm(len(self.records), generator=generator).tolist():
                record = self.records[index]
                bucket_id = int(record['width'] > record['height']) if self.aspect_ratio_grouping else 0
                bucket = buckets[bucket_id]
                bucket.append((index, position))
                position += 1
                if len(bucket) == self.batch_size:
                    batch = list(bucket)
                    bucket.clear()
                    if batch_number >= self.start_batch:
                        yield batch
                    batch_number += 1


def collate_records(records):
    return records


def build_revision_loader(cfg, mapper):
    from detectron2.data import get_detection_dataset_dicts
    from detectron2.utils import comm
    if comm.get_world_size() != 1:
        raise ValueError('Revision loader requires one GPU per run; DDP loss normalization is not enabled')
    if cfg.DATALOADER.SAMPLER_TRAIN != 'TrainingSampler':
        raise ValueError('The frozen revision protocol uses TrainingSampler')
    records = get_detection_dataset_dicts(cfg.DATASETS.TRAIN,
                                         filter_empty=cfg.DATALOADER.FILTER_EMPTY_ANNOTATIONS)
    dataset = RevisionDataset(records, mapper, cfg.SEED)
    batch_sampler = RevisionBatchSampler(records, cfg.SOLVER.IMS_PER_BATCH, cfg.SEED,
                                         cfg.DATALOADER.ASPECT_RATIO_GROUPING)
    workers = cfg.DATALOADER.NUM_WORKERS
    if workers < 0 or cfg.DATALOADER.PREFETCH_FACTOR < 1:
        raise ValueError('Invalid DataLoader workers/prefetch factor')
    kwargs = dict(dataset=dataset, batch_sampler=batch_sampler, collate_fn=collate_records,
                  num_workers=workers, pin_memory=cfg.DATALOADER.PIN_MEMORY,
                  generator=torch.Generator().manual_seed(derived_seed(cfg.SEED, 'loader-workers')))
    if workers:
        kwargs.update(persistent_workers=cfg.DATALOADER.PERSISTENT_WORKERS,
                      prefetch_factor=cfg.DATALOADER.PREFETCH_FACTOR)
    return DataLoader(**kwargs)


def resume_loader(trainer, start_batch):
    loader = trainer._trainer.data_loader
    loader.batch_sampler.start_batch = int(start_batch)
    # Detectron2 changed from an eagerly created iterator to a lazy property.
    if hasattr(trainer._trainer, '_data_loader_iter_obj'):
        trainer._trainer._data_loader_iter_obj = None
    else:
        trainer._trainer._data_loader_iter = iter(loader)
