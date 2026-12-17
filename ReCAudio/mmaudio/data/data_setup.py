import logging
import random

import numpy as np
import torch
from omegaconf import DictConfig
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.dataloader import default_collate
from torch.utils.data.distributed import DistributedSampler

from mmaudio.data.extracted_vgg import ExtractedVGG
from mmaudio.data.mm_dataset import MultiModalDataset
from mmaudio.utils.dist_utils import local_rank

log = logging.getLogger()


# Re-seed randomness every time we start a worker
def worker_init_fn(worker_id: int):
    worker_seed = torch.initial_seed() % (2**31) + worker_id + local_rank * 1000
    np.random.seed(worker_seed)
    random.seed(worker_seed)
    log.debug(f'Worker {worker_id} re-seeded with seed {worker_seed} in rank {local_rank}')


def load_vgg_data(cfg: DictConfig, data_cfg: DictConfig) -> Dataset:
    return ExtractedVGG(
        tsv_path=data_cfg.tsv,
        data_dim=cfg.data_dim,
        premade_mmap_dir=data_cfg.memmap_dir,
        use_collision=cfg.get('use_collision', False),
        collision_dim=cfg.get('collision_dim', 2),
    )


def setup_training_datasets(cfg: DictConfig) -> tuple[Dataset, DistributedSampler, DataLoader]:
    train_data_cfg = cfg.data.get('train', cfg.data.get('Example_video', None))
    if train_data_cfg is None:
        raise ValueError('Training dataset config missing: specify data.train.tsv and data.train.memmap_dir')
    video = load_vgg_data(cfg, train_data_cfg)
    dataset = MultiModalDataset([video], [])

    batch_size = cfg.batch_size
    num_workers = cfg.num_workers
    pin_memory = cfg.pin_memory
    sampler, loader = construct_loader(
        dataset,
        batch_size,
        num_workers,
        shuffle=True,
        drop_last=True,
        pin_memory=pin_memory,
    )
    return dataset, sampler, loader


def setup_val_datasets(cfg: DictConfig) -> tuple[Dataset, DataLoader, DataLoader]:
    val_data_cfg = cfg.data.get('val', cfg.data.get('ExtractedVGG_val', None))
    if val_data_cfg is not None and val_data_cfg.get('tsv') and val_data_cfg.get('memmap_dir'):
        dataset = load_vgg_data(cfg, val_data_cfg)
    else:
        train_data_cfg = cfg.data.get('train', cfg.data.get('Example_video'))
        dataset = load_vgg_data(cfg, train_data_cfg)

    val_batch_size = cfg.batch_size
    val_eval_batch_size = cfg.eval_batch_size
    num_workers = cfg.num_workers
    pin_memory = cfg.pin_memory
    _, val_loader = construct_loader(
        dataset,
        val_batch_size,
        num_workers,
        shuffle=False,
        drop_last=False,
        pin_memory=pin_memory,
    )
    _, eval_loader = construct_loader(
        dataset,
        val_eval_batch_size,
        num_workers,
        shuffle=False,
        drop_last=False,
        pin_memory=pin_memory,
    )
    return dataset, val_loader, eval_loader


def error_avoidance_collate(batch):
    batch = list(filter(lambda x: x is not None, batch))
    if len(batch) == 0:
        return None
    return default_collate(batch)


def construct_loader(
    dataset: Dataset,
    batch_size: int,
    num_workers: int,
    *,
    shuffle: bool = True,
    drop_last: bool = True,
    pin_memory: bool = False,
    error_avoidance: bool = False,
) -> tuple[DistributedSampler, DataLoader]:
    train_sampler = DistributedSampler(dataset, rank=local_rank, shuffle=shuffle)
    train_loader = DataLoader(
        dataset,
        batch_size,
        sampler=train_sampler,
        num_workers=num_workers,
        worker_init_fn=worker_init_fn,
        drop_last=drop_last,
        persistent_workers=num_workers > 0,
        pin_memory=pin_memory,
        collate_fn=error_avoidance_collate if error_avoidance else None,
    )
    return train_sampler, train_loader
