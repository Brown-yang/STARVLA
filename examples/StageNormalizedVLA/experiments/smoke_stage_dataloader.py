"""Real LeRobot dataloader smoke for stage/history/fixed-H fields."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from starVLA.dataloader.lerobot_datasets import collate_fn, get_vla_dataset


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--data-mix', default='libero_goal')
    parser.add_argument('--annotations', required=True)
    parser.add_argument('--index', type=int, default=20)
    parser.add_argument('--num-batches', type=int, default=0)
    parser.add_argument('--batch-size', type=int, default=None)
    parser.add_argument('--num-workers', type=int, default=None)
    parser.add_argument('--prefetch-factor', type=int, default=None)
    parser.add_argument('--multiprocessing-context', default=None)
    args = parser.parse_args(argv)

    cfg = OmegaConf.load(args.config).datasets.vla_data
    cfg.data_root_dir = str(Path(args.data_root).resolve())
    cfg.data_mix = args.data_mix
    cfg.stage_annotations.path = str(Path(args.annotations).resolve())
    cfg.stage_annotations.include_stage_end_image = True
    cfg.fixed_horizon_target.include_target_image = True
    cfg.stage_history.offsets = [-4, -2]

    dataset = get_vla_dataset(data_cfg=cfg, seed=0)
    if args.num_batches > 0:
        num_workers = args.num_workers if args.num_workers is not None else int(cfg.get('num_workers', 0))
        loader_kwargs = {
            'dataset': dataset,
            'batch_size': args.batch_size or int(cfg.per_device_batch_size),
            'num_workers': num_workers,
            'collate_fn': collate_fn,
            'pin_memory': bool(cfg.get('pin_memory', True)),
        }
        if num_workers > 0:
            loader_kwargs['persistent_workers'] = True
            loader_kwargs['prefetch_factor'] = (
                args.prefetch_factor
                if args.prefetch_factor is not None
                else int(cfg.get('prefetch_factor', 1))
            )
            context = args.multiprocessing_context or cfg.get('multiprocessing_context')
            if context:
                loader_kwargs['multiprocessing_context'] = str(context)

        loader = DataLoader(**loader_kwargs)
        started = time.perf_counter()
        batches = 0
        samples = 0
        iterator = iter(loader)
        try:
            while batches < args.num_batches:
                batch = next(iterator)
                batches += 1
                samples += len(batch)
        finally:
            shutdown = getattr(iterator, '_shutdown_workers', None)
            if shutdown is not None:
                shutdown()
        print(json.dumps({
            'dataset_length': len(dataset),
            'batches': batches,
            'samples': samples,
            'batch_size': loader_kwargs['batch_size'],
            'num_workers': num_workers,
            'video_backend': str(cfg.get('video_backend', 'decord')),
            'elapsed_seconds': time.perf_counter() - started,
        }, indent=2))
        return 0

    sample = dataset[args.index]
    required = {
        'image',
        'lang',
        'action',
        'trajectory_id',
        'step_index',
        'stage_id',
        'stage_confidence',
        'stage_end_image',
        'stage_history_image',
        'fixed_horizon_image',
    }
    missing = sorted(required.difference(sample))
    if missing:
        raise AssertionError(f'missing stage dataloader fields: {missing}')

    summary = {
        'dataset_length': len(dataset),
        'trajectory_id': str(sample['trajectory_id']),
        'step_index': int(sample['step_index']),
        'stage_id': int(sample['stage_id']),
        'stage_name': str(sample['stage_name']),
        'action_shape': list(np.asarray(sample['action']).shape),
        'current_views': len(sample['image']),
        'history_steps': len(sample['stage_history_image']),
        'stage_end_views': len(sample['stage_end_image']),
        'fixed_horizon_views': len(sample['fixed_horizon_image']),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
