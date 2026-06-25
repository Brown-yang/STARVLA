"""Preflight validation for real StageNormalizedVLA training runs."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _local_path(value: str) -> Path | None:
    expanded = os.path.expandvars(os.path.expanduser(str(value)))
    if expanded.startswith(('./', '../', '/')):
        return Path(expanded)
    return Path(expanded) if Path(expanded).exists() else None


def _annotation_coverage_error(
    dataset_path: Path,
    annotation_path: Path,
    dataset_name: str,
) -> str | None:
    episodes_path = dataset_path / 'meta' / 'episodes.jsonl'
    from starVLA.dataloader.stage_annotations import StageAnnotationIndex

    episode_lengths = {}
    if episodes_path.is_file():
        for line in episodes_path.read_text().splitlines():
            if line.strip():
                record = json.loads(line)
                episode_lengths[str(record['episode_index'])] = int(record['length'])
    else:
        episode_files = sorted((dataset_path / 'meta' / 'episodes').glob('*/*.parquet'))
        if not episode_files:
            return f'cannot verify annotation coverage; missing episode metadata under {dataset_path / "meta"}'
        import pandas as pd

        for episode_file in episode_files:
            frame = pd.read_parquet(episode_file, columns=['episode_index', 'length'])
            for record in frame.to_dict(orient='records'):
                episode_lengths[str(record['episode_index'])] = int(record['length'])
    index = StageAnnotationIndex.from_path(annotation_path, dataset_name=dataset_name)
    grouped: dict[str, list[tuple[int, int]]] = {}
    for annotation in index.annotations():
        grouped.setdefault(str(annotation.trajectory_id), []).append(
            (int(annotation.start), int(annotation.end))
        )

    incomplete = []
    for trajectory_id, length in episode_lengths.items():
        cursor = 0
        for start, end in sorted(grouped.get(trajectory_id, [])):
            if start > cursor:
                break
            cursor = max(cursor, end + 1)
        if cursor < length:
            incomplete.append(trajectory_id)
    if incomplete:
        preview = ', '.join(incomplete[:10])
        suffix = '...' if len(incomplete) > 10 else ''
        return (
            f'stage annotations are incomplete for {len(incomplete)}/{len(episode_lengths)} '
            f'trajectories in {dataset_name}: {preview}{suffix}'
        )
    return None


def check_assets(
    config_path: str | Path,
    *,
    bc_checkpoint: str | Path | None = None,
    require_spf: bool = False,
    mixture_map: dict[str, list[tuple[str, float, str]]] | None = None,
    overrides: dict[str, Any] | None = None,
    require_complete_annotations: bool = False,
) -> dict[str, Any]:
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    for dotted_key, value in (overrides or {}).items():
        target = config
        parts = dotted_key.split('.')
        for part in parts[:-1]:
            target = target.setdefault(part, {})
        target[parts[-1]] = value

    errors: list[str] = []
    warnings: list[str] = []
    framework = config.get('framework', {})
    data_cfg = config.get('datasets', {}).get('vla_data', {})

    base_vlm = framework.get('qwenvl', {}).get('base_vlm')
    if not base_vlm:
        errors.append('framework.qwenvl.base_vlm is missing')
    else:
        model_path = _local_path(str(base_vlm))
        if model_path is not None and not model_path.exists():
            errors.append(f'base VLM path does not exist: {model_path}')
        elif model_path is not None and model_path.is_dir() and (model_path / 'config.json').exists():
            model_config = json.loads((model_path / 'config.json').read_text())
            actual_hidden = model_config.get('text_config', {}).get(
                'hidden_size', model_config.get('hidden_size')
            )
            configured_hidden = framework.get('qwenvl', {}).get('vl_hidden_dim')
            if actual_hidden is not None and configured_hidden is not None:
                if int(actual_hidden) != int(configured_hidden):
                    errors.append(
                        f'configured vl_hidden_dim {configured_hidden} does not match model hidden size {actual_hidden}'
                    )
            index_path = model_path / 'model.safetensors.index.json'
            if index_path.exists():
                weight_index = json.loads(index_path.read_text())
                required_shards = sorted(set(weight_index.get('weight_map', {}).values()))
                missing_shards = [name for name in required_shards if not (model_path / name).is_file()]
                if missing_shards:
                    errors.append(f'model download is incomplete; missing shards: {missing_shards}')
        elif model_path is None:
            warnings.append(f'base VLM is a remote model id and requires Hub/network access: {base_vlm}')

    data_root = Path(os.path.expandvars(os.path.expanduser(str(data_cfg.get('data_root_dir', '')))))
    if not data_root.exists():
        errors.append(f'dataset root does not exist: {data_root}')

    if mixture_map is None:
        try:
            from starVLA.dataloader.gr00t_lerobot.registry import DATASET_NAMED_MIXTURES

            mixture_map = DATASET_NAMED_MIXTURES
        except Exception as exc:
            mixture_map = {}
            errors.append(f'failed to load dataset registry: {exc}')

    mix_name = data_cfg.get('data_mix')
    mixture = mixture_map.get(mix_name) if mixture_map else None
    if not mixture:
        errors.append(f'data_mix is not registered or empty: {mix_name!r}')
    elif data_root.exists():
        annotation_cfg = data_cfg.get('stage_annotations', {}) or {}
        annotation_rel = annotation_cfg.get('path')
        for dataset_name, _, _ in mixture:
            dataset_path = data_root / dataset_name
            if not dataset_path.exists():
                errors.append(f'dataset in mixture is missing: {dataset_path}')
                continue
            if annotation_rel:
                annotation_path = Path(annotation_rel)
                if not annotation_path.is_absolute():
                    annotation_path = dataset_path / annotation_path
                if not annotation_path.exists():
                    errors.append(f'stage annotation file is missing: {annotation_path}')
                elif require_complete_annotations or require_spf:
                    coverage_error = _annotation_coverage_error(
                        dataset_path,
                        annotation_path,
                        dataset_name,
                    )
                    if coverage_error:
                        errors.append(coverage_error)

    if require_spf:
        if not bc_checkpoint:
            errors.append('full SPF requires --bc-checkpoint')
        else:
            checkpoint_path = Path(os.path.expandvars(os.path.expanduser(str(bc_checkpoint))))
            if not checkpoint_path.is_file():
                errors.append(f'BC checkpoint does not exist: {checkpoint_path}')
        fixed_cfg = data_cfg.get('fixed_horizon_target', {}) or {}
        if not fixed_cfg.get('include_target_image', False):
            errors.append('full SPF requires fixed_horizon_target.include_target_image=true')
        action_horizon = int(framework.get('action_model', {}).get('action_horizon', 0))
        target_horizon = int(fixed_cfg.get('horizon', 0))
        if action_horizon != target_horizon:
            errors.append(
                f'dynamics target horizon {target_horizon} does not match action horizon {action_horizon}'
            )

    return {
        'ok': not errors,
        'config': str(config_path),
        'errors': errors,
        'warnings': warnings,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--bc-checkpoint', default=None)
    parser.add_argument('--require-spf', action='store_true')
    parser.add_argument('--require-complete-annotations', action='store_true')
    parser.add_argument(
        '--override',
        action='append',
        default=[],
        help='Apply a YAML-typed dotted override, e.g. datasets.vla_data.fixed_horizon_target.include_target_image=true.',
    )
    args = parser.parse_args(argv)
    overrides = {}
    for item in args.override:
        if '=' not in item:
            parser.error(f'invalid --override {item!r}; expected KEY=VALUE')
        key, raw_value = item.split('=', 1)
        overrides[key] = yaml.safe_load(raw_value)
    result = check_assets(
        args.config,
        bc_checkpoint=args.bc_checkpoint,
        require_spf=args.require_spf,
        require_complete_annotations=args.require_complete_annotations,
        overrides=overrides,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result['ok'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
