"""One-batch real QwenStageGR00T forward/backward smoke using a LeRobot sample."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch
from omegaconf import OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from starVLA.dataloader.lerobot_datasets import get_vla_dataset
from starVLA.model.framework.base_framework import build_framework
from starVLA.training.trainer_utils.trainer_tools import TrainerUtils


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--annotations', required=True)
    parser.add_argument('--data-mix', default='libero_goal')
    parser.add_argument('--index', type=int, default=20)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--build-only', action='store_true')
    parser.add_argument('--pretrained-checkpoint', default=None)
    parser.add_argument('--reload-modules', default='action_model')
    parser.add_argument(
        '--backward-stage-action',
        action='store_true',
        help='Freeze the 4B VLM and verify one backward through stage/action modules.',
    )
    parser.add_argument(
        '--spf-plumbing',
        action='store_true',
        help=(
            'Exercise reward weighting and proximal flow against an in-memory '
            'reference snapshot. This validates plumbing only, not pretrained-BC semantics.'
        ),
    )
    args = parser.parse_args(argv)

    cfg = OmegaConf.load(args.config)
    cfg.framework.qwenvl.attn_implementation = 'sdpa'
    cfg.datasets.vla_data.data_root_dir = str(Path(args.data_root).resolve())
    cfg.datasets.vla_data.data_mix = args.data_mix
    cfg.datasets.vla_data.stage_annotations.path = str(Path(args.annotations).resolve())
    cfg.datasets.vla_data.stage_annotations.include_stage_end_image = True
    cfg.datasets.vla_data.fixed_horizon_target.include_target_image = True
    cfg.framework.stage_flow_optimization.enabled = args.spf_plumbing
    if args.spf_plumbing:
        cfg.framework.stage_flow_optimization.reward_warmup_steps = 0
        cfg.framework.stage_flow_optimization.proximal_weight = 0.05

    model = build_framework(cfg)
    if args.pretrained_checkpoint:
        model = TrainerUtils.load_pretrained_backbones(
            model,
            args.pretrained_checkpoint,
            reload_modules=args.reload_modules,
        )
        if hasattr(model, 'initialize_reference_policy'):
            model.initialize_reference_policy(from_pretrained=True)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    print(json.dumps({'event': 'model_built', 'parameters': parameter_count}))
    if args.build_only:
        return 0

    model = model.to(args.device)
    if args.backward_stage_action:
        for parameter in model.qwen_vl_interface.parameters():
            parameter.requires_grad_(False)
        model.train()
    else:
        model.eval()
    dataset = get_vla_dataset(data_cfg=cfg.datasets.vla_data, seed=0)
    sample = dataset[args.index]
    with torch.set_grad_enabled(args.backward_stage_action):
        output = model.forward([sample])
    metrics = {
        key: float(value.detach().float().item())
        for key, value in output.items()
        if torch.is_tensor(value) and value.numel() == 1
    }
    print(json.dumps({'event': 'forward_complete', 'metrics': metrics}, indent=2))
    required = {'action_loss', 'stage_loss', 'stage_tracker_loss', 'stage_dynamics_loss'}
    if args.spf_plumbing:
        required.update({'stage_flow_active', 'stage_flow_weight_mean', 'stage_proximal_loss'})
    missing = sorted(required.difference(metrics))
    if missing:
        raise AssertionError(f'missing real-forward metrics: {missing}')
    if args.backward_stage_action:
        output['action_loss'].backward()
        stage_grad = sum(
            float(parameter.grad.detach().float().norm().item())
            for parameter in model.stage_world_model.parameters()
            if parameter.grad is not None
        )
        action_grad = sum(
            float(parameter.grad.detach().float().norm().item())
            for parameter in model.action_model.parameters()
            if parameter.grad is not None
        )
        if not (stage_grad > 0 and action_grad > 0):
            raise AssertionError(f'non-positive gradients: stage={stage_grad}, action={action_grad}')
        print(json.dumps({'event': 'backward_complete', 'stage_grad_norm_sum': stage_grad, 'action_grad_norm_sum': action_grad}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
