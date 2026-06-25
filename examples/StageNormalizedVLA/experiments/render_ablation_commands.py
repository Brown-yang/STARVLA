"""Render train commands from the StageNormalizedVLA ablation manifest."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml


def _dotlist(overrides: dict | None) -> str:
    if not overrides:
        return ""
    parts = []
    for key, value in overrides.items():
        rendered_value = str(value).lower() if isinstance(value, bool) else value
        parts.append(f"--{key} {rendered_value}")
    return " ".join(parts)


def render_commands(
    manifest_path: str | Path,
    *,
    base_config: str | None = None,
    experiment_names: set[str] | None = None,
    annotation_paths: dict[str, str] | None = None,
    bc_checkpoint: str | None = None,
) -> list[str]:
    with open(manifest_path, "r") as f:
        manifest = yaml.safe_load(f)

    by_name = {experiment["name"]: experiment for experiment in manifest["experiments"]}

    def resolve(experiment: dict, stack: tuple[str, ...] = ()) -> dict:
        parent_name = experiment.get("extends")
        if not parent_name:
            return experiment
        if parent_name in stack:
            raise ValueError(f"Cyclic experiment inheritance: {' -> '.join((*stack, parent_name))}")
        if parent_name not in by_name:
            raise KeyError(f"Unknown parent experiment {parent_name!r}")
        parent = resolve(by_name[parent_name], (*stack, experiment["name"]))
        resolved = dict(parent)
        resolved.update(experiment)
        resolved["overrides"] = {
            **(parent.get("overrides", {}) or {}),
            **(experiment.get("overrides", {}) or {}),
        }
        resolved["train_overrides"] = {
            **(parent.get("train_overrides", {}) or {}),
            **(experiment.get("train_overrides", {}) or {}),
        }
        return resolved

    commands = []
    annotation_paths = dict(annotation_paths or {})
    for experiment in manifest["experiments"]:
        if experiment_names and experiment["name"] not in experiment_names:
            continue
        experiment = resolve(experiment)
        overrides = {}
        # Every experiment gets an isolated output directory even when the
        # manifest author forgets to add an explicit run id.
        overrides["run_id"] = experiment["name"]
        overrides.update(experiment.get("overrides", {}) or {})
        overrides.update(experiment.get("train_overrides", {}) or {})
        if bc_checkpoint and overrides.get("trainer.pretrained_checkpoint") == "${BC_CHECKPOINT}":
            overrides["trainer.pretrained_checkpoint"] = bc_checkpoint
        annotation_key = "datasets.vla_data.stage_annotations.path"
        annotation_value = overrides.get(annotation_key)
        if annotation_value in annotation_paths:
            overrides[annotation_key] = annotation_paths[annotation_value]
        command = manifest["command_template"].format(
            train_entry=manifest["train_entry"],
            base_config=base_config or manifest["base_config"],
            dotlist_overrides=_dotlist(overrides),
        )
        commands.append(f"# {experiment['name']}\n{command}".rstrip())
    return commands


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        default="examples/StageNormalizedVLA/experiments/ablation_manifest.yaml",
    )
    parser.add_argument("--base-config", default=None, help="Override the manifest base config, e.g. CALVIN.")
    parser.add_argument(
        "--semantic-annotations",
        default=None,
        help="Replace meta/stage_annotations.jsonl in rendered commands.",
    )
    parser.add_argument(
        "--uniform-annotations",
        default=None,
        help="Replace meta/stage_annotations_uniform.jsonl in rendered commands.",
    )
    parser.add_argument(
        "--coarse-annotations",
        default=None,
        help="Replace meta/stage_annotations_coarse.jsonl in rendered commands.",
    )
    parser.add_argument(
        "--oracle-annotations",
        default=None,
        help="Replace meta/stage_annotations_oracle.jsonl in rendered commands.",
    )
    parser.add_argument(
        "--bc-checkpoint",
        default=None,
        help="Replace ${BC_CHECKPOINT} in SPF experiments with a concrete path.",
    )
    parser.add_argument(
        "--experiment",
        action="append",
        default=[],
        help="Render only this experiment name; repeat to select multiple experiments.",
    )
    args = parser.parse_args(argv)
    print(
        "\n\n".join(
            render_commands(
                args.manifest,
                base_config=args.base_config,
                experiment_names=set(args.experiment) or None,
                bc_checkpoint=args.bc_checkpoint,
                annotation_paths={
                    key: value
                    for key, value in {
                        "meta/stage_annotations.jsonl": args.semantic_annotations,
                        "meta/stage_annotations_uniform.jsonl": args.uniform_annotations,
                        "meta/stage_annotations_coarse.jsonl": args.coarse_annotations,
                        "meta/stage_annotations_oracle.jsonl": args.oracle_annotations,
                    }.items()
                    if value
                },
            )
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
