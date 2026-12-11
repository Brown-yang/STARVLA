import unittest
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from starVLA.model.modules.world_model.stage_normalized import StageNormalizedWorldModel


def _load_stage_annotation_index():
    path = Path(__file__).resolve().parents[1] / "starVLA" / "dataloader" / "stage_annotations.py"
    spec = importlib.util.spec_from_file_location("_stage_annotations_for_test", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


stage_annotations = _load_stage_annotation_index()
StageAnnotationIndex = stage_annotations.StageAnnotationIndex


def _load_video_llm_annotator():
    path = Path(__file__).resolve().parents[1] / "starVLA" / "dataloader" / "video_llm_stage_annotator.py"
    spec = importlib.util.spec_from_file_location("_video_llm_annotator_for_test", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


video_llm_annotator = _load_video_llm_annotator()


class StageNormalizedWorldModelTest(unittest.TestCase):
    def test_online_tracker_consumes_temporal_latent_history(self):
        torch.manual_seed(3)
        model = StageNormalizedWorldModel(
            latent_dim=8,
            action_dim=3,
            action_horizon=4,
            num_stages=4,
            hidden_dim=16,
            action_conditioning=False,
        )
        current = torch.randn(2, 8)
        history = torch.randn(2, 3, 8)
        out = model(current, stage_history_latents=history)
        self.assertEqual(out.stage_logits.shape, (2, 4))
        self.assertEqual(out.stage_ids.shape, (2,))

        with self.assertRaisesRegex(ValueError, "latent dim"):
            model(current, stage_history_latents=torch.randn(2, 3, 7))

    def test_tracker_prediction_can_replace_oracle_stage_during_training(self):
        torch.manual_seed(4)
        model = StageNormalizedWorldModel(
            latent_dim=8,
            action_dim=3,
            action_horizon=4,
            num_stages=4,
            hidden_dim=16,
            action_conditioning=False,
            stage_teacher_forcing_ratio=0.0,
        )
        model.train()
        current = torch.randn(2, 8)
        oracle_ids = torch.tensor([3, 3])
        out = model(current, stage_ids=oracle_ids)
        predicted_ids = out.stage_logits.argmax(dim=-1)
        self.assertTrue(torch.equal(out.stage_ids, predicted_ids))
        self.assertIsNotNone(out.stage_tracker_loss)

    def test_stage_confidence_weights_tracker_and_transition_losses(self):
        torch.manual_seed(5)
        model = StageNormalizedWorldModel(
            latent_dim=8,
            action_dim=3,
            action_horizon=4,
            num_stages=4,
            hidden_dim=16,
            action_conditioning=False,
        )
        current = torch.randn(2, 8)
        targets = torch.randn(2, 8)
        stage_ids = torch.tensor([1, 2])
        out = model(
            current,
            stage_ids=stage_ids,
            target_goal_latent=targets,
            supervision_weights=torch.tensor([1.0, 0.0]),
        )
        expected_stage = F.mse_loss(out.predicted_delta[0], out.target_delta[0])
        expected_tracker = F.cross_entropy(out.stage_logits[:1].float(), stage_ids[:1])
        self.assertTrue(torch.allclose(out.stage_loss, expected_stage))
        self.assertTrue(torch.allclose(out.stage_tracker_loss, expected_tracker))

    def test_stage_goal_does_not_leak_demonstration_actions(self):
        torch.manual_seed(0)
        model = StageNormalizedWorldModel(
            latent_dim=8,
            action_dim=3,
            action_horizon=4,
            num_stages=4,
            hidden_dim=16,
            action_conditioning=True,
        )
        current = torch.randn(2, 8)
        stage_ids = torch.tensor([1, 1])
        actions_a = torch.zeros(2, 4, 3)
        actions_b = torch.ones(2, 4, 3)

        out_a = model(current, actions=actions_a, stage_ids=stage_ids)
        out_b = model(current, actions=actions_b, stage_ids=stage_ids)

        self.assertTrue(torch.equal(out_a.predicted_goal, out_b.predicted_goal))
        self.assertFalse(torch.equal(out_a.predicted_next, out_b.predicted_next))

    def test_stage_label_only_condition_does_not_use_predicted_goal(self):
        torch.manual_seed(6)
        model = StageNormalizedWorldModel(
            latent_dim=8,
            action_dim=3,
            action_horizon=4,
            num_stages=4,
            hidden_dim=16,
            action_conditioning=False,
            condition_mode="stage_label",
        )
        model.eval()
        stage_ids = torch.tensor([2, 2])
        out_a = model(torch.zeros(2, 8), stage_ids=stage_ids)
        out_b = model(torch.ones(2, 8), stage_ids=stage_ids)
        self.assertTrue(torch.equal(out_a.stage_tokens, out_b.stage_tokens))
        self.assertFalse(torch.equal(out_a.predicted_goal, out_b.predicted_goal))

    def test_fixed_horizon_capacity_control_can_disable_stage_condition(self):
        torch.manual_seed(7)
        model = StageNormalizedWorldModel(
            latent_dim=8,
            action_dim=3,
            action_horizon=4,
            num_stages=4,
            hidden_dim=16,
            action_conditioning=False,
            use_stage_condition=False,
        )
        model.eval()
        current = torch.randn(2, 8)
        out_a = model(current, stage_ids=torch.tensor([0, 0]))
        out_b = model(current, stage_ids=torch.tensor([3, 3]))
        self.assertTrue(torch.equal(out_a.predicted_delta, out_b.predicted_delta))
        self.assertTrue(torch.equal(out_a.stage_tokens, out_b.stage_tokens))

    def test_action_dynamics_has_its_own_target_and_reward(self):
        torch.manual_seed(1)
        model = StageNormalizedWorldModel(
            latent_dim=8,
            action_dim=3,
            action_horizon=4,
            num_stages=4,
            hidden_dim=16,
            action_conditioning=True,
        )
        current = torch.randn(2, 8)
        out = model(
            current,
            actions=torch.randn(2, 4, 3),
            stage_ids=torch.tensor([0, 1]),
            target_goal_latent=torch.randn(2, 8),
            action_target_latent=torch.randn(2, 8),
        )
        self.assertIsNotNone(out.dynamics_loss)
        self.assertIsNotNone(out.predicted_next)
        self.assertEqual(out.progress_reward.shape, (2,))

    def test_missing_annotation_mask_excludes_stage_supervision(self):
        torch.manual_seed(2)
        model = StageNormalizedWorldModel(
            latent_dim=8,
            action_dim=3,
            action_horizon=4,
            num_stages=4,
            hidden_dim=16,
            action_conditioning=True,
        )
        current = torch.randn(2, 8)
        out = model(
            current,
            actions=torch.randn(2, 4, 3),
            stage_ids=torch.tensor([1, 3]),
            target_goal_latent=torch.randn(2, 8),
            supervision_mask=torch.tensor([True, False]),
        )
        expected = F.mse_loss(out.predicted_delta[:1], out.target_delta[:1])
        self.assertTrue(torch.allclose(out.stage_loss, expected))
        self.assertIsNotNone(out.stage_tracker_loss)

    def test_predicts_stage_goal_tokens_and_loss(self):
        model = StageNormalizedWorldModel(
            latent_dim=8,
            action_dim=3,
            action_horizon=4,
            num_stages=5,
            hidden_dim=16,
            num_stage_tokens=2,
        )
        current = torch.randn(2, 8)
        actions = torch.randn(2, 4, 3)
        target = current + 0.5
        stage_ids = torch.tensor([1, 3])

        out = model(
            current_latent=current,
            actions=actions,
            stage_ids=stage_ids,
            target_goal_latent=target,
            action_target_latent=target,
        )

        self.assertEqual(out.predicted_delta.shape, (2, 8))
        self.assertEqual(out.predicted_goal.shape, (2, 8))
        self.assertEqual(out.stage_tokens.shape, (2, 2, 8))
        self.assertEqual(out.stage_ids.shape, (2,))
        self.assertIsNotNone(out.stage_logits)
        self.assertIsNotNone(out.stage_tracker_loss)
        self.assertIsNotNone(out.stage_loss)
        self.assertEqual(out.progress_reward.shape, (2,))

    def test_predicts_stage_ids_when_labels_are_absent(self):
        model = StageNormalizedWorldModel(
            latent_dim=8,
            action_dim=3,
            action_horizon=4,
            num_stages=5,
            hidden_dim=16,
            action_conditioning=False,
        )
        out = model(current_latent=torch.randn(2, 8))
        self.assertEqual(out.stage_ids.shape, (2,))
        self.assertIsNotNone(out.stage_logits)
        self.assertIsNone(out.stage_tracker_loss)

    def test_action_conditioning_can_be_disabled_for_ablation(self):
        model = StageNormalizedWorldModel(
            latent_dim=8,
            action_dim=3,
            action_horizon=4,
            num_stages=5,
            hidden_dim=16,
            action_conditioning=False,
        )
        out = model(current_latent=torch.randn(2, 8), stage_ids=torch.tensor([0, 1]))
        self.assertEqual(out.stage_tokens.shape, (2, 1, 8))


class QwenStageGR00TRegistryTest(unittest.TestCase):
    def test_framework_registers_without_instantiating_backbone(self):
        try:
            from starVLA.model.tools import FRAMEWORK_REGISTRY
            import starVLA.model.framework.VLM4A.QwenStageGR00T  # noqa: F401
        except ModuleNotFoundError as exc:
            self.skipTest(f"Optional project dependency not installed: {exc.name}")

        self.assertIn("QwenStageGR00T", FRAMEWORK_REGISTRY._registry)


class StageAnnotationIndexTest(unittest.TestCase):
    def test_video_llm_resume_detects_completed_trajectories(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "stages.jsonl"
            output.write_text(
                json.dumps({"trajectory_id": 4, "start": 0, "end": 3})
                + "\n"
                + json.dumps({"trajectory_id": "5", "start": 0, "end": 2})
                + "\n"
            )
            self.assertEqual(
                video_llm_annotator.completed_trajectory_ids(output),
                {"4", "5"},
            )
            self.assertEqual(
                video_llm_annotator.completed_trajectory_ids(
                    output,
                    trajectory_lengths={"4": 4, "5": 4},
                ),
                {"4"},
            )

    def test_video_llm_resume_preserves_stage_id_mapping(self):
        records = [
            {"trajectory_id": 1, "stage": "approach", "stage_id": 0},
            {"trajectory_id": 1, "stage": "custom_reorient", "stage_id": 6},
        ]
        self.assertEqual(
            video_llm_annotator.existing_stage_name_to_id(records),
            {"approach": 0, "custom_reorient": 6},
        )
        with self.assertRaisesRegex(ValueError, "maps to both"):
            video_llm_annotator.existing_stage_name_to_id(
                records + [{"trajectory_id": 2, "stage": "other", "stage_id": 6}]
            )

    def test_video_llm_json_maps_normalized_boundaries_to_robot_steps(self):
        payload = video_llm_annotator.extract_json_payload(
            'result: {"stages": [{"stage": "approach", "start_fraction": 0.0, '
            '"end_fraction": 0.25, "confidence": 0.8}, {"stage": "grasp", '
            '"start_fraction": 0.25, "end_fraction": 1.0}]} end'
        )
        annotations = video_llm_annotator.normalized_stages_to_annotations(
            payload,
            trajectory_id=7,
            num_steps=101,
            stage_name_to_id={"approach": 0, "grasp": 1},
        )
        self.assertEqual([(ann.start, ann.end) for ann in annotations], [(0, 25), (26, 100)])
        self.assertAlmostEqual(annotations[0].confidence, 0.8)

    def test_video_llm_rejects_empty_stage_list(self):
        with self.assertRaisesRegex(ValueError, "no stage segments"):
            video_llm_annotator.normalized_stages_to_annotations(
                {"stages": []},
                trajectory_id=125,
                num_steps=75,
                stage_name_to_id={"approach": 0},
            )

    def test_video_llm_samples_embedded_parquet_images(self):
        try:
            import pandas as pd
        except ModuleNotFoundError as exc:
            self.skipTest(f"Optional parquet dependency missing: {exc.name}")
        from io import BytesIO
        from PIL import Image

        with tempfile.TemporaryDirectory() as tmpdir:
            parquet_path = Path(tmpdir) / "episode.parquet"
            encoded = []
            for value in (20, 80, 140, 220):
                image = Image.new("RGB", (4, 4), (value, 0, 0))
                buffer = BytesIO()
                image.save(buffer, format="PNG")
                encoded.append({"bytes": buffer.getvalue(), "path": None})
            pd.DataFrame({"observation.images.front": encoded}).to_parquet(parquet_path)
            frames = video_llm_annotator.sample_parquet_frames(
                parquet_path,
                image_key="observation.images.front",
                row_start=1,
                row_end=4,
                num_frames=2,
            )
            self.assertEqual([frame.getpixel((0, 0))[0] for frame in frames], [80, 220])

    def test_timestamp_boundaries_require_explicit_fps_and_align_to_steps(self):
        records = [
            {
                "trajectory_id": 3,
                "timestamp_start": 1.25,
                "timestamp_end": 2.0,
                "stage": "grasp",
            }
        ]
        with self.assertRaisesRegex(ValueError, "video_fps"):
            StageAnnotationIndex(records)

        index = StageAnnotationIndex(records, video_fps=20.0)
        ann = index.annotations()[0]
        self.assertEqual((ann.start, ann.end), (25, 40))

    def test_smooths_short_isolated_label_flip(self):
        records = [
            {"trajectory_id": 1, "start": 0, "end": 4, "stage": "approach", "stage_id": 0},
            {"trajectory_id": 1, "start": 5, "end": 5, "stage": "grasp", "stage_id": 1},
            {"trajectory_id": 1, "start": 6, "end": 9, "stage": "approach", "stage_id": 0},
        ]
        index = StageAnnotationIndex(records, smooth_label_flips=1)
        annotations = index.annotations()
        self.assertEqual(len(annotations), 1)
        self.assertEqual((annotations[0].start, annotations[0].end, annotations[0].stage_id), (0, 9, 0))

    def test_lookup_stage_record_and_sample_fields(self):
        index = StageAnnotationIndex(
            [
                {
                    "dataset": "demo",
                    "trajectory_id": 7,
                    "start": 3,
                    "end": 9,
                    "stage": "grasp",
                    "confidence": 0.9,
                }
            ],
            dataset_name="demo",
            stage_name_to_id={"approach": 0, "grasp": 2},
        )

        fields = index.to_sample_fields(7, 5)
        self.assertEqual(fields["stage_id"], 2)
        self.assertEqual(fields["stage_name"], "grasp")
        self.assertEqual(fields["stage_end_index"], 9)
        self.assertEqual(index.to_sample_fields(7, 10), {})

    def test_filters_low_confidence_annotations(self):
        index = StageAnnotationIndex(
            [
                {
                    "trajectory_id": 1,
                    "start_index": 0,
                    "end_index": 4,
                    "stage_name": "approach",
                    "confidence": 0.1,
                }
            ],
            confidence_threshold=0.5,
        )
        self.assertEqual(index.to_sample_fields(1, 2), {})

    def test_cli_converts_videollm_records_to_canonical_jsonl(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            src = Path(tmpdir) / "raw.json"
            dst = Path(tmpdir) / "stage_annotations.jsonl"
            src.write_text(
                json.dumps(
                    {
                        "annotations": [
                            {
                                "dataset": "demo",
                                "episode_index": 3,
                                "segments": [
                                    {
                                        "t_start": 2,
                                        "t_end": 5,
                                        "K": "contact",
                                        "c": 0.8,
                                        "e": "the gripper touches the block",
                                    }
                                ],
                            }
                        ]
                    }
                )
            )

            code = stage_annotations.main(
                [
                    "--input",
                    str(src),
                    "--output",
                    str(dst),
                    "--dataset-name",
                    "demo",
                    "--stage-map",
                    "contact=1",
                ]
            )

            self.assertEqual(code, 0)
            records = [json.loads(line) for line in dst.read_text().splitlines()]
            self.assertEqual(records[0]["trajectory_id"], 3)
            self.assertEqual(records[0]["start"], 2)
            self.assertEqual(records[0]["end"], 5)
            self.assertEqual(records[0]["stage_id"], 1)
            self.assertEqual(records[0]["stage"], "contact")

    def test_generates_uniform_stage_source_ablation_annotations(self):
        lengths = {"1": (1, 10)}
        stages = [(0, "approach"), (1, "grasp")]

        annotations = stage_annotations.generate_partition_annotations(
            lengths,
            stage_sequence=stages,
            evidence_prefix="uniform",
        )

        self.assertEqual(len(annotations), 2)
        self.assertEqual((annotations[0].start, annotations[0].end), (0, 4))
        self.assertEqual((annotations[1].start, annotations[1].end), (5, 9))
        self.assertEqual(stage_annotations.validate_non_overlapping(annotations), [])

    def test_cli_generates_coarse_stage_source_ablation_annotations(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            src = Path(tmpdir) / "trajectory_lengths.json"
            dst = Path(tmpdir) / "coarse_annotations.jsonl"
            src.write_text(
                json.dumps(
                    {
                        "trajectories": [
                            {
                                "dataset": "demo",
                                "trajectory_id": 5,
                                "num_steps": 10,
                            }
                        ]
                    }
                )
            )

            code = stage_annotations.main(
                [
                    "--source",
                    "coarse",
                    "--input",
                    str(src),
                    "--output",
                    str(dst),
                    "--dataset-name",
                    "demo",
                    "--stage-map",
                    "move=0",
                    "--stage-map",
                    "interact=1",
                    "--stage-map",
                    "release=2",
                    "--coarse-ratio",
                    "0.5",
                    "--coarse-ratio",
                    "0.3",
                    "--coarse-ratio",
                    "0.2",
                ]
            )

            self.assertEqual(code, 0)
            records = [json.loads(line) for line in dst.read_text().splitlines()]
            self.assertEqual([record["stage"] for record in records], ["move", "interact", "release"])
            self.assertEqual([(record["start"], record["end"]) for record in records], [(0, 4), (5, 7), (8, 9)])
            self.assertEqual({record["dataset"] for record in records}, {"demo"})

    def test_cli_exports_trajectory_lengths_from_lerobot_episode_metadata(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            dataset_dir = Path(tmpdir) / "demo_dataset"
            meta_dir = dataset_dir / "meta"
            meta_dir.mkdir(parents=True)
            (meta_dir / "episodes.jsonl").write_text(
                "\n".join(
                    [
                        json.dumps({"episode_index": 0, "length": 12}),
                        json.dumps({"episode_index": 1, "length": 7}),
                    ]
                )
            )
            out = Path(tmpdir) / "trajectory_lengths.json"

            code = stage_annotations.main(
                [
                    "--source",
                    "lengths",
                    "--input",
                    str(dataset_dir),
                    "--output",
                    str(out),
                    "--dataset-name",
                    "demo_dataset",
                ]
            )

            self.assertEqual(code, 0)
            payload = json.loads(out.read_text())
            self.assertEqual(len(payload["trajectories"]), 2)
            self.assertEqual(payload["trajectories"][0]["trajectory_id"], 0)
            self.assertEqual(payload["trajectories"][0]["num_steps"], 12)
            self.assertEqual(payload["trajectories"][0]["dataset"], "demo_dataset")


class StageNormalizedVLAExperimentManifestTest(unittest.TestCase):
    def test_lerobot_version_normalization_accepts_v2_minor_and_v3(self):
        from starVLA.dataloader.gr00t_lerobot.datasets import (
            _build_stats_cache_config,
            _normalize_lerobot_version,
        )

        self.assertEqual(_normalize_lerobot_version("v2.1"), "v2.0")
        self.assertEqual(_normalize_lerobot_version("v3.0"), "v3.0")
        with self.assertRaisesRegex(ValueError, "Unsupported LeRobot"):
            _normalize_lerobot_version("v4.0")
        with tempfile.TemporaryDirectory() as tmpdir:
            first = Path(tmpdir) / "file-000.parquet"
            second = Path(tmpdir) / "file-001.parquet"
            first.write_bytes(b"first")
            one_file = _build_stats_cache_config("abs", [first])
            second.write_bytes(b"second")
            two_files = _build_stats_cache_config("abs", [first, second])
            self.assertNotEqual(one_file, two_files)

    def test_rlbench_modality_preparation_validates_ee_action_schema(self):
        script_path = (
            Path(__file__).resolve().parents[1]
            / "examples"
            / "StageNormalizedVLA"
            / "experiments"
            / "prepare_rlbench_lerobot.py"
        )
        spec = importlib.util.spec_from_file_location("_prepare_rlbench_for_test", script_path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "rlbench_pick_and_lift"
            (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
            (root / "meta" / "episodes" / "chunk-000" / "file-000.parquet").write_bytes(b"meta")
            features = {
                "action.ee": {"shape": [8]},
                "observation.state.ee": {"shape": [8]},
                "observation.images.front": {"shape": [256, 256, 3]},
                "observation.images.wrist": {"shape": [256, 256, 3]},
            }
            (root / "meta" / "info.json").write_text(
                json.dumps(
                    {
                        "codebase_version": "v3.0",
                        "total_episodes": 50,
                        "total_frames": 100,
                        "features": features,
                    }
                )
            )
            summary = module.prepare_dataset(root)
            modality = json.loads((root / "meta" / "modality.json").read_text())
            self.assertEqual(summary["episodes"], 50)
            self.assertEqual(modality["action"]["rotation"]["rotation_type"], "quaternion")
            self.assertEqual(modality["action"]["position"]["original_key"], "action.ee")

    def test_parallel_annotation_merge_remaps_stage_ids_and_requires_coverage(self):
        script_path = (
            Path(__file__).resolve().parents[1]
            / "examples"
            / "StageNormalizedVLA"
            / "experiments"
            / "parallel_video_llm_stage_annotation.py"
        )
        spec = importlib.util.spec_from_file_location("_parallel_stage_annotation_for_test", script_path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        records = [
            {"trajectory_id": 0, "start": 0, "end": 1, "stage": "approach", "stage_id": 9},
            {"trajectory_id": 0, "start": 2, "end": 3, "stage": "novel", "stage_id": 9},
            {"trajectory_id": 1, "start": 1, "end": 2, "stage": "grasp", "stage_id": 2},
        ]
        complete = module.complete_records_by_trajectory(records, {"0": 4, "1": 3})
        self.assertEqual(set(complete), {"0"})
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "merged.jsonl"
            mapping = module.remap_and_write(complete, output)
            merged = [json.loads(line) for line in output.read_text().splitlines()]
            self.assertEqual(mapping["approach"], 0)
            self.assertEqual(mapping["novel"], 6)
            self.assertEqual([row["stage_id"] for row in merged], [0, 6])

    def test_builds_video_annotation_manifest_from_lerobot_metadata(self):
        script_path = (
            Path(__file__).resolve().parents[1]
            / "examples"
            / "StageNormalizedVLA"
            / "experiments"
            / "build_stage_annotation_manifest.py"
        )
        spec = importlib.util.spec_from_file_location("_stage_manifest_for_test", script_path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "dataset"
            (root / "meta").mkdir(parents=True)
            video_dir = root / "videos" / "chunk-000" / "observation.images.image"
            video_dir.mkdir(parents=True)
            (video_dir / "episode_000003.mp4").write_bytes(b"video")
            (root / "meta" / "info.json").write_text(
                json.dumps(
                    {
                        "chunks_size": 1000,
                        "video_path": (
                            "videos/chunk-{episode_chunk:03d}/{video_key}/"
                            "episode_{episode_index:06d}.mp4"
                        ),
                        "features": {"observation.images.image": {"dtype": "video"}},
                    }
                )
            )
            (root / "meta" / "episodes.jsonl").write_text(
                json.dumps(
                    {
                        "episode_index": 3,
                        "tasks": ["put the bowl on the plate"],
                        "length": 112,
                    }
                )
                + "\n"
            )

            records = module.build_manifest_records(root)
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["trajectory_id"], 3)
            self.assertEqual(records[0]["instruction"], "put the bowl on the plate")
            self.assertEqual(records[0]["num_steps"], 112)
            self.assertTrue(records[0]["video_path"].endswith("episode_000003.mp4"))

    def test_builds_image_parquet_manifest_from_lerobot_v3_metadata(self):
        try:
            import pandas as pd
        except ModuleNotFoundError as exc:
            self.skipTest(f"Optional parquet dependency missing: {exc.name}")
        script_path = (
            Path(__file__).resolve().parents[1]
            / "examples"
            / "StageNormalizedVLA"
            / "experiments"
            / "build_stage_annotation_manifest.py"
        )
        spec = importlib.util.spec_from_file_location("_stage_manifest_v3_for_test", script_path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "rlbench"
            episodes_dir = root / "meta" / "episodes" / "chunk-000"
            data_dir = root / "data" / "chunk-000"
            episodes_dir.mkdir(parents=True)
            data_dir.mkdir(parents=True)
            (root / "meta" / "info.json").write_text(
                json.dumps(
                    {
                        "codebase_version": "v3.0",
                        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
                        "features": {"observation.images.front": {"dtype": "image"}},
                    }
                )
            )
            pd.DataFrame(
                [
                    {
                        "episode_index": 2,
                        "tasks": ["lift the block"],
                        "length": 4,
                        "data/chunk_index": 0,
                        "data/file_index": 0,
                        "dataset_from_index": 10,
                        "dataset_to_index": 14,
                    }
                ]
            ).to_parquet(episodes_dir / "file-000.parquet")
            (data_dir / "file-000.parquet").write_bytes(b"data")
            records = module.build_manifest_records(
                root,
                video_key="observation.images.front",
            )
            self.assertEqual(records[0]["row_start"], 0)
            self.assertEqual(records[0]["row_end"], 4)
            self.assertEqual(records[0]["instruction"], "lift the block")
            self.assertTrue(records[0]["parquet_path"].endswith("file-000.parquet"))

    def test_runtime_asset_preflight_validates_full_spf_inputs(self):
        script_path = (
            Path(__file__).resolve().parents[1]
            / "examples"
            / "StageNormalizedVLA"
            / "experiments"
            / "check_runtime_assets.py"
        )
        spec = importlib.util.spec_from_file_location("_stage_preflight_for_test", script_path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            model_dir = root / "model"
            dataset_dir = root / "data" / "demo"
            annotation = dataset_dir / "meta" / "stages.jsonl"
            checkpoint = root / "bc.pt"
            model_dir.mkdir()
            annotation.parent.mkdir(parents=True)
            annotation.write_text(
                json.dumps(
                    {
                        "trajectory_id": 0,
                        "start": 0,
                        "end": 3,
                        "stage": "approach",
                        "stage_id": 0,
                        "dataset": "demo",
                    }
                )
                + "\n"
            )
            (dataset_dir / "meta" / "episodes.jsonl").write_text(
                json.dumps({"episode_index": 0, "length": 4}) + "\n"
            )
            checkpoint.write_bytes(b"checkpoint")
            config = root / "config.yaml"
            config.write_text(
                f"""
framework:
  qwenvl:
    base_vlm: {model_dir}
  action_model:
    action_horizon: 8
datasets:
  vla_data:
    data_root_dir: {root / 'data'}
    data_mix: demo_mix
    stage_annotations:
      path: meta/stages.jsonl
    fixed_horizon_target:
      horizon: 8
      include_target_image: true
"""
            )
            result = module.check_assets(
                config,
                bc_checkpoint=checkpoint,
                require_spf=True,
                mixture_map={"demo_mix": [("demo", 1.0, "robot")]},
            )
            self.assertTrue(result["ok"], result["errors"])

            missing_bc = module.check_assets(
                config,
                require_spf=True,
                mixture_map={"demo_mix": [("demo", 1.0, "robot")]},
            )
            self.assertFalse(missing_bc["ok"])
            self.assertTrue(any("bc-checkpoint" in error for error in missing_bc["errors"]))

            annotation.write_text(
                json.dumps(
                    {
                        "trajectory_id": 0,
                        "start": 1,
                        "end": 3,
                        "stage": "approach",
                        "stage_id": 0,
                        "dataset": "demo",
                    }
                )
                + "\n"
            )
            incomplete = module.check_assets(
                config,
                bc_checkpoint=checkpoint,
                require_spf=True,
                mixture_map={"demo_mix": [("demo", 1.0, "robot")]},
            )
            self.assertFalse(incomplete["ok"])
            self.assertTrue(any("annotations are incomplete" in error for error in incomplete["errors"]))

    def test_ablation_manifest_renders_commands(self):
        try:
            import yaml  # noqa: F401
        except ModuleNotFoundError as exc:
            self.skipTest(f"Optional YAML dependency not installed: {exc.name}")

        script_path = (
            Path(__file__).resolve().parents[1]
            / "examples"
            / "StageNormalizedVLA"
            / "experiments"
            / "render_ablation_commands.py"
        )
        spec = importlib.util.spec_from_file_location("_render_stage_commands_for_test", script_path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)

        manifest_path = script_path.with_name("ablation_manifest.yaml")
        commands = module.render_commands(manifest_path)
        self.assertTrue(all("--run_id " in command for command in commands))
        full_spf = next(command for command in commands if command.startswith("# stage_normalized_wm_full_spf"))
        self.assertIn("--trainer.pretrained_checkpoint ${BC_CHECKPOINT}", full_spf)
        self.assertIn("--datasets.vla_data.fixed_horizon_target.include_target_image true", full_spf)
        self.assertGreaterEqual(len(commands), 5)
        rendered = "\n".join(commands)
        self.assertIn("stage_normalized_wm_full_spf", rendered)
        self.assertIn("--framework.stage_flow_optimization.enabled true", rendered)
        self.assertIn("PYTHONPATH=$PWD${PYTHONPATH:+:$PYTHONPATH}", rendered)
        self.assertIn(
            "--config_yaml examples/StageNormalizedVLA/train_files/"
            "starvla_stage_gr00t_libero_qwen25_published_bc.yaml",
            rendered,
        )

        calvin_commands = module.render_commands(
            manifest_path,
            base_config="examples/StageNormalizedVLA/train_files/starvla_stage_gr00t_calvin.yaml",
            experiment_names={"stage_normalized_wm_full_spf"},
        )
        self.assertEqual(len(calvin_commands), 1)
        self.assertIn("starvla_stage_gr00t_calvin.yaml", calvin_commands[0])

        concrete_spf = module.render_commands(
            manifest_path,
            experiment_names={"stage_normalized_wm_full_spf"},
            bc_checkpoint="/models/bc.pt",
        )[0]
        self.assertIn("--trainer.pretrained_checkpoint /models/bc.pt", concrete_spf)
        self.assertNotIn("${BC_CHECKPOINT}", concrete_spf)

        sweep = module.render_commands(manifest_path, experiment_names={"spf_beta_05"})
        self.assertEqual(len(sweep), 1)
        self.assertIn("--framework.stage_flow_optimization.enabled true", sweep[0])
        self.assertIn("--framework.stage_flow_optimization.beta 0.5", sweep[0])
        self.assertIn("--trainer.pretrained_checkpoint ${BC_CHECKPOINT}", sweep[0])

        local_annotations = module.render_commands(
            manifest_path,
            experiment_names={"stage_normalized_wm", "uniform_stage_source"},
            annotation_paths={
                "meta/stage_annotations.jsonl": "/tmp/semantic.jsonl",
                "meta/stage_annotations_uniform.jsonl": "/tmp/uniform.jsonl",
            },
        )
        self.assertIn("/tmp/semantic.jsonl", local_annotations[0])
        self.assertIn("/tmp/uniform.jsonl", local_annotations[1])

    def test_latent_quality_analysis_writes_schema(self):
        script_path = (
            Path(__file__).resolve().parents[1]
            / "examples"
            / "StageNormalizedVLA"
            / "experiments"
            / "analyze_latent_quality.py"
        )
        spec = importlib.util.spec_from_file_location("_latent_quality_for_test", script_path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)

        with tempfile.TemporaryDirectory() as tmpdir:
            src = Path(tmpdir) / "latents.csv"
            dst = Path(tmpdir) / "latent_quality.csv"
            src.write_text(
                "\n".join(
                    [
                        "experiment,seed,checkpoint,config,target_type,stage_name,z_0,z_1",
                        "stage_normalized_wm,0,ckpt.pt,cfg.yaml,stage_completion,approach,0.0,0.0",
                        "stage_normalized_wm,0,ckpt.pt,cfg.yaml,stage_completion,approach,0.1,0.0",
                        "stage_normalized_wm,0,ckpt.pt,cfg.yaml,stage_completion,grasp,5.0,5.0",
                        "stage_normalized_wm,0,ckpt.pt,cfg.yaml,stage_completion,grasp,5.1,5.0",
                    ]
                )
            )

            rows = module.summarize_latent_quality(src)
            module.write_rows(rows, dst)

            output = dst.read_text()
            self.assertIn("silhouette_score", output)
            self.assertIn("approach", output)
            self.assertIn("grasp", output)

    def test_latent_artifact_writer_feeds_quality_analysis(self):
        writer_path = (
            Path(__file__).resolve().parents[1]
            / "starVLA"
            / "training"
            / "trainer_utils"
            / "latent_artifacts.py"
        )
        writer_spec = importlib.util.spec_from_file_location("_latent_artifacts_for_test", writer_path)
        writer_module = importlib.util.module_from_spec(writer_spec)
        sys.modules[writer_spec.name] = writer_module
        writer_spec.loader.exec_module(writer_module)

        analyzer_path = (
            Path(__file__).resolve().parents[1]
            / "examples"
            / "StageNormalizedVLA"
            / "experiments"
            / "analyze_latent_quality.py"
        )
        analyzer_spec = importlib.util.spec_from_file_location("_latent_quality_writer_test", analyzer_path)
        analyzer_module = importlib.util.module_from_spec(analyzer_spec)
        sys.modules[analyzer_spec.name] = analyzer_module
        analyzer_spec.loader.exec_module(analyzer_module)

        with tempfile.TemporaryDirectory() as tmpdir:
            artifact = Path(tmpdir) / "latents.csv"
            writer_module.append_latent_transition_rows(
                output_path=artifact,
                vectors=torch.tensor([[0.0, 0.0], [0.1, 0.0], [5.0, 5.0], [5.1, 5.0]]),
                stage_names=["approach", "approach", "grasp", "grasp"],
                experiment="stage_normalized_wm",
                seed=0,
                target_type="stage_completion",
            )
            rows = analyzer_module.summarize_latent_quality(artifact)
            self.assertEqual({row["stage_name"] for row in rows}, {"approach", "grasp"})

    def test_stage_goal_similarity_uses_only_matching_task_stage_pairs(self):
        script_path = (
            Path(__file__).resolve().parents[1]
            / "examples"
            / "StageNormalizedVLA"
            / "experiments"
            / "analyze_stage_goal_similarity.py"
        )
        spec = importlib.util.spec_from_file_location("_stage_goal_similarity_test", script_path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)

        with tempfile.TemporaryDirectory() as tmpdir:
            artifact = Path(tmpdir) / "records.npz"
            np.savez(
                artifact,
                predicted_goal=np.asarray([[1, 0], [0.9, 0.1], [0, 1], [0.1, 0.9]], dtype=float),
                action_chunk=np.asarray([[0, 0], [0.1, 0], [1, 1], [0.9, 1]], dtype=float),
                true_stage_end=np.asarray([[1, 0], [1, 0], [0, 1], [0, 1]], dtype=float),
                task=np.asarray(["task-a", "task-a", "task-b", "task-b"]),
                stage=np.asarray(["grasp", "grasp", "release", "release"]),
            )
            rows, summary = module.analyze(artifact, max_pairs=100, seed=4)
            self.assertEqual(len(rows), 2)
            self.assertEqual(summary["candidate_pairs"], 2)
            self.assertTrue(all(row["task"] in {"task-a", "task-b"} for row in rows))
            self.assertTrue(all(row["left_index"] // 2 == row["right_index"] // 2 for row in rows))

            rollout = Path(tmpdir) / "rollout.jsonl"
            rollout.write_text(
                json.dumps(
                    {
                        "event": "stage_prediction",
                        "task_id": 0,
                        "predicted_stage_goal": [1.0, 0.0],
                        "subsequent_action_chunk": [[0.0, 0.0]],
                    }
                )
                + "\n"
            )
            with self.assertRaisesRegex(ValueError, "aligned rollout oracle fields"):
                module.analyze(rollout)

    def test_flow_stability_curve_requires_complete_deterministic_grid(self):
        script_path = (
            Path(__file__).resolve().parents[1]
            / "examples"
            / "StageNormalizedVLA"
            / "experiments"
            / "build_flow_stability_curve.py"
        )
        spec = importlib.util.spec_from_file_location("_flow_stability_curve_test", script_path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as tmpdir:
            artifact = Path(tmpdir) / "episodes.jsonl"
            records = []
            seed = 42
            for task in range(10):
                episode_seed = seed * 1_000_000 + task * 10_000
                records.append(
                    {
                        "event": "episode_result",
                        "seed": seed,
                        "task_id": task,
                        "episode_index": 0,
                        "success": task % 2 == 0,
                        "episode_inference_seed_base": episode_seed,
                        "simulator_episode_seed": episode_seed,
                        "use_ddim": True,
                        "num_ddim_steps": 10,
                        "action_ensemble": False,
                        "action_ensemble_horizon": 3,
                        "max_policy_steps": 300,
                        "stabilization_steps": 10,
                    }
                )
            artifact.write_text("".join(json.dumps(record) + "\n" for record in records))
            row = module.summarize(
                artifact, method="full", seed=seed, step=20000, max_step=100000, trials=1
            )
            self.assertEqual(row["success_rate"], "0.500000")
            self.assertEqual(row["training_progress"], "0.200000")

    def test_annotation_quality_analysis_writes_summary(self):
        script_path = (
            Path(__file__).resolve().parents[1]
            / "examples"
            / "StageNormalizedVLA"
            / "experiments"
            / "analyze_annotation_quality.py"
        )
        spec = importlib.util.spec_from_file_location("_annotation_quality_for_test", script_path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)

        with tempfile.TemporaryDirectory() as tmpdir:
            ann = Path(tmpdir) / "ann.jsonl"
            oracle = Path(tmpdir) / "oracle.jsonl"
            out = Path(tmpdir) / "annotation_quality.csv"
            payload = {"dataset": "demo", "trajectory_id": 1, "start": 0, "end": 2, "stage": "approach", "stage_id": 0}
            ann.write_text(json.dumps({**payload, "confidence": 0.9}) + "\n")
            oracle.write_text(json.dumps({**payload, "confidence": 1.0}) + "\n")

            row = module.summarize_annotation_quality(
                annotations_path=ann,
                dataset="demo",
                confidence_threshold=0.5,
                oracle_path=oracle,
            )
            module.write_rows([row], out)
            output = out.read_text()
            self.assertIn("agreement_with_oracle", output)
            self.assertIn("1.000000", output)

    def test_flow_stability_analysis_counts_nan_and_grad_norm(self):
        script_path = (
            Path(__file__).resolve().parents[1]
            / "examples"
            / "StageNormalizedVLA"
            / "experiments"
            / "analyze_flow_stability.py"
        )
        spec = importlib.util.spec_from_file_location("_flow_stability_for_test", script_path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)

        with tempfile.TemporaryDirectory() as tmpdir:
            log = Path(tmpdir) / "train.jsonl"
            out = Path(tmpdir) / "flow_stability.csv"
            log.write_text(
                "\n".join(
                    [
                        '{"stage_loss": 1.0, "grad_norm": 2.5}',
                        '{"stage_loss": NaN, "gradient_norm": 3.5, "success_rate": 0.75}',
                    ]
                )
            )
            row = module.summarize_flow_stability(log, defaults={"experiment": "full"})
            module.write_rows([row], out)
            self.assertEqual(row["loss_nan_count"], 1)
            self.assertEqual(row["grad_norm_max"], "3.500000")
            self.assertIn("full", out.read_text())

    def test_efficiency_cost_analysis_writes_schema(self):
        script_path = (
            Path(__file__).resolve().parents[1]
            / "examples"
            / "StageNormalizedVLA"
            / "experiments"
            / "analyze_efficiency_costs.py"
        )
        spec = importlib.util.spec_from_file_location("_efficiency_costs_for_test", script_path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)

        with tempfile.TemporaryDirectory() as tmpdir:
            ann_log = Path(tmpdir) / "annotation.jsonl"
            train_log = Path(tmpdir) / "train.json"
            infer_log = Path(tmpdir) / "inference.csv"
            out = Path(tmpdir) / "efficiency_costs.csv"
            ann_log.write_text(
                "\n".join(
                    [
                        '{"model": "video-llm-x", "duration_seconds": 1800}',
                        '{"model": "video-llm-x", "duration_seconds": 900}',
                    ]
                )
            )
            train_log.write_text('{"elapsed_seconds": 7200, "num_gpus": 2}')
            infer_log.write_text("baseline_latency_ms,method_latency_ms\n20,27.5\n")

            row = module.summarize_efficiency_costs(
                experiment="stage_normalized_wm_full_spf",
                annotation_log=ann_log,
                train_log=train_log,
                inference_log=infer_log,
                defaults={"params_added": "123456"},
            )
            module.write_rows([row], out)

            self.assertEqual(row["stage_annotation_cost_hours"], "0.750000")
            self.assertEqual(row["stage_annotation_model"], "video-llm-x")
            self.assertEqual(row["train_gpu_hours"], "4.000000")
            self.assertEqual(row["inference_extra_ms"], "7.500000")
            self.assertIn("params_added", out.read_text())
            config_path = (
                Path(__file__).resolve().parents[1]
                / "examples"
                / "StageNormalizedVLA"
                / "train_files"
                / "starvla_stage_gr00t_libero.yaml"
            )
            self.assertGreater(module.count_stage_model_parameters(config_path), 0)

            method_latency = Path(tmpdir) / "method_latency.jsonl"
            baseline_latency = Path(tmpdir) / "baseline_latency.jsonl"
            method_latency.write_text('{"latency_ms": 30}\n{"latency_ms": 32}\n')
            baseline_latency.write_text('{"latency_ms": 20}\n{"latency_ms": 22}\n')
            latency_row = module.summarize_efficiency_costs(
                experiment="full",
                inference_log=method_latency,
                baseline_inference_log=baseline_latency,
            )
            self.assertEqual(latency_row["inference_extra_ms"], "10.000000")

    def test_eval_result_analysis_writes_required_schemas(self):
        script_path = (
            Path(__file__).resolve().parents[1]
            / "examples"
            / "StageNormalizedVLA"
            / "experiments"
            / "analyze_eval_results.py"
        )
        spec = importlib.util.spec_from_file_location("_eval_results_for_test", script_path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            calvin = tmpdir / "calvin.json"
            libero = tmpdir / "libero.jsonl"
            rlbench = tmpdir / "rlbench.jsonl"
            ablation = tmpdir / "ablation.csv"
            stagewise = tmpdir / "stagewise.json"
            calvin.write_text(
                json.dumps(
                    {
                        "results": [
                            {
                                "chain_length": 5,
                                "eval_episodes": 100,
                                "successes": 40,
                                "completed_subtasks_mean": 3.2,
                            }
                        ]
                    }
                )
            )
            libero.write_text(
                '{"event":"task_summary","task_suite":"libero_goal",'
                '"task":"open drawer","eval_episodes":50,"successes":30}\n'
            )
            rlbench.write_text('{"task": "PlugCharger", "episodes": 50, "success_rate": 0.6}\n')
            ablation.write_text("experiment,benchmark,metric,value\nfixed_horizon_wm,calvin,SR-5,0.3\n")
            stagewise.write_text(
                json.dumps(
                    {
                        "stagewise": [
                            {
                                "task": "StackBlocks",
                                "stage": "grasp",
                                "stage_id": 2,
                                "stage_success_rate": 0.75,
                                "stage_completion_error": 0.1,
                                "eval_episodes": 20,
                            }
                        ]
                    }
                )
            )

            calvin_rows = module.summarize_eval_results(
                kind="calvin",
                input_path=calvin,
                defaults={"experiment": "full", "split": "abc"},
            )
            libero_rows = module.summarize_eval_results(kind="libero", input_path=libero)
            rlbench_rows = module.summarize_eval_results(kind="rlbench", input_path=rlbench)
            ablation_rows = module.summarize_eval_results(kind="ablation", input_path=ablation)
            stagewise_rows = module.summarize_eval_results(
                kind="stagewise",
                input_path=stagewise,
                defaults={"benchmark": "rlbench"},
            )

            self.assertEqual(calvin_rows[0]["success_rate"], "0.400000")
            self.assertEqual(libero_rows[0]["success_rate"], "0.600000")
            self.assertEqual(libero_rows[0]["scope"], "task_summary")
            self.assertEqual(calvin_rows[0]["split"], "abc")
            self.assertLess(float(calvin_rows[0]["ci_low"]), 0.4)
            self.assertGreater(float(calvin_rows[0]["ci_high"]), 0.4)
            one_success_ci = module._binomial_ci(1.0, 1)
            self.assertGreater(float(one_success_ci[0]), 0.0)
            self.assertEqual(one_success_ci[1], "1.000000")
            self.assertEqual(rlbench_rows[0]["task"], "PlugCharger")
            self.assertEqual(ablation_rows[0]["metric"], "SR-5")
            self.assertEqual(stagewise_rows[0]["stage_name"], "grasp")
            self.assertNotEqual(stagewise_rows[0]["ci_low"], "")

            for kind, rows in (
                ("libero", libero_rows),
                ("calvin", calvin_rows),
                ("rlbench", rlbench_rows),
                ("ablation", ablation_rows),
                ("stagewise", stagewise_rows),
            ):
                out = tmpdir / f"{kind}.csv"
                module.write_rows(rows, out, kind)
                self.assertIn("artifact_path", out.read_text())

    def test_reproduction_audit_passes_for_current_scaffold(self):
        script_path = (
            Path(__file__).resolve().parents[1]
            / "examples"
            / "StageNormalizedVLA"
            / "experiments"
            / "audit_reproduction.py"
        )
        spec = importlib.util.spec_from_file_location("_stage_reproduction_audit_for_test", script_path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)

        result = module.run_audit(Path(__file__).resolve().parents[1])

        self.assertTrue(result["ok"], result["errors"])
        self.assertEqual(result["checks"]["files"], "ok")
        self.assertEqual(result["checks"]["manifest"], "ok")
        self.assertEqual(result["checks"]["schemas"], "ok")

    def test_stage_tracker_rollout_analysis_writes_annotation_quality_row(self):
        script_path = (
            Path(__file__).resolve().parents[1]
            / "examples"
            / "StageNormalizedVLA"
            / "experiments"
            / "analyze_stage_tracker_rollout.py"
        )
        spec = importlib.util.spec_from_file_location("_stage_tracker_rollout_for_test", script_path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)

        with tempfile.TemporaryDirectory() as tmpdir:
            rollout = Path(tmpdir) / "rollout.jsonl"
            oracle = Path(tmpdir) / "oracle.jsonl"
            out = Path(tmpdir) / "annotation_quality.csv"
            oracle.write_text(
                "\n".join(
                    [
                        json.dumps(
                            {
                                "dataset": "demo",
                                "trajectory_id": 1,
                                "start": 0,
                                "end": 1,
                                "stage_id": 0,
                                "stage": "approach",
                            }
                        ),
                        json.dumps(
                            {
                                "dataset": "demo",
                                "trajectory_id": 1,
                                "start": 2,
                                "end": 3,
                                "stage_id": 1,
                                "stage": "grasp",
                            }
                        ),
                    ]
                )
            )
            rollout.write_text(
                "\n".join(
                    [
                        '{"trajectory_id": 1, "step": 0, "predicted_stage_id": 0}',
                        '{"trajectory_id": 1, "step": 1, "predicted_stage_id": 0}',
                        '{"trajectory_id": 1, "step": 2, "predicted_stage_id": 0}',
                        '{"trajectory_id": 1, "step": 3, "predicted_stage_id": 1}',
                    ]
                )
            )

            row = module.summarize_stage_tracker_rollout(
                rollout_path=rollout,
                oracle_path=oracle,
                dataset="demo",
            )
            module.write_rows([row], out)

            self.assertEqual(row["covered_steps"], 4)
            self.assertEqual(row["trajectories"], 1)
            self.assertEqual(row["agreement_with_oracle"], "0.750000")
            self.assertIn("predicted_stage_tracker", out.read_text())

            rollout.write_text(
                '{"trajectory_id": "task_0_episode_0", "step": 0, '
                '"predicted_stage_id": 0}\n'
            )
            with self.assertRaisesRegex(ValueError, "No rollout steps aligned"):
                module.summarize_stage_tracker_rollout(
                    rollout_path=rollout,
                    oracle_path=oracle,
                    dataset="demo",
                )

class TrainingSeedOrderTest(unittest.TestCase):
    def test_seed_is_set_before_random_framework_construction(self):
        root = Path(__file__).resolve().parents[1]
        source = (root / "starVLA/training/train_starvla.py").read_text()
        main_source = source[source.index("def main(cfg)") : source.index('if __name__ == "__main__"')]
        self.assertLess(main_source.index("set_seed(seed)"), main_source.index("build_framework(cfg)"))


if __name__ == "__main__":
    unittest.main()
