"""Run resumable Video/VLM stage annotation in independent CPU worker shards."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Iterable

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from starVLA.dataloader.video_llm_stage_annotator import (  # noqa: E402
    DEFAULT_STAGES,
    completed_trajectory_ids,
    read_existing_output,
    read_manifest,
)


def _trajectory_sort_key(value: str) -> tuple[int, int | str]:
    try:
        return (0, int(value))
    except ValueError:
        return (1, value)


def complete_records_by_trajectory(
    records: Iterable[dict],
    trajectory_lengths: dict[str, int],
) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = {}
    for record in records:
        trajectory_id = str(record.get("trajectory_id", record.get("episode_index")))
        grouped.setdefault(trajectory_id, []).append(record)

    complete: dict[str, list[dict]] = {}
    for trajectory_id, segments in grouped.items():
        expected = trajectory_lengths.get(trajectory_id)
        if expected is None or expected <= 0:
            continue
        cursor = 0
        ordered = sorted(segments, key=lambda row: (int(row["start"]), int(row["end"])))
        for segment in ordered:
            start, end = int(segment["start"]), int(segment["end"])
            if start > cursor:
                break
            cursor = max(cursor, end + 1)
        if cursor >= expected:
            complete[trajectory_id] = ordered
    return complete


def remap_and_write(
    records_by_trajectory: dict[str, list[dict]],
    output: str | Path,
    *,
    stage_names: Iterable[str] = DEFAULT_STAGES,
) -> dict[str, int]:
    mapping = {name: idx for idx, name in enumerate(stage_names)}
    novel_names = sorted(
        {
            str(record.get("stage", record.get("stage_name", "stage")))
            for records in records_by_trajectory.values()
            for record in records
        }.difference(mapping)
    )
    for name in novel_names:
        mapping[name] = len(mapping)

    lines = []
    for trajectory_id in sorted(records_by_trajectory, key=_trajectory_sort_key):
        for record in records_by_trajectory[trajectory_id]:
            normalized = dict(record)
            name = str(normalized.get("stage", normalized.get("stage_name", "stage")))
            normalized["stage"] = name
            normalized["stage_id"] = mapping[name]
            lines.append(json.dumps(normalized, ensure_ascii=False) + "\n")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("".join(lines))
    return mapping


def _read_jsonl_records(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def finalize_shards(
    *,
    output: Path,
    work_dir: Path,
    trajectory_lengths: dict[str, int],
    timing_log: Path,
    failure_log: Path,
    additional_timing_logs: Iterable[str | Path] = (),
    worker_return_codes: dict[int, int] | None = None,
) -> dict:
    combined = complete_records_by_trajectory(read_existing_output(output), trajectory_lengths)
    for worker_output in sorted(work_dir.glob("annotations_*.jsonl")):
        combined.update(
            complete_records_by_trajectory(
                read_existing_output(worker_output),
                trajectory_lengths,
            )
        )
    mapping = remap_and_write(combined, output)
    missing = sorted(set(trajectory_lengths).difference(combined), key=_trajectory_sort_key)

    timing_by_trajectory: dict[str, dict] = {}
    timing_paths = [timing_log, *map(Path, additional_timing_logs), *sorted(work_dir.glob("timing_*.jsonl"))]
    for path in timing_paths:
        for record in _read_jsonl_records(path):
            trajectory_id = str(record.get("trajectory_id"))
            if trajectory_id not in combined:
                continue
            success = bool(record.get("success", int(record.get("num_segments", 0)) > 0))
            previous = timing_by_trajectory.get(trajectory_id)
            previous_success = bool(
                previous
                and previous.get("success", int(previous.get("num_segments", 0)) > 0)
            )
            if success or not previous_success:
                timing_by_trajectory[trajectory_id] = record
    timing_log.parent.mkdir(parents=True, exist_ok=True)
    timing_log.write_text(
        "".join(
            json.dumps(timing_by_trajectory[key], ensure_ascii=False) + "\n"
            for key in sorted(timing_by_trajectory, key=_trajectory_sort_key)
        )
    )

    failure_by_trajectory: dict[str, dict] = {}
    for path in sorted(work_dir.glob("failures_*.jsonl")):
        for record in _read_jsonl_records(path):
            trajectory_id = str(record.get("trajectory_id"))
            if trajectory_id in missing:
                failure_by_trajectory[trajectory_id] = record
    failure_log.parent.mkdir(parents=True, exist_ok=True)
    failure_log.write_text(
        "".join(
            json.dumps(failure_by_trajectory[key], ensure_ascii=False) + "\n"
            for key in sorted(failure_by_trajectory, key=_trajectory_sort_key)
        )
    )

    summary = {
        "event": "complete" if not missing else "incomplete",
        "completed_trajectories": len(combined),
        "expected_trajectories": len(trajectory_lengths),
        "missing_trajectories": missing,
        "timed_trajectories": len(timing_by_trajectory),
        "unresolved_failures": len(failure_by_trajectory),
        "stage_name_to_id": mapping,
        "worker_return_codes": worker_return_codes or {},
    }
    summary_path = output.with_name(output.stem + "_summary.json")
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--dataset-name", default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads-per-worker", type=int, default=6)
    parser.add_argument("--num-frames", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--timing-log", required=True)
    parser.add_argument("--failure-log", required=True)
    parser.add_argument("--work-dir", default=None)
    parser.add_argument("--finalize-only", action="store_true")
    parser.add_argument("--additional-timing-log", action="append", default=[])
    args = parser.parse_args(argv)

    manifest_records = read_manifest(args.manifest)
    trajectory_lengths = {
        str(record["trajectory_id"]): int(record["num_steps"])
        for record in manifest_records
    }
    output = Path(args.output)
    work_dir = Path(args.work_dir or output.with_name(output.stem + "_shards"))
    existing_complete = complete_records_by_trajectory(
        read_existing_output(output), trajectory_lengths
    )
    pending = [
        record
        for record in manifest_records
        if str(record["trajectory_id"]) not in existing_complete
    ]
    if args.finalize_only or not pending:
        summary = finalize_shards(
            output=output,
            work_dir=work_dir,
            trajectory_lengths=trajectory_lengths,
            timing_log=Path(args.timing_log),
            failure_log=Path(args.failure_log),
            additional_timing_logs=args.additional_timing_log,
        )
        print(json.dumps(summary, ensure_ascii=False), flush=True)
        return 0 if not summary["missing_trajectories"] else 1

    workers = max(1, min(int(args.workers), len(pending)))
    work_dir.mkdir(parents=True, exist_ok=True)
    shards: list[list[dict]] = [[] for _ in range(workers)]
    for index, record in enumerate(pending):
        shards[index % workers].append(record)

    processes: list[tuple[int, subprocess.Popen, object]] = []
    worker_outputs = []
    env = dict(os.environ)
    env.update(
        {
            "CUDA_VISIBLE_DEVICES": "",
            "OMP_NUM_THREADS": str(args.threads_per_worker),
            "MKL_NUM_THREADS": str(args.threads_per_worker),
        }
    )
    env.pop("CUDA_DEVICE_MEMORY_SHARED_CACHE", None)
    env.pop("NVIDIA_VISIBLE_DEVICES", None)
    annotator_script = PROJECT_ROOT / "starVLA" / "dataloader" / "video_llm_stage_annotator.py"
    for worker_id, shard in enumerate(shards):
        manifest_path = work_dir / f"manifest_{worker_id:03d}.jsonl"
        worker_output = work_dir / f"annotations_{worker_id:03d}.jsonl"
        worker_timing = work_dir / f"timing_{worker_id:03d}.jsonl"
        worker_failure = work_dir / f"failures_{worker_id:03d}.jsonl"
        worker_log = work_dir / f"worker_{worker_id:03d}.log"
        manifest_path.write_text("".join(json.dumps(record) + "\n" for record in shard))
        command = [
            sys.executable,
            str(annotator_script),
            "--manifest", str(manifest_path),
            "--model", args.model,
            "--output", str(worker_output),
            "--num-frames", str(args.num_frames),
            "--max-new-tokens", str(args.max_new_tokens),
            "--max-retries", str(args.max_retries),
            "--timing-log", str(worker_timing),
            "--failure-log", str(worker_failure),
            "--resume",
        ]
        if args.dataset_name:
            command.extend(["--dataset-name", args.dataset_name])
        log_handle = open(worker_log, "a")
        process = subprocess.Popen(
            command,
            cwd=PROJECT_ROOT,
            env=env,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
        )
        processes.append((worker_id, process, log_handle))
        worker_outputs.append(worker_output)

    print(json.dumps({"event": "workers_started", "workers": workers, "pending": len(pending)}))
    try:
        while any(process.poll() is None for _, process, _ in processes):
            completed_lines = sum(
                len(read_existing_output(path)) for path in worker_outputs if path.exists()
            )
            print(json.dumps({"event": "progress", "stage_segments": completed_lines}), flush=True)
            time.sleep(30)
    except KeyboardInterrupt:
        for _, process, _ in processes:
            if process.poll() is None:
                process.terminate()
        for _, process, log_handle in processes:
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            log_handle.close()
        raise

    return_codes = {}
    for worker_id, process, log_handle in processes:
        return_codes[worker_id] = process.wait()
        log_handle.close()

    summary = finalize_shards(
        output=output,
        work_dir=work_dir,
        trajectory_lengths=trajectory_lengths,
        timing_log=Path(args.timing_log),
        failure_log=Path(args.failure_log),
        additional_timing_logs=args.additional_timing_log,
        worker_return_codes=return_codes,
    )
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return 0 if not summary["missing_trajectories"] and all(code == 0 for code in return_codes.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
