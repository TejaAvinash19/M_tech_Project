"""Offline CLI for reading drive datasets and estimating heart rate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rppg.io import read_rgb_dataset
from rppg.fixed_point import estimate_fixed_point
from rppg.pipeline import estimate_heart_rate
from rppg.resampling import resample_traces


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--fps", type=float, default=16.0)
    parser.add_argument("--window-seconds", type=float, default=16.0)
    parser.add_argument("--mode", choices=["high_accuracy", "fast"], default="high_accuracy")
    parser.add_argument(
        "--arithmetic",
        choices=["floating_point", "fixed_point"],
        default="floating_point",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    if args.mode == "fast":
        args.window_seconds = 8.0

    traces, metadata = read_rgb_dataset(args.input)
    source_fps = metadata.get("fps")
    if source_fps is not None:
        source_fps = float(source_fps)
        if source_fps <= 0:
            raise ValueError(f"Invalid source frame rate: {source_fps}")
        traces = resample_traces(traces, source_fps, args.fps)
        metadata["source_fps"] = source_fps
        metadata["resampled_frame_count"] = len(traces)

    estimate = (
        estimate_fixed_point
        if args.arithmetic == "fixed_point"
        else estimate_heart_rate
    )
    result = estimate(traces, fps=args.fps, window_seconds=args.window_seconds, fft_size=256)
    report = {
        "input": str(args.input),
        "mode": args.mode,
        "arithmetic": args.arithmetic,
        "processing_fps": args.fps,
        "dataset": metadata,
        "result": result.to_dict(),
    }

    rendered = json.dumps(report, indent=2)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")


if __name__ == "__main__":
    main()
