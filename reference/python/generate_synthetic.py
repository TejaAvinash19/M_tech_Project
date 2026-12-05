"""Generate deterministic 256-sample rPPG-like RGB traces."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def generate_rgb_traces(
    bpm: float,
    fps: float = 16.0,
    samples: int = 256,
    seed: int = 0,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    time = np.arange(samples, dtype=np.float64) / fps
    pulse = 2.0 * np.sin(2.0 * np.pi * bpm / 60.0 * time)
    breathing = 0.5 * np.sin(2.0 * np.pi * 0.2 * time)
    rgb = np.column_stack(
        (
            100 + 1.2 * pulse + breathing,
            120 + 0.8 * pulse + breathing,
            130 + 0.4 * pulse + breathing,
        )
    )
    rgb += rng.normal(scale=0.05, size=rgb.shape)
    return rgb


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bpm", type=float, required=True)
    parser.add_argument("--fps", type=float, default=16.0)
    parser.add_argument("--samples", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    rgb = generate_rgb_traces(args.bpm, args.fps, args.samples, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, rgb=rgb, fps=args.fps, bpm=args.bpm)
    print(f"Generated {len(rgb)} samples at {args.bpm:.2f} BPM: {args.output}")


if __name__ == "__main__":
    main()
