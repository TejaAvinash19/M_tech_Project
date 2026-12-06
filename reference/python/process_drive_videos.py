"""Stream and process each video in a public Google Drive folder."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

import av
import requests

from rppg.io import VIDEO_SUFFIXES
from rppg.drive_stream import read_drive_video
from rppg.pipeline import estimate_heart_rate
from rppg.resampling import resample_traces


class DriveFile(Protocol):
    id: str
    path: str


def select_video_files(files: list[DriveFile]) -> list[DriveFile]:
    """Keep videos only, excluding archives and ground-truth sidecars."""
    return [item for item in files if Path(item.path).suffix.lower() in VIDEO_SUFFIXES]


def save_report(report: dict, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")


def process_folder(
    folder_url: str,
    target_fps: float,
    window_seconds: float,
    output: Path,
) -> dict:
    import gdown

    listing = gdown.download_folder(
        url=folder_url,
        output=None,
        quiet=True,
        use_cookies=True,
        skip_download=True,
    )
    videos = select_video_files(listing or [])
    if not videos:
        raise ValueError("Google Drive folder contains no supported video files")

    report = {
        "source_folder": folder_url,
        "target_fps": target_fps,
        "window_seconds": window_seconds,
        "video_count": len(videos),
        "video_persistence": "none",
        "processed_at_utc": datetime.now(timezone.utc).isoformat(),
        "results": [],
    }
    previous_results: dict[str, dict] = {}
    if output.exists():
        previous = json.loads(output.read_text(encoding="utf-8"))
        if (
            previous.get("source_folder") == folder_url
            and previous.get("target_fps") == target_fps
            and previous.get("window_seconds") == window_seconds
        ):
            previous_results = {
                row["file_id"]: row
                for row in previous.get("results", [])
                if row.get("status") == "processed"
            }
    report["results"] = list(previous_results.values())
    save_report(report, output)

    for index, item in enumerate(videos, start=1):
        if item.id in previous_results:
            print(f"[{index}/{len(videos)}] Already processed {item.path}", flush=True)
            continue

        print(f"[{index}/{len(videos)}] Streaming {item.path}", flush=True)
        result_row = {"file": item.path, "file_id": item.id}

        try:
            traces, metadata = read_drive_video(item.id, item.path)
            source_fps = float(metadata["fps"])
            sampled = resample_traces(traces, source_fps, target_fps)
            estimate = estimate_heart_rate(
                sampled,
                fps=target_fps,
                window_seconds=window_seconds,
                fft_size=256,
            )
            result_row.update(
                {
                    "status": "processed",
                    "source_fps": source_fps,
                    "frame_count": metadata["frame_count"],
                    "valid_frame_count": metadata["valid_frame_count"],
                    "invalid_frame_count": metadata["invalid_frame_count"],
                    "skin_pixel_counts": metadata["skin_pixel_counts"],
                    "streamed": metadata["streamed"],
                    "persisted_video": metadata["persisted_video"],
                    "resampled_frame_count": len(sampled),
                    "estimate": estimate.to_dict(),
                }
            )
            print(
                f"[{index}/{len(videos)}] {item.path}: "
                f"{estimate.bpm if estimate.valid else estimate.reason}",
                flush=True,
            )
        except (
            gdown.exceptions.DownloadError,
            av.error.FFmpegError,
            requests.exceptions.RequestException,
            OSError,
            RuntimeError,
            ValueError,
        ) as exc:
            result_row.update(
                {
                    "status": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            print(f"[{index}/{len(videos)}] {item.path}: {exc}", flush=True)

        previous_results[item.id] = result_row
        report["results"] = [
            previous_results[video.id]
            for video in videos
            if video.id in previous_results
        ]
        save_report(report, output)

    processed = [row for row in report["results"] if row["status"] == "processed"]
    valid = [
        row for row in processed
        if row["estimate"]["valid"]
    ]
    report["summary"] = {
        "processed_count": len(processed),
        "error_count": len(report["results"]) - len(processed),
        "valid_estimate_count": len(valid),
        "invalid_estimate_count": len(processed) - len(valid),
    }
    save_report(report, output)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", required=True, help="Public Google Drive folder URL")
    parser.add_argument("--target-fps", type=float, default=16.0)
    parser.add_argument("--window-seconds", type=float, default=16.0)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reference/datasets/.drive-cache/drive_video_results.json"),
    )
    args = parser.parse_args()
    report = process_folder(
        folder_url=args.folder,
        target_fps=args.target_fps,
        window_seconds=args.window_seconds,
        output=args.output,
    )
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
