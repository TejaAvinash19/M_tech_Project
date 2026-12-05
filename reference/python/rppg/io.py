"""Offline input readers for RGB traces and AVI recordings."""

from __future__ import annotations

import csv
import io
from pathlib import Path

import numpy as np

from .drive_stream import read_drive_video
from .skin import skin_mask

VIDEO_SUFFIXES = {".avi", ".mp4", ".mkv", ".mov"}
DATASET_SUFFIXES = {".csv", ".npy", ".npz"} | VIDEO_SUFFIXES


def _google_drive_item(url: str):
    """Resolve a single Google Drive dataset without downloading its contents."""
    try:
        import gdown
    except ImportError as exc:
        raise RuntimeError("Install gdown to read Google Drive datasets") from exc

    if "/folders/" in url:
        downloaded = gdown.download_folder(
            url=url,
            output=None,
            quiet=True,
            use_cookies=True,
            skip_download=True,
        )
        if not downloaded:
            raise ValueError("Google Drive folder is empty")
        files = [
            item for item in downloaded
            if Path(item.path).suffix.lower() in DATASET_SUFFIXES
        ]
        if not files:
            raise ValueError(
                "Google Drive folder contains no supported dataset files"
            )
        if len(files) > 1:
            names = ", ".join(item.path for item in files)
            raise ValueError(
                "Google Drive folder contains multiple supported datasets: "
                f"{names}. Use process_drive_videos.py for video folders."
            )
        return files[0]

    item = gdown.download(
        url=url,
        output=None,
        quiet=True,
        skip_download=True,
    )
    if not item:
        raise ValueError("Google Drive file could not be resolved")
    return item


def _read_google_drive_dataset(url: str) -> tuple[np.ndarray, dict]:
    try:
        import gdown
    except ImportError as exc:
        raise RuntimeError("Install gdown to read Google Drive datasets") from exc

    item = _google_drive_item(url)
    suffix = Path(item.path).suffix.lower()
    if suffix in VIDEO_SUFFIXES:
        return read_drive_video(item.id, item.path)
    if suffix not in {".csv", ".npy", ".npz"}:
        raise ValueError(f"Unsupported Google Drive dataset format: {suffix}")

    content = io.BytesIO()
    if not gdown.download(
        id=item.id,
        output=content,
        quiet=True,
        retries=2,
    ):
        raise ValueError(f"Google Drive dataset could not be read: {item.path}")
    content.seek(0)
    if suffix == ".csv":
        text_content = io.TextIOWrapper(content, encoding="utf-8-sig", newline="")
        return _read_csv_handle(text_content, f"Google Drive:{item.path}")
    return _read_numpy_handle(content, suffix, f"Google Drive:{item.path}")


def read_rgb_dataset(path: str | Path) -> tuple[np.ndarray, dict]:
    """Read RGB traces or extract skin traces from a video."""
    source_text = str(path)
    if "drive.google.com" in source_text:
        return _read_google_drive_dataset(source_text)
    source = Path(source_text).expanduser()
    if not source.exists():
        raise FileNotFoundError(source)

    suffix = source.suffix.lower()
    if suffix == ".csv":
        return _read_csv(source)
    if suffix in {".npy", ".npz"}:
        return _read_numpy(source)
    if suffix in VIDEO_SUFFIXES:
        return _read_video(source)
    raise ValueError(f"Unsupported dataset format: {suffix}")


def _read_csv(path: Path) -> tuple[np.ndarray, dict]:
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        return _read_csv_handle(handle, str(path))


def _read_csv_handle(handle, source_name: str) -> tuple[np.ndarray, dict]:
    reader = csv.DictReader(handle)
    columns = {name.lower(): name for name in (reader.fieldnames or [])}
    required = ["r", "g", "b"]
    if not all(channel in columns for channel in required):
        raise ValueError("CSV must contain R, G, and B columns")
    rows = []
    for row in reader:
        try:
            rows.append([float(row[columns[channel]]) for channel in required])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid RGB value in {source_name}") from exc

    traces = np.asarray(rows, dtype=np.float64)
    if traces.size == 0:
        raise ValueError("RGB CSV contains no samples")
    valid_count = int(np.count_nonzero(np.all(np.isfinite(traces), axis=1)))
    return traces, {
        "format": "csv",
        "path": source_name,
        "frame_count": len(traces),
        "valid_frame_count": valid_count,
        "invalid_frame_count": len(traces) - valid_count,
    }


def _read_numpy(path: Path) -> tuple[np.ndarray, dict]:
    with path.open("rb") as handle:
        return _read_numpy_handle(handle, path.suffix.lower(), str(path))


def _read_numpy_handle(handle, suffix: str, source_name: str) -> tuple[np.ndarray, dict]:
    if suffix == ".npy":
        traces = np.load(handle, allow_pickle=False)
        metadata = {"format": "npy", "path": source_name}
    else:
        with np.load(handle, allow_pickle=False) as archive:
            if "rgb" not in archive:
                raise ValueError("NPZ dataset must contain an 'rgb' array")
            traces = archive["rgb"].copy()
            metadata = {"format": "npz", "path": source_name}
            if "fps" in archive:
                fps = float(np.asarray(archive["fps"]).reshape(-1)[0])
                if fps > 0:
                    metadata["fps"] = fps
            if "bpm" in archive:
                metadata["bpm"] = float(np.asarray(archive["bpm"]).reshape(-1)[0])
    traces = np.asarray(traces, dtype=np.float64)
    if traces.ndim != 2 or traces.shape[1] != 3:
        raise ValueError("NumPy RGB data must have shape (frames, 3)")
    valid_count = int(np.count_nonzero(np.all(np.isfinite(traces), axis=1)))
    metadata["frame_count"] = len(traces)
    metadata["valid_frame_count"] = valid_count
    metadata["invalid_frame_count"] = len(traces) - valid_count
    return traces, metadata


def _read_video(path: Path) -> tuple[np.ndarray, dict]:
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("OpenCV is required to read video datasets") from exc

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"Unable to open video dataset: {path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    frame_traces = []
    skin_pixel_counts = []
    valid_frame_count = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mask = skin_mask(rgb_frame, bit_depth=8)
            skin_pixel_count = int(np.count_nonzero(mask))
            skin_pixel_counts.append(skin_pixel_count)
            if skin_pixel_count:
                frame_traces.append(np.mean(rgb_frame[mask], axis=0))
                valid_frame_count += 1
            else:
                frame_traces.append(np.full(3, np.nan))
    finally:
        capture.release()

    if not frame_traces:
        raise ValueError("Video contains no readable frames")

    traces = np.asarray(frame_traces, dtype=np.float64)
    metadata = {
        "format": "video",
        "path": str(path),
        "fps": fps,
        "frame_count": len(traces),
        "valid_frame_count": valid_frame_count,
        "invalid_frame_count": len(traces) - valid_frame_count,
        "skin_pixel_counts": skin_pixel_counts,
    }
    if valid_frame_count == 0:
        raise ValueError("Video contains no frames with valid skin pixels")
    return traces, metadata
