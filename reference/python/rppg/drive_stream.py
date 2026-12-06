"""Google Drive video decoding from a bounded, non-persistent byte stream."""

from __future__ import annotations

import queue
import threading
from pathlib import Path

import numpy as np

from .skin import skin_mask


class _DownloadError(Exception):
    def __init__(self, error: Exception):
        self.error = error


class _StreamPipe:
    """A bounded file-like bridge from gdown's writer to PyAV's reader."""

    def __init__(self, cancel: threading.Event, max_chunks: int = 8):
        self._chunks: queue.Queue[bytes | _DownloadError | None] = queue.Queue(
            maxsize=max_chunks
        )
        self._cancel = cancel
        self._buffer = bytearray()
        self._finished = False

    def write(self, data: bytes) -> int:
        block = bytes(data)
        while not self._cancel.is_set():
            try:
                self._chunks.put(block, timeout=0.1)
                return len(block)
            except queue.Full:
                continue
        raise BrokenPipeError("Video decoder stopped reading the Drive stream")

    def finish(self, error: Exception | None = None) -> None:
        item: bytes | _DownloadError | None = (
            _DownloadError(error) if error is not None else None
        )
        while not self._cancel.is_set():
            try:
                self._chunks.put(item, timeout=0.1)
                return
            except queue.Full:
                continue

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return False

    def read(self, size: int = -1) -> bytes:
        if size == 0:
            return b""
        if size < 0:
            raise OSError("Unbounded reads are not supported for Drive streaming")

        while len(self._buffer) < size and not self._finished:
            item = self._chunks.get()
            if item is None:
                self._finished = True
            elif isinstance(item, _DownloadError):
                self._finished = True
                raise RuntimeError("Google Drive download failed") from item.error
            else:
                self._buffer.extend(item)

        count = min(size, len(self._buffer))
        data = bytes(self._buffer[:count])
        del self._buffer[:count]
        return data


def read_drive_video(file_id: str, display_path: str) -> tuple[np.ndarray, dict]:
    """Stream a public Drive video into PyAV without saving the video to disk."""
    try:
        import av
        import gdown
    except ImportError as exc:
        raise RuntimeError(
            "Direct Google Drive video processing requires gdown and av"
        ) from exc

    cancel = threading.Event()
    pipe = _StreamPipe(cancel)
    download_errors: list[Exception] = []

    def download() -> None:
        try:
            result = gdown.download(
                id=file_id,
                output=pipe,
                quiet=True,
                resume=False,
                timeout=(15, 60),
                retries=0,
            )
            if not result:
                raise RuntimeError(f"Google Drive returned no data for {display_path}")
        except Exception as exc:
            download_errors.append(exc)
            pipe.finish(exc)
        else:
            pipe.finish()

    worker = threading.Thread(target=download, name="gdrive-video-stream", daemon=True)
    worker.start()
    try:
        traces, metadata = _decode_video(pipe, display_path, av)
    except Exception:
        cancel.set()
        raise
    finally:
        worker.join(timeout=10)
        if worker.is_alive():
            cancel.set()
            worker.join(timeout=1)

    if worker.is_alive():
        raise RuntimeError("Google Drive download did not stop after video decoding")
    if download_errors:
        raise RuntimeError(
            f"Google Drive download failed for {display_path}"
        ) from download_errors[0]
    return traces, metadata


def _decode_video(pipe: _StreamPipe, display_path: str, av_module):
    try:
        container = av_module.open(pipe, mode="r")
    except RuntimeError:
        raise
    except (av_module.error.FFmpegError, OSError, TypeError) as exc:
        raise ValueError(
            f"Cannot decode {display_path} as a forward-only stream. "
            "Use a streamable AVI or provide a local/mounted file."
        ) from exc

    try:
        if not container.streams.video:
            raise ValueError(f"No video stream found in {display_path}")
        stream = container.streams.video[0]
        rate = stream.average_rate or stream.base_rate
        fps = float(rate) if rate else 0.0
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError(f"Invalid frame rate in {display_path}: {fps}")

        frame_traces = []
        skin_pixel_counts = []
        valid_frame_count = 0
        try:
            for frame in container.decode(stream):
                rgb_frame = frame.to_ndarray(format="rgb24")
                mask = skin_mask(rgb_frame, bit_depth=8)
                skin_pixel_count = int(np.count_nonzero(mask))
                skin_pixel_counts.append(skin_pixel_count)
                if skin_pixel_count:
                    frame_traces.append(np.mean(rgb_frame[mask], axis=0))
                    valid_frame_count += 1
                else:
                    frame_traces.append(np.full(3, np.nan))
        except av_module.error.FFmpegError as exc:
            raise ValueError(f"Unable to decode streamed video {display_path}") from exc

        if not frame_traces:
            raise ValueError(f"Video contains no readable frames: {display_path}")
        if valid_frame_count == 0:
            raise ValueError(f"No valid skin pixels found in {display_path}")
        traces = np.asarray(frame_traces, dtype=np.float64)
        return traces, {
            "format": Path(display_path).suffix.lstrip(".").lower() or "video",
            "path": display_path,
            "fps": fps,
            "frame_count": len(traces),
            "valid_frame_count": valid_frame_count,
            "invalid_frame_count": len(traces) - valid_frame_count,
            "skin_pixel_counts": skin_pixel_counts,
            "streamed": True,
            "persisted_video": False,
        }
    finally:
        container.close()
