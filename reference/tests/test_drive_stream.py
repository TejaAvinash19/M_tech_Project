from pathlib import Path

import cv2
import gdown
import numpy as np

from rppg.drive_stream import read_drive_video


def test_drive_video_is_decoded_from_bounded_stream_without_saving(
    tmp_path: Path, monkeypatch
):
    video_path = tmp_path / "synthetic.avi"
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        16.0,
        (16, 16),
    )
    if not writer.isOpened():
        writer.release()
        raise RuntimeError("OpenCV MJPG encoder is unavailable for this test")
    frame = np.full((16, 16, 3), [100, 120, 160], dtype=np.uint8)
    for _ in range(32):
        writer.write(frame)
    writer.release()

    def fake_download(*, id, output, **kwargs):
        assert id == "synthetic-id"
        assert kwargs["quiet"] is True
        assert kwargs["retries"] == 0
        with video_path.open("rb") as source:
            while True:
                block = source.read(4096)
                if not block:
                    break
                output.write(block)
        return output

    monkeypatch.setattr(gdown, "download", fake_download)

    traces, metadata = read_drive_video("synthetic-id", "synthetic.avi")

    assert traces.shape == (32, 3)
    assert metadata["streamed"] is True
    assert metadata["persisted_video"] is False
    assert metadata["valid_frame_count"] == 32
    assert metadata["skin_pixel_counts"] == [256] * 32
    np.testing.assert_allclose(traces.mean(axis=0), [160, 120, 100], atol=5)
