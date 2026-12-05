from types import SimpleNamespace

import numpy as np
import pytest

import process_drive_videos
from generate_synthetic import generate_rgb_traces
from process_drive_videos import resample_traces, select_video_files
from rppg.io import read_rgb_dataset


def test_select_video_files_ignores_archives_and_sidecars():
    files = [
        SimpleNamespace(id="1", path="DATASET_1/subject/vid.avi"),
        SimpleNamespace(id="2", path="DATASET_2/subject/ground_truth.txt"),
        SimpleNamespace(id="3", path="DATASET_1/archive.zip"),
    ]

    selected = select_video_files(files)

    assert [item.id for item in selected] == ["1"]


def test_resample_traces_uses_target_rate():
    source_fps = 30.0
    target_fps = 16.0
    traces = np.ones((300, 3))

    resampled = resample_traces(traces, source_fps, target_fps)

    assert len(resampled) == 160
    np.testing.assert_allclose(resampled, 1.0, atol=1e-4)


@pytest.mark.parametrize("source_fps", [0.0, float("nan")])
def test_resample_traces_rejects_invalid_source_rate(source_fps):
    with pytest.raises(ValueError, match="Invalid source video frame rate"):
        resample_traces(np.ones((10, 3)), source_fps, 16.0)


def test_video_reader_preserves_invalid_frame_positions(tmp_path, monkeypatch):
    import cv2

    skin_bgr = np.full((2, 2, 3), [100, 120, 160], dtype=np.uint8)
    non_skin_bgr = np.full((2, 2, 3), [30, 20, 10], dtype=np.uint8)

    class Capture:
        def __init__(self):
            self.frames = iter([skin_bgr, non_skin_bgr])
            self.released = False

        def isOpened(self):
            return True

        def get(self, property_id):
            assert property_id == cv2.CAP_PROP_FPS
            return 30.0

        def read(self):
            frame = next(self.frames, None)
            return (frame is not None, frame)

        def release(self):
            self.released = True

    capture = Capture()
    video_path = tmp_path / "input.avi"
    video_path.touch()

    def fake_video_capture(path):
        assert path == str(video_path)
        return capture

    monkeypatch.setattr(cv2, "VideoCapture", fake_video_capture)

    traces, metadata = read_rgb_dataset(video_path)

    np.testing.assert_allclose(traces[0], [160, 120, 100])
    assert np.isnan(traces[1]).all()
    assert metadata["frame_count"] == 2
    assert metadata["valid_frame_count"] == 1
    assert metadata["invalid_frame_count"] == 1
    assert metadata["skin_pixel_counts"] == [4, 0]
    assert capture.released


def test_process_folder_streams_each_video_without_gdown_file_download(
    tmp_path, monkeypatch
):
    import gdown

    video = SimpleNamespace(id="video-id", path="dataset/subject/video.avi")
    traces = generate_rgb_traces(90, fps=16, samples=256, seed=3)

    def fake_download_folder(**kwargs):
        assert kwargs["url"].endswith("public-folder")
        assert kwargs["skip_download"] is True
        return [video]

    def fake_read_drive_video(file_id, path):
        assert file_id == video.id
        assert path == video.path
        return (
            traces,
            {
                "fps": 16.0,
                "frame_count": len(traces),
                "valid_frame_count": len(traces),
                "invalid_frame_count": 0,
                "skin_pixel_counts": [1] * len(traces),
                "streamed": True,
                "persisted_video": False,
            },
        )

    def fail_download(**kwargs):
        assert kwargs
        pytest.fail("video should not be downloaded to a file")

    monkeypatch.setattr(gdown, "download_folder", fake_download_folder)
    monkeypatch.setattr(
        process_drive_videos, "read_drive_video", fake_read_drive_video
    )
    monkeypatch.setattr(gdown, "download", fail_download)

    report = process_drive_videos.process_folder(
        "https://drive.google.com/drive/folders/public-folder",
        target_fps=16,
        window_seconds=16,
        output=tmp_path / "report.json",
    )

    assert report["summary"]["processed_count"] == 1
    assert report["video_persistence"] == "none"
    assert report["results"][0]["status"] == "processed"
    assert report["results"][0]["streamed"] is True
    assert report["results"][0]["persisted_video"] is False
