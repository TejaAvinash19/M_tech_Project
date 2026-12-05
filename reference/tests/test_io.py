from types import SimpleNamespace
from pathlib import Path

import numpy as np

import rppg.io as rppg_io
from rppg.io import read_rgb_dataset


def test_drive_csv_reader(tmp_path: Path):
    source = tmp_path / "rgb.csv"
    source.write_text("R,G,B\n100,120,130\n101,121,131\n", encoding="utf-8")
    traces, metadata = read_rgb_dataset(source)
    assert traces.shape == (2, 3)
    assert metadata["frame_count"] == 2
    assert metadata["valid_frame_count"] == 2
    assert metadata["invalid_frame_count"] == 0
    np.testing.assert_allclose(traces[0], [100, 120, 130])


def test_npz_reader(tmp_path: Path):
    source = tmp_path / "rgb.npz"
    np.savez(source, rgb=np.array([[100, 120, 130], [101, 121, 131]]))
    traces, metadata = read_rgb_dataset(source)
    assert traces.shape == (2, 3)
    assert metadata["format"] == "npz"
    assert metadata["valid_frame_count"] == 2


def test_google_drive_csv_is_read_from_memory(monkeypatch):
    import gdown

    def fake_download(**kwargs):
        if kwargs.get("skip_download", False):
            assert kwargs["url"].startswith("https://drive.google.com/")
            return SimpleNamespace(id="csv-id", path="rgb.csv")
        assert kwargs["id"] == "csv-id"
        kwargs["output"].write(b"R,G,B\n100,120,130\n")
        return kwargs["output"]

    monkeypatch.setattr(gdown, "download", fake_download)

    traces, metadata = read_rgb_dataset(
        "https://drive.google.com/file/d/csv-id/view"
    )

    np.testing.assert_allclose(traces, [[100, 120, 130]])
    assert metadata["path"] == "Google Drive:rgb.csv"


def test_google_drive_video_uses_stream_decoder(monkeypatch):
    import gdown

    def fake_download(**kwargs):
        assert kwargs["skip_download"] is True
        return SimpleNamespace(id="video-id", path="test.avi")

    monkeypatch.setattr(gdown, "download", fake_download)
    monkeypatch.setattr(
        rppg_io,
        "read_drive_video",
        lambda file_id, path: (
            np.ones((4, 3)),
            {"path": path, "streamed": file_id == "video-id"},
        ),
    )

    traces, metadata = read_rgb_dataset(
        "https://drive.google.com/file/d/video-id/view"
    )

    assert traces.shape == (4, 3)
    assert metadata == {"path": "test.avi", "streamed": True}
