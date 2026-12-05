import json
from pathlib import Path


def test_manifest_uses_anonymized_filenames_not_local_absolute_paths():
    manifest_path = (
        Path(__file__).resolve().parents[1] / "datasets" / "manifest.json"
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert manifest["datasets"]
    for dataset in manifest["datasets"]:
        assert "path" not in dataset
        assert dataset["location"] == "local_only"
        assert dataset["available_in_repository"] is False
        assert "\\" not in dataset["filename"]
        assert ":" not in dataset["filename"]
