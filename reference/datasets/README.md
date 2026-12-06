# Reference Datasets

The drive dataset reader supports:

- CSV files with `R,G,B` or `Frame,R,G,B` columns
- `.npy` arrays with shape `(frames, 3)`
- `.npz` archives containing an `rgb` array with shape `(frames, 3)`
- `.avi`, `.mp4`, `.mkv`, and `.mov` video, using OpenCV and paper skin thresholds

Do not copy private recordings into this repository. The manifest contains anonymized
filenames and format metadata only. Pass the real local path to `--input` at runtime;
do not add personal absolute paths, subject identifiers, or biometric recordings to Git.

Example local RGB trace (replace the placeholder with your own file):

```powershell
python reference/python/run_offline.py --input "C:\path\to\your\data\rgb_signal.csv" --fps 16 --mode high_accuracy --output "rgb_result.json"
```

Example local AVI (replace the placeholder with your own file):

```powershell
python reference/python/run_offline.py --input "C:\path\to\your\data\video.avi" --mode high_accuracy
```

For a single public Google Drive video, `run_offline.py` streams the video without
writing it to the cache. `--fps` is the processing frame rate; inputs with recorded
frame-rate metadata are resampled to it:

```powershell
.\.venv\Scripts\python.exe reference/python/run_offline.py `
  --input "https://drive.google.com/file/d/FILE_ID/view" `
  --fps 16 --mode high_accuracy --arithmetic fixed_point
```

Process every video in a public Google Drive folder sequentially. Video bytes are
streamed through a bounded in-memory pipe to the decoder and are not saved to the
local Drive cache; only the JSON report is written:

```powershell
.\.venv\Scripts\python.exe reference/python/process_drive_videos.py `
  --folder "https://drive.google.com/drive/folders/SHARED_FOLDER_ID" `
  --target-fps 16 `
  --window-seconds 16
```

The batch command reads the folder listing, streams each video, resamples its
per-frame RGB traces from the recorded frame rate, and writes per-video estimates
and validity information to `reference/datasets/.drive-cache/drive_video_results.json`.
Google Drive permission must allow access to the shared folder. Direct video
streaming requires PyAV and works with forward-decodable containers such as AVI;
use an existing local or mounted path for a container that requires seeking. CSV,
NPY, and NPZ datasets from Drive are read into memory rather than saved to disk.
