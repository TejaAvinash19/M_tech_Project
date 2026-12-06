---
applyTo: "reference/python/**,reference/tests/**,reference/datasets/**,scripts/**,tests/**,*.py"
---

# Python Software Implementation Instructions

## Scope

These instructions apply to the Python rPPG reference implementation, offline video tools,
synthetic test generation, fixed-point modeling, and validation programs. They do not replace
the HDL and board requirements in the repository-level instructions.

## Implementation objective

Build an accurate, reproducible, camera-independent Python implementation of the paper's
algorithm before hardware integration. The Python model is the oracle for RTL development.

The pipeline is:

```text
RGB frames
  -> per-frame skin mask
  -> valid-pixel R/G/B averages
  -> centered three-channel trace
  -> covariance
  -> eigenvalue decomposition and whitening
  -> FastICA source separation
  -> 256-point FFT
  -> physiological peak selection
  -> BPM estimate
```

## Required directory structure

Use a package layout unless existing repository files establish another convention:

```text
reference/python/
  rppg/
    __init__.py
    io.py
    skin.py
    preprocessing.py
    fastica.py
    fft.py
    pipeline.py
    fixed_point.py
  generate_synthetic.py
  run_offline.py
reference/tests/
  test_skin.py
  test_preprocessing.py
  test_fastica.py
  test_fft.py
  test_pipeline.py
reference/datasets/
  README.md
  manifest.json
```

Keep private or potentially sensitive recordings outside the repository. Commit only
anonymous metadata and dataset manifests.

## Dependencies

Prefer NumPy, SciPy, and pytest. Use OpenCV only for optional offline video decoding or
camera-independent frame extraction. Do not add a GUI or hardware dependency to the
algorithm package.

Pin dependencies in `requirements.txt` or `pyproject.toml`. Include separate test
configuration where dependencies differ.

## Coding conventions

- Use Python type hints for public functions and NumPy array shapes.
- Use clear NumPy arrays with documented shape conventions, for example `(frames, 3)`.
- Keep I/O, signal processing, visualization, and fixed-point logic in separate modules.
- Use dataclasses or typed result objects for BPM outputs and validation metadata.
- Raise clear exceptions for invalid dimensions, empty frames, insufficient samples,
  no valid skin pixels, or non-finite values.
- Do not silently clip physiological results. Mark a result invalid and report a reason.
- Deterministic test inputs and fixed random seeds are required.
- Reproducible scripts must accept frame rate and window length explicitly.

## Skin-mask implementation

Implement the 8-bit rules exactly:

```text
R > 95
G > 40
B > 20
max(R,G,B) - min(R,G,B) > 15
|R - G| > 15
R > G
R > B
```

Use strict inequalities. For 12-bit input, scale thresholds by 16 and validate with boundary
tests. For a packed or Bayer camera format, add a documented conversion stage before skin
detection. RGB masks must not be reordered by automatic color conversion assumptions.

## RGB trace extraction

For every frame:

1. Detect valid skin pixels.
2. Sum R, G, and B separately over valid pixels.
3. Divide each sum by the number of valid pixels.
4. Record a per-frame validity status.

If no valid skin pixels exist, do not silently use zero or divide by zero. Return a clear
invalid-frame value and record the invalid frame in pipeline metadata.

For a full window, require enough valid frames to satisfy the configured minimum. Window
configuration must include frame rate and sample count.

## Processing stages

### Centering

Subtract the mean of each RGB trace. Verify that every centered trace has a numerically
small mean after preprocessing.

### Covariance

Compute the population or sample covariance consistently with the fixed-point and RTL
models. Document the choice and scale. The covariance must be a 3 x 3 symmetric matrix.

### Whitening

Use symmetric eigendecomposition or a documented equivalent. Preserve eigenvalue ordering
or define an explicit sorting rule. Reject zero or numerically singular eigenvalues and
avoid emitting an unvalidated source estimate.

### FastICA

The Python reference may use SciPy or implement FastICA directly. It must:

- Find at least three decorrelated independent vectors.
- Normalize vectors before dot products and updates.
- Decorrelate each newly found component.
- Bound the update or iteration count.
- Limit independent iterations to 50.
- Mark a component invalid if it does not converge.
- Never mix converged and unconverged component sets into one BPM result.

Document the negentropy approximation and sign convention. Record convergence status and
iteration count for tests and diagnostics.

## FFT and BPM estimation

- Default mode: 16 seconds, 256 samples at 16 fps.
- Fast mode: 8 seconds, 128 samples at 16 fps.
- FFT size: 256 points for the high-accuracy implementation.
- Physiological range: 0.75-4.0 Hz.
- For 256 samples at 16 fps: `BPM = FFT_bin_index * 600 / (256 / 16) = bin_index * 3.75`.

Do not claim 128-point frequency resolution for the fast mode unless that FFT alternative
is implemented and independently validated. A 128-sample trace may be zero-padded to a
256-point FFT only if the implementation documents the resulting 0.9375-Hz spacing and
uses the same rule in software and RTL. The default implementation should preserve the
paper's 256-point FFT.

Apply a window function if it is included in the reference, and record it in metadata.
Compute the FFT of every valid separated source or otherwise follow a separately documented
selection rule; do not hard-code a source. Select the strongest physiological peak and enforce
the physiological range.

## Fixed-point model

Add a fixed-point model before RTL implementation. Represent integer width and fractional
width explicitly for:

- Mean and RGB traces
- Covariance
- Eigenvalues and eigenvectors
- Whitening
- FastICA vectors
- FFT input and output
- BPM conversion

Compare every stage against a floating-point reference, not only the final BPM. Define
rounding and saturation behavior and test overflow paths.

## Synthetic tests

Generate deterministic RGB traces and video frames containing:

- Pure 45, 60, 90, and 120 BPM tone components
- Mixture and noise cases
- Exact skin threshold boundaries
- Invalid and low-validity frames
- Saturation and divide-by-zero cases
- 256-sample and 128-sample windows

Synthetic data must be generated with known frame rate and ground-truth BPM. Do not use
random BPM claims or private identity as ground truth.

## Required validation

Run smallest relevant tests before broad suites:

```powershell
pytest reference/tests/test_skin.py
pytest reference/tests/test_preprocessing.py
pytest reference/tests/test_fastica.py
pytest reference/tests/test_fft.py
pytest reference/tests/test_pipeline.py
pytest reference/tests
```

Minimum comparisons:

- Floating-point skin mask versus boundary test vectors
- Floating-point versus fixed-point intermediate outputs
- Pure-tone FFT output at 45, 60, 90, and 120 BPM
- RTL traces or RTL exports versus Python using identical frames
- 256-sample and 128-sample end-to-end tests
- Invalid, unconverged, and no-skin cases

Report sample count, mean error, standard deviation, 1.96 times standard deviation, and
the exact validation dataset. Do not claim accuracy when only synthetic tests are available.

## Command-line interface

Offline entry points should accept at least:

```text
--input
--fps
--window-seconds
--mode high_accuracy|fast
--output
```

The output should include source metadata, frame count, valid-pixel counts, estimated BPM,
confidence or validity status, and rejection reason if invalid.

## Prohibited shortcuts

- No hard-coded or randomly substituted BPM.
- No private face recording in the repository.
- No bypass of failed FastICA, FFT, or fixed-point validation.
- No final BPM-only comparison without intermediate stage evidence.
- No medical or clinical accuracy claims without suitable independent validation.
