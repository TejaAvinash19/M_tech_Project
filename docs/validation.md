# Validation Status

## Executable checks

Run the Python reference suite:

```powershell
.\.venv\Scripts\python.exe -m pytest reference\tests -q
```

The suite covers skin thresholds, local CSV/NPZ/video input, synthetic FFT and
pipeline cases, fixed-point stage reporting and rejection behavior, FastICA
non-convergence, the 128-sample/256-point-FFT mode, anonymized dataset manifest
metadata, and mocked Google Drive processing. The Drive stream test builds a
deterministic synthetic AVI and passes its bytes through a bounded in-memory
pipe; it does not contact Google Drive or use real biometric data. The current
suite contains 38 tests.

The offline CLI also supports `--arithmetic floating_point|fixed_point`; when an
input includes frame-rate metadata, traces are resampled to the requested `--fps`
before estimation.

## Measured synthetic result

The fixed-point model was run on four deterministic 256-sample traces from
`generate_rgb_traces`, with seed 7, 16 fps, and target BPMs 45, 60, 90, and
120. All four estimates matched their synthetic labels exactly:

- Sample count: 4 synthetic traces
- Mean error: 0.0 BPM
- Sample standard deviation: 0.0 BPM
- 1.96 x sample standard deviation: 0.0 BPM

This is a small synthetic software check, not a subject/video accuracy result
and not evidence for the paper's accuracy targets. The 128-sample test covers
one 90 BPM synthetic trace and does not establish fast-mode error statistics.
Separate CLI smoke tests verified the 16-second fixed-point mode and 8-second
floating-point mode both return valid 90 BPM results while retaining the
256-point FFT.

Run the RTL testbench when Icarus Verilog is installed:

```powershell
iverilog -g2005 -o sim\testbench\tb_rppg_frame.out `
  rtl\image\skin_mask.v rtl\image\rgb_frame_accumulator.v `
  rtl\top\rppg_frame_top.v sim\testbench\tb_rppg_frame.v
vvp sim\testbench\tb_rppg_frame.out
```

## Not validated here

- The Verilog testbench has not been run because no Icarus Verilog, Verilator,
  or Quartus executable is available in the current environment.
- Its vectors cover strict 8-bit and scaled 12-bit skin thresholds, known frame
  means, and zero-skin invalid handling, but remain unexecuted.
- There is no complete RTL for covariance, whitening, FastICA, FFT, or BPM yet.
- The fixed-point model rejects detected saturation and non-converged FastICA,
  reports per-component iteration counts and stage quantization errors, and
  quantizes frequency and BPM. It remains a stage-quantized floating-point
  simulation, not an integer-only or bit-exact RTL oracle.
- No Quartus synthesis, timing closure, camera/VGA pin mapping, or DE10-Standard
  board test has been performed.
- The dataset manifest has anonymized filenames and no machine-specific paths.
  No real Drive folder was processed during this validation; direct-streaming
  behavior was tested only with a mocked synthetic AVI.
- Synthetic data verifies code paths, not heart-rate accuracy. No clinical or
  paper-level accuracy claim is made.

The generic Quartus project targets the documented Cyclone V device and includes
only the frame RGB averaging prototype. Pin assignments and board timing signoff
must wait for the physical camera/display wiring and a Quartus installation.
