# Implementation Plan and Remaining Work

## Completed in the current software milestone

- Floating-point RGB trace, preprocessing, FastICA, FFT, and BPM reference.
- Synthetic data generation and offline CSV/NPY/NPZ/video readers.
- Stage-quantized fixed-point reference with formats, saturation counts, and
  intermediate error reporting.
- Google Drive file and folder processing without persistent video downloads;
  small trace datasets are loaded in memory.
- Generic 8/12-bit RTL skin mask and per-frame RGB accumulation/averaging controller,
  with a self-checking Verilog testbench and a Cyclone V Quartus scaffold.

## Remaining work

1. Run the Verilog testbench in Icarus Verilog or another simulator.
2. Implement fixed-point covariance, whitening, FastICA, FFT, and BPM in RTL.
3. Compare complete RTL vectors against the Python fixed-point model.
4. Confirm Drive streaming against a user-authorized, streamable video; verify
   locally mounted paths for videos that require seeking.
5. Add the actual camera, memory, display interfaces and pin constraints after
   confirming the board revision and physical wiring.
6. Run Quartus synthesis/timing with the physical clock constraints, then test on
   the DE10-Standard against an independent pulse-rate reference.

No paper-level accuracy or board timing claim is made until the corresponding
real-data and hardware validation has been completed.
