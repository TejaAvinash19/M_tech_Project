# Fixed-Point Reference

`reference/python/rppg/fixed_point.py` provides a deterministic, stage-quantized
reference for RGB traces shaped `(frames, 3)`. It reports each format, saturation
count, floating-point comparison errors, per-stage quantization errors, FastICA
convergence and iteration counts, and BPM. It uses round-to-nearest-even followed
by signed saturation; it never wraps on overflow.

| Stage | Total bits | Fractional bits | Signed range (approximately) |
|---|---:|---:|---:|
| RGB traces | 32 | 16 | -32768 to 32768 |
| Centered traces | 32 | 20 | -2048 to 2048 |
| Covariance and eigenvalues | 40 | 24 | -32768 to 32768 |
| Eigenvectors and ICA weights | 32 | 28 | -8 to 8 |
| Whitening matrix and whitened traces | 40 | 24 | -32768 to 32768 |
| ICA projections, products, expectations, and corrections | 40 | 24 | -32768 to 32768 |
| ICA nonlinearities, derivatives, weights, and updates | 32 | 28 | -8 to 8 |
| Separated sources | 40 | 24 | -32768 to 32768 |
| Hann window | 32 | 30 | -2 to 2 |
| FFT input | 40 | 24 | -32768 to 32768 |
| FFT output and magnitude | 48 | 24 | -2^23 to 2^23 |
| Frequency (Hz) | 32 | 16 | -32768 to 32768 |
| BPM | 24 | 8 | -32768 to 32768 |

The model quantizes stage outputs and FastICA update intermediates. The
`stage_max_abs_error` and `stage_rms_error` fields compare algorithm stages with
the floating-point reference; `stage_quantization_max_abs_error` and
`stage_quantization_rms_error` isolate errors introduced by quantization. NumPy
still performs the eigendecomposition, square root, `tanh`, and FFT; this is a
stage-quantized engineering model, not an integer-only or bit-exact RTL oracle.
The FastICA update uses the `tanh` nonlinearity and its derivative
`1 - tanh(x)^2`, with a 50-iteration maximum and explicit invalid status on
non-convergence. The result reports the iteration count for each component and
does not produce a BPM if any component fails to converge or any stage saturates.
The RTL modules currently implement the 8/12-bit skin mask and per-frame RGB
averaging, so end-to-end fixed-point/RTL equivalence is not yet established.

The fast mode accepts 128 samples at 16 fps and retains a 256-point FFT. The
zero padding does not add measurement information; the frequency grid is
3.75 BPM, while the independent 128-sample window has a 7.5 BPM Fourier
resolution. FastICA non-convergence or a singular quantized covariance marks
the estimate invalid.

Run the deterministic checks with:

```powershell
.\.venv\Scripts\python.exe -m pytest reference\tests\test_fixed_point.py -q
```
