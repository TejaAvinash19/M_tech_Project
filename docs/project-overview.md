# FPGA Remote Heart-Rate Detection Project

## 1. Purpose

This project implements a camera-independent remote photoplethysmography (rPPG) heart-rate
accelerator for the Altera/Intel DE10-Standard FPGA. It estimates heart rate from subtle
changes in facial skin reflectance captured in RGB video.

The project is based on
`A_Fast_FPGA_Hardware_Accelerator_for_Remote_Heart_Rate_Detection_Based_on_RGB_Vision.pdf`.
This is a research and engineering implementation, not a medical device or a clinical
diagnostic system.

## 2. System goals

The complete system must:

1. Acquire an RGB face video stream.
2. Detect skin pixels using the paper's 8-bit or 12-bit threshold rules.
3. Build mean R, G, and B temporal traces.
4. Center and decorrelate the traces.
5. Separate pulse sources using FastICA.
6. Perform a 256-point FFT.
7. Select a physiological peak and convert it to BPM.
8. Present valid results on the target hardware.
9. Reject invalid or inconclusive processing results.

The implementation follows a software-first workflow. Python results are established before
RTL development, and RTL outputs are compared against Python and fixed-point references.

## 3. Processing pipeline

```text
Camera or offline RGB frames
            |
            v
   Skin-pixel detection
            |
            v
  Mean R, G, and B per frame
            |
            v
  Centering and covariance
            |
            v
 Eigen decomposition + whitening
            |
            v
  FastICA / decorrelation
            |
            v
256-point FFT and peak selection
            |
            v
       BPM + validity
```

## 4. Target hardware

- FPGA: Altera/Intel DE10-Standard, 5CSXFC6D6F31C6N
- Camera: TRDB-D5M or documented compatible RGB camera
- Display: VGA
- Board output: status/LCD or seven-segment output
- Image-processing clock: 100 MHz
- Heart-rate-processing clock: 66 MHz
- VGA clock: 25 MHz

Board interfaces must adapt to the actual repository Quartus project and physical hardware.
No camera or VGA pinout should be assumed without documentation.

## 5. Skin-pixel rules

For 8-bit RGB values, every condition must be true:

```text
R > 95
G > 40
B > 20
max(R,G,B) - min(R,G,B) > 15
|R - G| > 15
R > G
R > B
```

For 12-bit camera values, scale thresholds by 16. Bayer or packed-pixel inputs require an
explicit conversion and test stage before skin detection.

## 6. Processing modes

### High-accuracy mode

- Window: 16 seconds
- Frame rate: 16 fps
- Samples: 256
- FFT: 256 points
- Frequency-to-BPM conversion: `BPM = bin_index * 3.75`

### Fast mode

- Window: 8 seconds
- Frame rate: 16 fps
- Samples: 128

The fast mode must maintain a 256-point FFT or use another explicitly validated and
documented alternative. The default FFT and validation plans remain based on the 256-point
paper implementation.

## 7. Algorithm stages

### 7.1 Frame RGB averaging

For each frame, sum R, G, and B over valid skin pixels and divide by the number of valid
pixels. Frames with no valid skin pixels are invalid and must not silently become zero.

### 7.2 Centering

Subtract the mean of each of the three RGB traces. The mean of each centered trace should
be approximately zero.

### 7.3 Covariance

Compute the 3 x 3 covariance matrix. The implementation and reference must use an identical
population or sample covariance convention.

### 7.4 Whitening

Use eigenvalue decomposition to compute whitening data and remove correlations. Eigenvalue
ordering and thresholding must be deterministic and documented.

### 7.5 FastICA

Find at least three decorrelated independent vectors. Normalize vectors before updates,
limit independent iterations to 50, decorrelate each component, and mark the result invalid
if it fails to converge.

### 7.6 FFT and BPM

Restrict the physiological search to 0.75-4.0 Hz. For 256 samples at 16 fps, a bin index maps
directly to BPM through multiplication by 3.75. Reject saturated, non-finite, non-converged,
and out-of-range results.

## 8. Numerical model

Synthesizable RTL must use fixed-point arithmetic. The fixed-point model must define widths,
fractional precision, rounding, and saturation for:

- RGB accumulation and averaging
- Centering
- Covariance
- Eigenvalues and eigenvectors
- Whitening
- FastICA vectors and updates
- FFT input and output
- Peak and BPM conversion

The software fixed-point model should precede RTL. Floating-point, fixed-point, RTL
simulation, and board measurements must use the same input frames and window lengths.

## 9. Repository structure

```text
.github/
  copilot-instructions.md
  instructions/python-software.instructions.md
docs/
  project-overview.md
  plan.md
  fixed_point.md
  validation.md
reference/
  python/
  tests/
  datasets/
rtl/
  image/
  algorithm/
  display/
  top/
sim/
  tests/
  testbench/
fpga/
  quartus/
  constraints/
  ip/
```

Reference software, fixed-point software, RTL, testbenches, and board integration remain
separate so that one failure can be isolated without changing the other layers.

## 10. Software implementation sequence

1. Create deterministic synthetic RGB traces and a 256-sample/16-fps test window.
2. Implement offline RGB input and frame metadata.
3. Implement skin detection and RGB averaging.
4. Add centering and covariance.
5. Add whitening and eigenvalue decomposition.
6. Implement FastICA and decorrelation.
7. Add FFT and physiological peak selection.
8. Add fixed-point modeling and stage-by-stage comparisons.
9. Export test vectors for RTL simulation.
10. Integrate board interfaces only after the offline pipeline is verified.

Detailed Python conventions are in
[Python Software Instructions](../.github/instructions/python-software.instructions.md).

## 11. Validation plan

### Unit tests

- Skin-mask threshold boundaries
- Valid-pixel RGB averaging
- Zero valid-pixel handling
- Centering and covariance
- Whitening
- FastICA convergence and decorrelation
- FFT pure tones at 45, 60, 90, and 120 BPM
- Invalid and saturated inputs

### Integration tests

- 256-sample end-to-end synthetic pipeline
- 128-sample fast-mode pipeline
- Floating-point/fixed-point stage comparisons
- RTL/reference comparisons
- 16-second and 8-second window tests

### Hardware validation

- Timing at 100 MHz image processing, 66 MHz algorithm processing, and 25 MHz VGA
- Quartus synthesis and timing analysis
- Live-subject testing against an independent pulse-rate reference

Do not commit private face recordings or biometric reference data.

## 12. Acceptance criteria

The software side is not complete until:

- Synthetic tone tests estimate the known BPM within the documented tolerance.
- Skin-mask tests cover every boundary and strict inequality.
- Fixed-point stages match the floating-point reference within recorded tolerances.
- 256-sample and 128-sample pipelines run deterministically.
- FastICA has convergence and invalid-result handling.
- No hard-coded BPM or source-specific hack exists.
- Error and validity reporting are tested.

The paper reports benchmarks of approximately:

- 16 seconds: mean error `-0.76 bpm`, 1.96 SD `5.09 bpm`
- 8 seconds: mean error `-0.70 bpm`, 1.96 SD `8.71 bpm`

These are benchmark values, not guaranteed or clinical accuracy. All reported results must
include sample count and the actual mean error and confidence interval or standard deviation.

## 13. Status and limitations

The repository currently contains a floating-point Python reference, a stage-quantized
fixed-point model, offline local-file readers, bounded streaming input for public Google
Drive videos, and generic RTL for skin masking and frame-level RGB averaging.

RTL covariance, whitening, FastICA, FFT/BPM, camera/display integration, Quartus timing
closure, and board validation remain unimplemented or unverified. Synthetic tests are not
evidence of real-world or medical accuracy. See [validation status](./validation.md) and
[fixed-point model limits](./fixed_point.md).
