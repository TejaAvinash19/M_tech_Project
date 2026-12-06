# FPGA Remote Heart-Rate Detection Project Instructions

## Project objective

Implement the FPGA-based remote photoplethysmography (rPPG) heart-rate accelerator described in
`A_Fast_FPGA_Hardware_Accelerator_for_Remote_Heart_Rate_Detection_Based_on_RGB_Vision.pdf`.

The system must:

1. Capture RGB video of a face.
2. Detect valid skin pixels and generate mean R, G, and B traces.
3. Apply centering, covariance, whitening, and FastICA source separation.
4. Compute a 256-point FFT and estimate heart rate in beats per minute.
5. Display the result on hardware while remaining practical for real-time operation.

The initial implementation should be camera-independent and validated with offline RGB video,
before FPGA-specific camera and display interfaces are integrated.

## Target hardware

- Primary target: Altera/Intel DE10-Standard, 5CSXFC6D6F31C6N.
- Target camera: TRDB-D5M or a compatible RGB camera.
- Target display: VGA and board status/LCD or seven-segment output.
- Target clocks from the paper: 100 MHz image processing, 66 MHz heart-rate processing,
  and 25 MHz VGA display.

Adaptation is required when the physical board or camera differs. Do not assume a
TERASIC camera or VGA pinout unless it is present in the repository's Quartus project.

## Directory layout

When the implementation grows, use this layout unless repository evidence requires a
different convention:

```text
.github/copilot-instructions.md
README.md
docs/
  plan.md
  fixed_point.md
  validation.md
reference/
  python/ or matlab/
  tests/
  datasets/          # metadata and manifests only; do not commit private biometric video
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

Keep reference software, RTL, testbenches, and FPGA integration in separate directories.
Do not place floating-point prototypes inside synthesizable HDL.

## Software-first implementation plan

Implement the project in this order:

1. **Reference data and I/O**
   - Add generated, synthetic RGB traces for an initial end-to-end test.
   - Add offline video decoding and frame metadata.
   - Document frame rate and window duration.

2. **Floating-point rPPG reference**
   - Detect skin pixels using the paper's rules.
   - Average R, G, and B over valid skin pixels for every frame.
   - Center each trace and compute the 3x3 covariance matrix.
   - Apply eigenvalue decomposition and whitening.
   - Implement FastICA source separation.
   - Run a 256-point FFT and select the strongest physiological peak.

3. **Fixed-point reference**
   - Add a fixed-point model before RTL implementation.
   - Quantize every stage and record integer width, fractional width, and saturation behavior.
   - Compare against the floating-point reference after every stage.

4. **RTL image pipeline**
   - Implement Bayer-to-RGB conversion if the selected camera requires it.
   - Implement skin/ROI detection and per-frame RGB accumulation.
   - Implement division or averaging and frame-buffer integration.

5. **RTL preprocessing and independent component analysis**
   - Implement mean calculation and covariance accumulation.
   - Implement eigenvalue decomposition, whitening, FastICA, and decorrelation.
   - Bound FastICA iterations at 50 and implement explicit convergence and normalization.

6. **FFT and BPM**
   - Integrate or implement a 256-point FFT.
   - Restrict the physiological search range to 0.75-4.0 Hz.
   - Map FFT bin index to BPM using `BPM = bin_index * 3.75` for 256 samples at 16 fps.
   - Reject invalid, saturated, or non-converged results.

7. **Board integration**
   - Integrate SDRAM, camera I2C and pixel capture, VGA, and output displays.
   - Preserve the offline pipeline independently from hardware-specific interfaces.

8. **Validation**
   - Compare offline reference, fixed-point model, RTL simulation, and real-board output.
   - Verify 16-second and 8-second modes separately.

## Skin detection

For 8-bit RGB inputs, use these rules from the paper:

```text
R > 95
G > 40
B > 20
max(R,G,B) - min(R,G,B) > 15
|R - G| > 15
R > G
R > B
```

Scale thresholds by 16 when processing 12-bit camera values.
Apply all rules consistently in software and RTL. If a camera provides a different
color format or uses packed pixels, document the conversion and test it with known colors.

## Processing modes

- High-accuracy mode: 16-second window, 256 samples at 16 fps.
- Fast mode: 8-second window, 128 samples at 16 fps.

Do not silently substitute a 128-point FFT in the fast mode: maintain a 256-point
FFT or use an explicitly validated alternative and document the frequency resolution.

If adding configuration, expose frame rate and window length clearly. Default to
16 fps and 16 seconds until a lower-accuracy mode is intentionally selected.

## Numerical and RTL requirements

- Use fixed-point arithmetic in synthesizable RTL and document precision at each stage.
- Quantization choices must account for covariance matrices, FastICA normalization,
  eigenvalue ordering, and FFT scaling.
- Prevent overflow and divide-by-zero conditions.
- Add saturation rather than allowing wraparound.
- Use state machines with explicit reset and idle/busy/done/error states.
- Keep mathematical test vectors self-contained and deterministic.
- RTL output must be compared with a floating-point or fixed-point reference using
  identical input frames and window lengths.

The FastICA implementation must:

- Decorrelate at least three independent vectors.
- Normalize vectors before dot products and updates.
- Use a bounded Newton/FastICA update.
- Limit independent iterations to 50.
- Converge or mark the estimate invalid rather than emitting an arbitrary result.

## Coding and HDL conventions

- Use Verilog HDL for RTL unless the repository already establishes SystemVerilog.
- One clocking and reset convention per module; document synchronous vs. asynchronous resets.
- Use active-low reset consistently if board examples do not require otherwise.
- Name ports with `_i` and `_o` only if the repository convention already uses these suffixes.
- Instantiate no board IP until its interface and generated Quartus IP are documented.
- Separate timing-independent algorithm state machines from vendor-specific memory and I/O.
- Keep generated Quartus files, IP configuration, and constraints reproducible.

Every reusable module should include:

- A short purpose comment.
- Port descriptions.
- Reset and handshake behavior.
- A focused testbench or software reference test.

Do not rewrite working modules merely to match a preferred style.

## Test and acceptance requirements

Add tests before implementing a new mathematical or image-processing stage.

Minimum validation targets:

1. Skin-mask unit tests for all threshold boundaries.
2. RGB averaging tests with known pixels and zero-skin-pixel handling.
3. Centering and covariance tests against a reference.
4. Whitening/FastICA tests with synthetic signals and known sources.
5. FFT tests with pure tones at 45, 60, 90, and 120 bpm.
6. 256-sample and 128-sample pipeline tests.
7. RTL-vs-reference comparison for complete offline traces.
8. Timing analysis at 100 MHz image, 66 MHz algorithm, and 25 MHz VGA clocks.
9. Functional board test with a live subject and independent reference device.

Paper-reported accuracy targets, when suitable reference data are available:

- 16-second mode: mean error approximately `-0.76 bpm`, 1.96 SD approximately `5.09 bpm`.
- 8-second mode: mean error approximately `-0.70 bpm`, 1.96 SD approximately `8.71 bpm`.

These are project benchmarks, not proof of medical accuracy and not guaranteed from
synthetic data. Report actual sample count and confidence/error statistics.

The implementation is not complete until:

- Fixed-point RTL matches the chosen reference within the documented tolerance.
- Physiological range filtering and invalid-result handling are verified.
- RTL simulation passes.
- Quartus synthesis has no errors and timing analysis has no violations.
- The board pipeline has been tested against an independent pulse-rate reference.
- The README and relevant documentation explain how to build and run the project.

## Prohibited shortcuts

- Do not substitute a random or hard-coded BPM.
- Do not use subject identity or private video as an unconditional ground truth.
- Do not omit intermediate numerical comparisons.
- Do not fabricate accuracy results or report only a "typical" result.
- Do not commit private face recordings or medical reference data.
- Do not claim clinical or medical-grade validation.
- Do not bypass a failing FFT, FastICA, or fixed-point test with a data-specific hack.
