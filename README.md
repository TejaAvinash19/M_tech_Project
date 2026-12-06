# M_tech_Project

An FPGA remote photoplethysmography (rPPG) project for estimating heart rate from RGB face video.

## Current implementation status

The floating-point Python pipeline, a stage-quantized fixed-point reference, direct
Google Drive video streaming, and initial camera-independent Verilog skin-mask/frame
averaging modules are present. Python tests cover synthetic inputs and mocked stream
processing.

This is not yet a complete FPGA accelerator: RTL covariance, whitening, FastICA,
FFT/BPM, camera/display integration, Quartus timing closure, and physical board
validation remain outstanding. See the [validation status](./docs/validation.md).

Run Python checks with:

```powershell
.\.venv\Scripts\python.exe -m pytest reference\tests -q
```

See [the repository instructions](./.github/copilot-instructions.md) for the complete architecture,
implementation conventions, numerical requirements, test plan, and acceptance criteria.

Additional project documentation:

- [Python software instructions](./.github/instructions/python-software.instructions.md)
- [Complete project overview](./docs/project-overview.md)
- [Implementation plan and remaining work](./docs/plan.md)
- [Fixed-point formats and limits](./docs/fixed_point.md)
- [Validation status](./docs/validation.md)