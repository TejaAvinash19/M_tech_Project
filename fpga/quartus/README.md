# Quartus project scaffold

Generate a Quartus project for the DE10-Standard's documented Cyclone V device:

```powershell
quartus_sh -t fpga\quartus\create_project.tcl
```

The generated project builds only the generic skin-mask and per-frame RGB
averaging prototype. It deliberately contains no board pin assignments, camera
interface, VGA interface, external-memory IP, or vendor-specific clock IP.

The SDC constrains the prototype's `clk` input to 100 MHz. This does not
establish timing closure for the complete 100/66/25 MHz design. Use the actual
board revision, camera/display wiring, and Quartus version before assigning I/O
pins or making hardware claims.
