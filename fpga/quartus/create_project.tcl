set script_dir [file dirname [file normalize [info script]]]
set repo_root [file normalize [file join $script_dir .. ..]]

cd $script_dir
project_new rppg -overwrite -revision rppg

set_global_assignment -name FAMILY "Cyclone V"
set_global_assignment -name DEVICE 5CSXFC6D6F31C6N
set_global_assignment -name TOP_LEVEL_ENTITY rppg_frame_top
set_global_assignment -name VERILOG_FILE [file join $repo_root rtl image skin_mask.v]
set_global_assignment -name VERILOG_FILE [file join $repo_root rtl image rgb_frame_accumulator.v]
set_global_assignment -name VERILOG_FILE [file join $repo_root rtl top rppg_frame_top.v]
set_global_assignment -name SDC_FILE [file join $repo_root fpga constraints rppg_frame_top.sdc]

project_close
