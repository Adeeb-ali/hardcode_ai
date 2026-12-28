# KV260 bitstream with fwllm_core on the processor's AXI-Lite port.  From the repository root:
#   vivado -mode batch -source hw/vivado/build_bitstream.tcl
# Needs the IP from hw/hls/run_hls.tcl. Writes build/bitstream/fwllm.bit and board/overlay/fwllm.hwh.
proc env_or {k d} { return [expr {[info exists ::env($k)] ? $::env($k) : $d}] }
set root  [file normalize [file dirname [info script]]/../..]
set proj  $root/build/vivado
set freq  [env_or PL_MHZ 200]
set jobs  [env_or JOBS 4]
set_param general.maxThreads $jobs

create_project -force fwllm_kv260 $proj -part xck26-sfvc784-2LV-c
set bp [lindex [lsort -dictionary [get_board_parts -quiet *:kv260_som:part0:*]] end]
if {$bp eq ""} { error "KV260 board files not found" }
set_property board_part $bp [current_project]
set_property ip_repo_paths $root/build/hls/fwllm_core/sol1/impl/ip [current_project]
update_ip_catalog

create_bd_design fwllm
set ps [create_bd_cell -type ip -vlnv xilinx.com:ip:zynq_ultra_ps_e ps]
apply_bd_automation -rule xilinx.com:bd_rule:zynq_ultra_ps_e -config {apply_board_preset "1"} $ps
set_property -dict [list CONFIG.PSU__USE__M_AXI_GP0 1 CONFIG.PSU__USE__M_AXI_GP1 0 CONFIG.PSU__USE__M_AXI_GP2 0 \
    CONFIG.PSU__FPGA_PL0_ENABLE 1 CONFIG.PSU__CRL_APB__PL0_REF_CTRL__FREQMHZ $freq] $ps

set core [create_bd_cell -type ip -vlnv fwllm:hls:fwllm_core:1.0 fwllm_core_0]
set rst  [create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset rst]
set sc   [create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect sc]
set_property -dict {CONFIG.NUM_SI 1 CONFIG.NUM_MI 1} $sc

set clk [get_bd_pins $ps/pl_clk0]
connect_bd_net $clk [get_bd_pins $ps/maxihpm0_fpd_aclk] [get_bd_pins $rst/slowest_sync_clk] \
    [get_bd_pins $sc/aclk] [get_bd_pins $core/ap_clk]
connect_bd_net [get_bd_pins $ps/pl_resetn0] [get_bd_pins $rst/ext_reset_in]
connect_bd_net [get_bd_pins $rst/peripheral_aresetn] [get_bd_pins $sc/aresetn] [get_bd_pins $core/ap_rst_n]
connect_bd_intf_net [get_bd_intf_pins $ps/M_AXI_HPM0_FPD] [get_bd_intf_pins $sc/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins $sc/M00_AXI] [get_bd_intf_pins $core/s_axi_control]
assign_bd_address
validate_bd_design
save_bd_design

make_wrapper -files [get_files fwllm.bd] -top -import
set_property top fwllm_wrapper [current_fileset]
set_property STEPS.PHYS_OPT_DESIGN.IS_ENABLED true [get_runs impl_1]
set_property STEPS.POST_ROUTE_PHYS_OPT_DESIGN.IS_ENABLED true [get_runs impl_1]

launch_runs synth_1 -jobs $jobs
wait_on_runs synth_1
if {[get_property PROGRESS [get_runs synth_1]] ne "100%"} { error "synthesis failed" }
launch_runs impl_1 -to_step write_bitstream -jobs $jobs
wait_on_runs impl_1
if {[get_property PROGRESS [get_runs impl_1]] ne "100%"} { error "implementation failed" }

open_run impl_1
set out $root/build/bitstream
file mkdir $out
report_utilization -file $out/util.rpt
report_utilization -hierarchical -hierarchical_depth 3 -file $out/util_hier.rpt
report_timing_summary -max_paths 10 -file $out/timing.rpt
report_power -file $out/power.rpt
set wns [get_property SLACK [get_timing_paths -max_paths 1 -setup]]
set whs [get_property SLACK [get_timing_paths -max_paths 1 -hold]]
puts "TIMING WNS $wns WHS $whs"
if {$wns < 0 || $whs < 0} { error "timing not met: WNS $wns WHS $whs" }

set dir [get_property DIRECTORY [get_runs impl_1]]
file mkdir $root/board/overlay
file copy -force $dir/fwllm_wrapper.bit $out/fwllm.bit
file copy -force [glob $proj/fwllm_kv260.gen/sources_1/bd/fwllm/hw_handoff/fwllm.hwh] $root/board/overlay/fwllm.hwh
foreach s [get_bd_addr_segs -of_objects [get_bd_addr_spaces ps/Data]] {
    puts "ADDR $s [get_property OFFSET $s] [get_property RANGE $s]"
}
puts "BITSTREAM DONE"
