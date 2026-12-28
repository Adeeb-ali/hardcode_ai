# Out-of-context synthesis and implementation of one matrix design.
#   vivado -mode batch -source ooc.tcl -tclargs <verilog> <top> <outdir> <period_ns>
lassign $argv src top out period
set part xck26-sfvc784-2LV-c
file mkdir $out
set_param general.maxThreads 4

read_verilog $src
synth_design -top $top -part $part -mode out_of_context -max_dsp 0 -flatten_hierarchy rebuilt
create_clock -name clk -period $period [get_ports clk]
report_utilization -file $out/synth_util.rpt

opt_design
place_design
phys_opt_design
route_design
phys_opt_design

report_utilization -file $out/util.rpt
report_timing_summary -max_paths 10 -file $out/timing.rpt
report_power -file $out/power.rpt
write_checkpoint -force $out/routed.dcp
write_verilog -force -mode funcsim $out/funcsim.v

set wns [get_property SLACK [get_timing_paths -max_paths 1 -setup]]
set whs [get_property SLACK [get_timing_paths -max_paths 1 -hold]]
set f [open $out/summary.txt w]
puts $f "wns $wns"
puts $f "whs $whs"
puts $f "period $period"
close $f
puts "OOC DONE $top WNS $wns WHS $whs"
