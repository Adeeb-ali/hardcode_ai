# HLS build of fwllm_core.  From the repository root:
#   STEPS="csim synth export" vitis-run --mode hls --tcl hw/hls/run_hls.tcl
#   csim    C simulation against build/hls_gen/vectors.txt
#   synth   C synthesis
#   cosim   RTL co-simulation on build/hls_gen/vectors_short.txt
#   export  package the IP into build/hls/fwllm_core/ip
proc env_or {k d} { return [expr {[info exists ::env($k)] ? $::env($k) : $d}] }
set steps  [env_or STEPS "synth export"]
set period [env_or PERIOD 3.3]
set here   [file normalize [file dirname [info script]]]
set root   [file normalize $here/../..]
set gen    $root/build/hls_gen

file mkdir $root/build/hls
cd $root/build/hls
set reset [expr {[lsearch $steps synth] >= 0 ? "-reset" : ""}]
open_project {*}$reset fwllm_core
set_top fwllm_core
add_files $here/fwllm_core.cpp -cflags "-I$gen -std=c++17"
add_files -tb $here/tb_fwllm_core.cpp -cflags "-I$gen -std=c++17"
open_solution {*}$reset sol1
set_part xck26-sfvc784-2LV-c
create_clock -period $period -name default
set_clock_uncertainty 12.5%
config_export -format ip_catalog -rtl verilog -vendor fwllm -library hls -ipname fwllm_core -version 1.0 \
    -output $root/build/hls/ip/fwllm_core.zip

if {[lsearch $steps csim] >= 0} { csim_design -argv "$gen/vectors.txt" }
if {[lsearch $steps synth] >= 0} { csynth_design }
if {[lsearch $steps cosim] >= 0} { cosim_design -argv [env_or COSIM_VECTORS $gen/vectors_short.txt] }
if {[lsearch $steps export] >= 0} { export_design -format ip_catalog }
exit
