# make_vitis_platform.tcl
#
# Turns the ReefWatch KV260 Vivado design (3 PWM AXI timers + DPU added in Vivado) into a Vitis
# *extensible platform*: the same design WITHOUT the DPU, with the clocks, AXI ports and interrupt
# controller marked as "free for Vitis to use". Vitis (v++) then links the DPU back in and produces a
# real dpu.xclbin that the board's runtime (XRT/zocl + VART 3.5) can drive.
#
# Why: a DPU added in Vivado has no Vitis-kernel control interface, so the board's runtime can't start
# it (it times out). A DPU linked by v++ is what DPU-PYNQ uses, and that works on this board.
#
# What it changes (in a COPY of the project, the original is not touched):
#   - removes dpuczdx8g_0, dpu_concat_irq and the dpu_clk hierarchy
#   - removes the interconnect port that went to the DPU (M04), disables the PS ports only the DPU used
#     (S_AXI_HP0_FPD, S_AXI_HP1_FPD, S_AXI_LPD)
#   - adds clk_wiz_dpu (300 + 600 MHz from pl_clk0, same as DPU-PYNQ) with two proc_sys_resets
#   - marks the platform: PFM.CLOCK (clk_wiz_0 100/200/400 + clk_wiz_dpu 300/600), PFM.AXI (PS HPM/HP/HPC
#     ports), PFM.IRQ (axi_intc_0 intr, 32 inputs), project "extensible"
#   - exports <out_dir>/reefwatch_kv260_platform.xsa (pre-synthesis, which is what Vitis needs)
# What it keeps exactly as is: the 3 timers, their addresses (0x80010000/20000/30000), their 200 MHz
# clock, the pwm_esc/pwm_pan/pwm_tilt pins and pwm.xdc, axi_intc_0 at 0x80000000.
#
# Run with Vivado 2023.1 (same version as the board runtime), either:
#   vivado -mode batch -source make_vitis_platform.tcl -tclargs <path/to/capstone_kv260_hardware_platform.xpr> [out_dir]
# or in the Vivado Tcl console with the project already open (no need to close the GUI then):
#   set argv {}; source make_vitis_platform.tcl
# (batch mode needs the GUI closed first, or the project lock stops it)
# out_dir defaults to <project dir>/../reefwatch_vitis_platform
#
# Written without access to Vivado: each step checks what it expects and stops with a clear message
# if the design doesn't match, rather than guessing.

proc die {msg} { puts "\n*** make_vitis_platform: $msg\n"; error $msg }
proc step {msg} { puts "\n=== $msg" }

# ---------------------------------------------------------------------------------------------- open
if {[llength $argv] >= 1} {
    open_project [lindex $argv 0]
}
if {[catch {current_project} proj]} { die "no project open (pass the .xpr path as the first -tclargs)" }
set src_dir [get_property DIRECTORY [current_project]]
if {[llength $argv] >= 2} {
    set out_dir [file normalize [lindex $argv 1]]
} else {
    set out_dir [file normalize [file join $src_dir .. reefwatch_vitis_platform]]
}
if {[file exists [file join $out_dir reefwatch_kv260_platform.xpr]]} {
    die "$out_dir already has the platform project; delete it or pass another out_dir"
}

step "saving a copy of the project to $out_dir (the original is not modified)"
file mkdir $out_dir
save_project_as -force reefwatch_kv260_platform $out_dir

set bd_file [get_files -quiet system.bd]
if {$bd_file eq ""} { die "block design system.bd not found in the project" }
open_bd_design $bd_file
current_bd_instance /

# ------------------------------------------------------------------------------- checks before edits
foreach c {zynq_ultra_ps_e_0 clk_wiz_0 proc_sys_reset_0 proc_sys_reset_1 proc_sys_reset_2 axi_intc_0
           ps8_0_axi_periph axi_timer_0 axi_timer_1 axi_timer_2 dpuczdx8g_0 dpu_concat_irq dpu_clk} {
    if {[get_bd_cells -quiet /$c] eq ""} { die "expected block /$c is not in the design" }
}
set ps  [get_bd_cells /zynq_ultra_ps_e_0]
set ic  [get_bd_cells /ps8_0_axi_periph]
set num_mi [get_property CONFIG.NUM_MI $ic]

# which interconnect master port feeds the DPU's control port (expected: the last one, M04)
set dpu_ctl_net [get_bd_intf_nets -of_objects [get_bd_intf_pins /dpuczdx8g_0/S_AXI]]
set ic_pin ""
foreach p [get_bd_intf_pins -of_objects $dpu_ctl_net] {
    if {[string match /ps8_0_axi_periph/* $p]} { set ic_pin $p }
}
set last_mi [format "/ps8_0_axi_periph/M%02d_AXI" [expr {$num_mi - 1}]]
if {$ic_pin ne $last_mi} {
    die "DPU control is on '$ic_pin', expected the last interconnect port $last_mi; remove it by hand"
}

proc seg_offset {name} {
    set s [get_bd_addr_segs -quiet -filter "NAME =~ *$name*" /zynq_ultra_ps_e_0/Data/*]
    if {$s eq ""} { return "?" }
    return [format 0x%08X [get_property OFFSET [lindex $s 0]]]
}
set before {}
foreach t {axi_intc_0 axi_timer_0 axi_timer_1 axi_timer_2} { lappend before $t [seg_offset $t] }
puts "addresses before: $before"

# ------------------------------------------------------------------------------------- remove the DPU
step "removing dpuczdx8g_0, dpu_concat_irq, dpu_clk"
delete_bd_objs [get_bd_cells {/dpuczdx8g_0 /dpu_concat_irq /dpu_clk}]

step "removing interconnect port $last_mi (was the DPU) -> NUM_MI [expr {$num_mi - 1}]"
set_property CONFIG.NUM_MI [expr {$num_mi - 1}] $ic

step "disabling the PS slave ports only the DPU used (HP0, HP1, LPD); Vitis enables what it needs"
set_property -dict [list \
    CONFIG.PSU__USE__S_AXI_GP2 {0} \
    CONFIG.PSU__USE__S_AXI_GP3 {0} \
    CONFIG.PSU__USE__S_AXI_GP6 {0} \
] $ps

# nets left with a single pin (e.g. the old DPU clock net, the concat->intc.intr net)
foreach n [get_bd_nets -quiet /*] {
    set k [expr {[llength [get_bd_pins -quiet -of_objects $n]] + [llength [get_bd_ports -quiet -of_objects $n]]}]
    if {$k < 2} { puts "  deleting dangling net $n"; delete_bd_objs $n }
}
foreach n [get_bd_intf_nets -quiet /*] {
    set k [expr {[llength [get_bd_intf_pins -quiet -of_objects $n]] + [llength [get_bd_intf_ports -quiet -of_objects $n]]}]
    if {$k < 2} { puts "  deleting dangling interface net $n"; delete_bd_objs $n }
}
set intr_net [get_bd_nets -quiet -of_objects [get_bd_pins /axi_intc_0/intr]]
if {$intr_net ne ""} { die "axi_intc_0/intr is still driven by $intr_net; it must be free for Vitis" }

# --------------------------------------------------------------------------------- DPU clocks 300/600
step "adding clk_wiz_dpu: 300 MHz (DPU aclk) + 600 MHz (DPU ap_clk_2), from pl_clk0"
set cw [create_bd_cell -type ip -vlnv xilinx.com:ip:clk_wiz:6.0 clk_wiz_dpu]
set_property -dict [list \
    CONFIG.PRIM_SOURCE [get_property CONFIG.PRIM_SOURCE [get_bd_cells /clk_wiz_0]] \
    CONFIG.NUM_OUT_CLKS {2} \
    CONFIG.CLKOUT2_USED {true} \
    CONFIG.CLK_OUT1_PORT {clk_300} \
    CONFIG.CLK_OUT2_PORT {clk_600} \
    CONFIG.CLKOUT1_REQUESTED_OUT_FREQ {300.000} \
    CONFIG.CLKOUT2_REQUESTED_OUT_FREQ {600.000} \
    CONFIG.RESET_TYPE {ACTIVE_LOW} \
    CONFIG.RESET_PORT {resetn} \
    CONFIG.PRIMITIVE {MMCM} \
    CONFIG.CLKOUT1_MATCHED_ROUTING {true} \
    CONFIG.CLKOUT2_MATCHED_ROUTING {true} \
] $cw
set r300 [create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset:5.0 proc_sys_reset_dpu_300]
set r600 [create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset:5.0 proc_sys_reset_dpu_600]
connect_bd_net [get_bd_pins /zynq_ultra_ps_e_0/pl_clk0]    [get_bd_pins /clk_wiz_dpu/clk_in1]
connect_bd_net [get_bd_pins /zynq_ultra_ps_e_0/pl_resetn0] [get_bd_pins /clk_wiz_dpu/resetn] \
    [get_bd_pins /proc_sys_reset_dpu_300/ext_reset_in] [get_bd_pins /proc_sys_reset_dpu_600/ext_reset_in]
connect_bd_net [get_bd_pins /clk_wiz_dpu/clk_300] [get_bd_pins /proc_sys_reset_dpu_300/slowest_sync_clk]
connect_bd_net [get_bd_pins /clk_wiz_dpu/clk_600] [get_bd_pins /proc_sys_reset_dpu_600/slowest_sync_clk]
connect_bd_net [get_bd_pins /clk_wiz_dpu/locked] \
    [get_bd_pins /proc_sys_reset_dpu_300/dcm_locked] [get_bd_pins /proc_sys_reset_dpu_600/dcm_locked]

# ------------------------------------------------------------------------------- platform properties
step "marking the platform (PFM.CLOCK / PFM.AXI_PORT / PFM.IRQ)"
proc hz {pin} {
    set f [get_property CONFIG.FREQ_HZ [get_bd_pins $pin]]
    if {$f eq ""} { die "no frequency on $pin" }
    return [expr {round($f)}]
}
# clk_wiz_0: out1 100 MHz, out2 200 MHz (timers + default for anything Vitis adds), out3 400 MHz
set_property PFM.CLOCK [format {clk_out1 {id "0" is_default "false" proc_sys_reset "/proc_sys_reset_0" status "fixed" freq_hz "%s"} clk_out2 {id "1" is_default "true" proc_sys_reset "/proc_sys_reset_1" status "fixed" freq_hz "%s"} clk_out3 {id "2" is_default "false" proc_sys_reset "/proc_sys_reset_2" status "fixed" freq_hz "%s"}} \
    [hz /clk_wiz_0/clk_out1] [hz /clk_wiz_0/clk_out2] [hz /clk_wiz_0/clk_out3]] [get_bd_cells /clk_wiz_0]
set_property PFM.CLOCK [format {clk_300 {id "3" is_default "false" proc_sys_reset "/proc_sys_reset_dpu_300" status "fixed" freq_hz "%s"} clk_600 {id "4" is_default "false" proc_sys_reset "/proc_sys_reset_dpu_600" status "fixed" freq_hz "%s"}} \
    [hz /clk_wiz_dpu/clk_300] [hz /clk_wiz_dpu/clk_600]] $cw

# PS ports Vitis may use: HPM0/1 FPD for kernel control, HP/HPC for kernel memory access.
# They stay DISABLED in the PS config on purpose and are only declared here, exactly like the AMD
# KV260 2023.1 tutorial (step1: "Disable AXI HPM0 FPD and AXI HPM1 FPD ... Reserve [them] for kernel
# usage", then enable them in Platform Setup = this PFM.AXI_PORT property). v++ wires the ones it uses.
# HPC ports use memport S_AXI_HP like the tutorial ("we will not use any coherent features").
# memory = "<PS cell> <address segment>" as in AMD's DPU TRD zcu102 platform (there the cell is ps_e).
set_property PFM.AXI_PORT [join [list \
    {M_AXI_HPM0_FPD {memport "M_AXI_GP" sptag "" memory ""}} \
    {M_AXI_HPM1_FPD {memport "M_AXI_GP" sptag "" memory ""}} \
    {S_AXI_HPC0_FPD {memport "S_AXI_HP" sptag "HPC0" memory "zynq_ultra_ps_e_0 HPC0_DDR_LOW"}} \
    {S_AXI_HPC1_FPD {memport "S_AXI_HP" sptag "HPC1" memory "zynq_ultra_ps_e_0 HPC1_DDR_LOW"}} \
    {S_AXI_HP0_FPD {memport "S_AXI_HP" sptag "HP0" memory "zynq_ultra_ps_e_0 HP0_DDR_LOW"}} \
    {S_AXI_HP1_FPD {memport "S_AXI_HP" sptag "HP1" memory "zynq_ultra_ps_e_0 HP1_DDR_LOW"}} \
    {S_AXI_HP2_FPD {memport "S_AXI_HP" sptag "HP2" memory "zynq_ultra_ps_e_0 HP2_DDR_LOW"}} \
    {S_AXI_HP3_FPD {memport "S_AXI_HP" sptag "HP3" memory "zynq_ultra_ps_e_0 HP3_DDR_LOW"}} \
] " "] $ps

# Spare master ports on the existing AXI-Lite interconnect (fed by M_AXI_HPM0_LPD): v++ puts the DPU's
# S_AXI_CONTROL here and can only grow the interconnect onto ports declared in PFM.AXI_PORT. Without this
# the link dies at BD integration ("No interface pins matched ... /ps8_0_axi_periph/M05_AXI"). Same
# pattern as AMD's pfm_decls.tcl (interconnect_axilite: every index >= NUM_MI up to M63).
set mi_now [get_property CONFIG.NUM_MI $ic]
set parVal {}
for {set i $mi_now} {$i < 64} {incr i} { lappend parVal M[format %02d $i]_AXI {memport "M_AXI_GP"} }
set_property PFM.AXI_PORT $parVal $ic

# interrupt controller input bus: Vitis wires the DPU interrupt here (zocl expects this intc)
set_property PFM.IRQ {intr {id 0 range 32}} [get_bd_cells /axi_intc_0]

set_property PFM_NAME {reefwatch:kv260:reefwatch_kv260_platform:1.0} $bd_file

set_property platform.extensible true [current_project]
set_property platform.design_intent.embedded true [current_project]
set_property platform.design_intent.server_managed false [current_project]
set_property platform.design_intent.external_host false [current_project]
set_property platform.design_intent.datacenter false [current_project]
set_property platform.default_output_type sd_card [current_project]
set_property platform.name reefwatch_kv260_platform [current_project]
set_property platform.vendor reefwatch [current_project]
set_property platform.version 1.0 [current_project]
set_property platform.description "ReefWatch KV260: 3 PWM AXI timers; DPU is linked by v++" [current_project]

# ------------------------------------------------------------------------------- validate and export
step "validating"
assign_bd_address
validate_bd_design
save_bd_design

set after {}
foreach t {axi_intc_0 axi_timer_0 axi_timer_1 axi_timer_2} { lappend after $t [seg_offset $t] }
puts "addresses after:  $after"
if {$before ne $after} { die "timer/intc addresses changed ($before -> $after); the PWM code expects the old ones" }

step "generating output products and exporting the platform"
generate_target all $bd_file
set xsa [file join $out_dir reefwatch_kv260_platform.xsa]
# property names (PFM.CLOCK etc.) and export form as AMD's DPU TRD platform scripts
# (xilinx_zcu102_base pfm_decls.tcl / xsa.tcl); (pre-synthesis "hw" platform, no bitstream; v++ builds it)
set_property platform.platform_state "pre_synth" [current_project]   ;# as AMD xsa.tcl
write_hw_platform -hw -force -file $xsa

puts "\n=== done"
puts "  platform project: [file join $out_dir reefwatch_kv260_platform.xpr]"
puts "  extensible XSA:   $xsa"
puts "  timers/intc unchanged at: $after"
puts "  Vitis clock ids:  0=100 MHz, 1=200 MHz (default), 2=400 MHz, 3=300 MHz (DPU aclk), 4=600 MHz (DPU ap_clk_2)"
puts "  Next: Vitis platform (tutorial step 2) from this XSA, then v++ link of the DPU."
