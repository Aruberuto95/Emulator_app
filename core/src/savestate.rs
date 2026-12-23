use crate::emulator::{Emulator, EmulatorState};
use serde_json::{Map, Value};
use std::path::{Path, PathBuf};

const NDS_LEGACY_PLACEHOLDER: &str =
    "LOAD_STATE_ERROR This slot holds an obsolete NDS placeholder state; save again to replace it";
const MAX_JSON_STATE_BYTES: usize = 2 * 1024 * 1024;
const HEX_DIGITS: &[u8; 16] = b"0123456789abcdef";

const GBC_HDMA_KEYS: &[&str] = &[
    "gbc_mmu_hdma_active",
    "gbc_mmu_hdma_src",
    "gbc_mmu_hdma_dst",
    "gbc_mmu_hdma_blocks",
];

// One declaration per console family drives key filtering, serialization, and
// restoration so save/load/unknown-key tracking cannot drift apart.
macro_rules! gba_resume_fields {
    ($visit:ident, $emu:expr) => {
        $visit!($emu;
            "gba_ppu_cycle_accumulator" => gba_ppu.cycle_accumulator,
            "gba_ppu_frame_completed" => gba_ppu.frame_completed,
            "gba_apu_frame_seq_timer" => gba_mmu.apu.frame_seq_timer,
            "gba_apu_frame_seq_step" => gba_mmu.apu.frame_seq_step,
            "gba_apu_psg_cycle_acc" => gba_mmu.apu.psg_cycle_acc,
            "gba_apu_ch1_enabled" => gba_mmu.apu.ch1.enabled,
            "gba_apu_ch1_duty" => gba_mmu.apu.ch1.duty,
            "gba_apu_ch1_duty_pointer" => gba_mmu.apu.ch1.duty_pointer,
            "gba_apu_ch1_length_enabled" => gba_mmu.apu.ch1.length_enabled,
            "gba_apu_ch1_length_counter" => gba_mmu.apu.ch1.length_counter,
            "gba_apu_ch1_period" => gba_mmu.apu.ch1.period,
            "gba_apu_ch1_period_timer" => gba_mmu.apu.ch1.period_timer,
            "gba_apu_ch1_volume" => gba_mmu.apu.ch1.volume,
            "gba_apu_ch1_env_enabled" => gba_mmu.apu.ch1.env_enabled,
            "gba_apu_ch1_env_period" => gba_mmu.apu.ch1.env_period,
            "gba_apu_ch1_env_timer" => gba_mmu.apu.ch1.env_timer,
            "gba_apu_ch1_env_direction" => gba_mmu.apu.ch1.env_direction,
            "gba_apu_ch1_env_initial_volume" => gba_mmu.apu.ch1.env_initial_volume,
            "gba_apu_ch1_sweep_enabled" => gba_mmu.apu.ch1.sweep_enabled,
            "gba_apu_ch1_sweep_period" => gba_mmu.apu.ch1.sweep_period,
            "gba_apu_ch1_sweep_timer" => gba_mmu.apu.ch1.sweep_timer,
            "gba_apu_ch1_sweep_shift" => gba_mmu.apu.ch1.sweep_shift,
            "gba_apu_ch1_sweep_direction" => gba_mmu.apu.ch1.sweep_direction,
            "gba_apu_ch1_shadow_frequency" => gba_mmu.apu.ch1.shadow_frequency,
            "gba_apu_ch2_enabled" => gba_mmu.apu.ch2.enabled,
            "gba_apu_ch2_duty" => gba_mmu.apu.ch2.duty,
            "gba_apu_ch2_duty_pointer" => gba_mmu.apu.ch2.duty_pointer,
            "gba_apu_ch2_length_enabled" => gba_mmu.apu.ch2.length_enabled,
            "gba_apu_ch2_length_counter" => gba_mmu.apu.ch2.length_counter,
            "gba_apu_ch2_period" => gba_mmu.apu.ch2.period,
            "gba_apu_ch2_period_timer" => gba_mmu.apu.ch2.period_timer,
            "gba_apu_ch2_volume" => gba_mmu.apu.ch2.volume,
            "gba_apu_ch2_env_enabled" => gba_mmu.apu.ch2.env_enabled,
            "gba_apu_ch2_env_period" => gba_mmu.apu.ch2.env_period,
            "gba_apu_ch2_env_timer" => gba_mmu.apu.ch2.env_timer,
            "gba_apu_ch2_env_direction" => gba_mmu.apu.ch2.env_direction,
            "gba_apu_ch2_env_initial_volume" => gba_mmu.apu.ch2.env_initial_volume,
            "gba_apu_ch3_enabled" => gba_mmu.apu.ch3.enabled,
            "gba_apu_ch3_dac_enabled" => gba_mmu.apu.ch3.dac_enabled,
            "gba_apu_ch3_length_enabled" => gba_mmu.apu.ch3.length_enabled,
            "gba_apu_ch3_length_counter" => gba_mmu.apu.ch3.length_counter,
            "gba_apu_ch3_period" => gba_mmu.apu.ch3.period,
            "gba_apu_ch3_period_timer" => gba_mmu.apu.ch3.period_timer,
            "gba_apu_ch3_volume_shift" => gba_mmu.apu.ch3.volume_shift,
            "gba_apu_ch3_sample_pointer" => gba_mmu.apu.ch3.sample_pointer,
            "gba_apu_ch4_enabled" => gba_mmu.apu.ch4.enabled,
            "gba_apu_ch4_length_enabled" => gba_mmu.apu.ch4.length_enabled,
            "gba_apu_ch4_length_counter" => gba_mmu.apu.ch4.length_counter,
            "gba_apu_ch4_volume" => gba_mmu.apu.ch4.volume,
            "gba_apu_ch4_env_enabled" => gba_mmu.apu.ch4.env_enabled,
            "gba_apu_ch4_env_period" => gba_mmu.apu.ch4.env_period,
            "gba_apu_ch4_env_timer" => gba_mmu.apu.ch4.env_timer,
            "gba_apu_ch4_env_direction" => gba_mmu.apu.ch4.env_direction,
            "gba_apu_ch4_env_initial_volume" => gba_mmu.apu.ch4.env_initial_volume,
            "gba_apu_ch4_lfsr" => gba_mmu.apu.ch4.lfsr,
            "gba_apu_ch4_divisor" => gba_mmu.apu.ch4.divisor,
            "gba_apu_ch4_shift_clock" => gba_mmu.apu.ch4.shift_clock,
            "gba_apu_ch4_width_7bit" => gba_mmu.apu.ch4.width_7bit,
            "gba_apu_ch4_period_timer" => gba_mmu.apu.ch4.period_timer,
        )
    };
}

macro_rules! gbc_core_fields {
    ($visit:ident, $emu:expr) => {
        $visit!($emu;
            "gbc_cpu_pc" => gbc_cpu.registers.pc,
            "gbc_cpu_sp" => gbc_cpu.registers.sp,
            "gbc_cpu_a" => gbc_cpu.registers.a,
            "gbc_cpu_f" => gbc_cpu.registers.f,
            "gbc_cpu_b" => gbc_cpu.registers.b,
            "gbc_cpu_c" => gbc_cpu.registers.c,
            "gbc_cpu_d" => gbc_cpu.registers.d,
            "gbc_cpu_e" => gbc_cpu.registers.e,
            "gbc_cpu_h" => gbc_cpu.registers.h,
            "gbc_cpu_l" => gbc_cpu.registers.l,
            "gbc_cpu_ime" => gbc_cpu.ime,
            "gbc_cpu_halted" => gbc_cpu.halted,
            "gbc_cpu_double_speed" => gbc_cpu.double_speed,
            "gbc_cpu_ei_delay" => gbc_cpu.ei_delay,
            "gbc_cpu_stop_mode" => gbc_cpu.stop_mode,
            "gbc_cpu_stop_cycles_left" => gbc_cpu.stop_cycles_left,
            "gbc_cpu_div_counter" => gbc_cpu.div_counter,
            "gbc_mmu_ie" => gbc_mmu.ie,
            "gbc_mmu_bcps" => gbc_mmu.bcps,
            "gbc_mmu_ocps" => gbc_mmu.ocps,
            "gbc_mmu_mbc_rom_bank" => gbc_mmu.mbc.rom_bank,
            "gbc_mmu_mbc_ram_bank_or_rtc_reg" => gbc_mmu.mbc.ram_bank_or_rtc_reg,
            "gbc_mmu_mbc_ram_rtc_enabled" => gbc_mmu.mbc.ram_rtc_enabled,
            "gbc_mmu_mbc_latch_state" => gbc_mmu.mbc.latch_state,
            "gbc_mmu_mbc_rtc_seconds" => gbc_mmu.mbc.rtc.seconds,
            "gbc_mmu_mbc_rtc_minutes" => gbc_mmu.mbc.rtc.minutes,
            "gbc_mmu_mbc_rtc_hours" => gbc_mmu.mbc.rtc.hours,
            "gbc_mmu_mbc_rtc_days" => gbc_mmu.mbc.rtc.days,
            "gbc_mmu_mbc_rtc_halt" => gbc_mmu.mbc.rtc.halt,
            "gbc_mmu_mbc_rtc_day_overflow" => gbc_mmu.mbc.rtc.day_overflow,
            "gbc_mmu_mbc_rtc_cycle_accumulator" => gbc_mmu.mbc.rtc.cycle_accumulator,
            "gbc_mmu_mbc_rtc_latched_seconds" => gbc_mmu.mbc.rtc.latched_seconds,
            "gbc_mmu_mbc_rtc_latched_minutes" => gbc_mmu.mbc.rtc.latched_minutes,
            "gbc_mmu_mbc_rtc_latched_hours" => gbc_mmu.mbc.rtc.latched_hours,
            "gbc_mmu_mbc_rtc_latched_days_low" => gbc_mmu.mbc.rtc.latched_days_low,
            "gbc_mmu_mbc_rtc_latched_days_high" => gbc_mmu.mbc.rtc.latched_days_high,
            "gbc_ppu_cycle_accumulator" => gbc_ppu.cycle_accumulator,
            "gbc_apu_frame_seq_timer" => gbc_mmu.apu.frame_seq_timer,
            "gbc_apu_frame_seq_step" => gbc_mmu.apu.frame_seq_step,
            "gbc_apu_ch1_enabled" => gbc_mmu.apu.ch1.enabled,
            "gbc_apu_ch1_duty" => gbc_mmu.apu.ch1.duty,
            "gbc_apu_ch1_duty_pointer" => gbc_mmu.apu.ch1.duty_pointer,
            "gbc_apu_ch1_length_enabled" => gbc_mmu.apu.ch1.length_enabled,
            "gbc_apu_ch1_length_counter" => gbc_mmu.apu.ch1.length_counter,
            "gbc_apu_ch1_period" => gbc_mmu.apu.ch1.period,
            "gbc_apu_ch1_period_timer" => gbc_mmu.apu.ch1.period_timer,
            "gbc_apu_ch1_volume" => gbc_mmu.apu.ch1.volume,
            "gbc_apu_ch1_env_enabled" => gbc_mmu.apu.ch1.env_enabled,
            "gbc_apu_ch1_env_period" => gbc_mmu.apu.ch1.env_period,
            "gbc_apu_ch1_env_timer" => gbc_mmu.apu.ch1.env_timer,
            "gbc_apu_ch1_env_direction" => gbc_mmu.apu.ch1.env_direction,
            "gbc_apu_ch1_env_initial_volume" => gbc_mmu.apu.ch1.env_initial_volume,
            "gbc_apu_ch1_sweep_enabled" => gbc_mmu.apu.ch1.sweep_enabled,
            "gbc_apu_ch1_sweep_period" => gbc_mmu.apu.ch1.sweep_period,
            "gbc_apu_ch1_sweep_timer" => gbc_mmu.apu.ch1.sweep_timer,
            "gbc_apu_ch1_sweep_shift" => gbc_mmu.apu.ch1.sweep_shift,
            "gbc_apu_ch1_sweep_direction" => gbc_mmu.apu.ch1.sweep_direction,
            "gbc_apu_ch1_shadow_frequency" => gbc_mmu.apu.ch1.shadow_frequency,
            "gbc_apu_ch2_enabled" => gbc_mmu.apu.ch2.enabled,
            "gbc_apu_ch2_duty" => gbc_mmu.apu.ch2.duty,
            "gbc_apu_ch2_duty_pointer" => gbc_mmu.apu.ch2.duty_pointer,
            "gbc_apu_ch2_length_enabled" => gbc_mmu.apu.ch2.length_enabled,
            "gbc_apu_ch2_length_counter" => gbc_mmu.apu.ch2.length_counter,
            "gbc_apu_ch2_period" => gbc_mmu.apu.ch2.period,
            "gbc_apu_ch2_period_timer" => gbc_mmu.apu.ch2.period_timer,
            "gbc_apu_ch2_volume" => gbc_mmu.apu.ch2.volume,
            "gbc_apu_ch2_env_enabled" => gbc_mmu.apu.ch2.env_enabled,
            "gbc_apu_ch2_env_period" => gbc_mmu.apu.ch2.env_period,
            "gbc_apu_ch2_env_timer" => gbc_mmu.apu.ch2.env_timer,
            "gbc_apu_ch2_env_direction" => gbc_mmu.apu.ch2.env_direction,
            "gbc_apu_ch2_env_initial_volume" => gbc_mmu.apu.ch2.env_initial_volume,
            "gbc_apu_ch3_enabled" => gbc_mmu.apu.ch3.enabled,
            "gbc_apu_ch3_dac_enabled" => gbc_mmu.apu.ch3.dac_enabled,
            "gbc_apu_ch3_length_enabled" => gbc_mmu.apu.ch3.length_enabled,
            "gbc_apu_ch3_length_counter" => gbc_mmu.apu.ch3.length_counter,
            "gbc_apu_ch3_period" => gbc_mmu.apu.ch3.period,
            "gbc_apu_ch3_period_timer" => gbc_mmu.apu.ch3.period_timer,
            "gbc_apu_ch3_volume_shift" => gbc_mmu.apu.ch3.volume_shift,
            "gbc_apu_ch3_sample_pointer" => gbc_mmu.apu.ch3.sample_pointer,
            "gbc_apu_ch4_enabled" => gbc_mmu.apu.ch4.enabled,
            "gbc_apu_ch4_length_enabled" => gbc_mmu.apu.ch4.length_enabled,
            "gbc_apu_ch4_length_counter" => gbc_mmu.apu.ch4.length_counter,
            "gbc_apu_ch4_volume" => gbc_mmu.apu.ch4.volume,
            "gbc_apu_ch4_env_enabled" => gbc_mmu.apu.ch4.env_enabled,
            "gbc_apu_ch4_env_period" => gbc_mmu.apu.ch4.env_period,
            "gbc_apu_ch4_env_timer" => gbc_mmu.apu.ch4.env_timer,
            "gbc_apu_ch4_env_direction" => gbc_mmu.apu.ch4.env_direction,
            "gbc_apu_ch4_env_initial_volume" => gbc_mmu.apu.ch4.env_initial_volume,
            "gbc_apu_ch4_lfsr" => gbc_mmu.apu.ch4.lfsr,
            "gbc_apu_ch4_divisor" => gbc_mmu.apu.ch4.divisor,
            "gbc_apu_ch4_shift_clock" => gbc_mmu.apu.ch4.shift_clock,
            "gbc_apu_ch4_width_7bit" => gbc_mmu.apu.ch4.width_7bit,
            "gbc_apu_ch4_period_timer" => gbc_mmu.apu.ch4.period_timer,
        )
    };
}

macro_rules! gba_core_fields {
    ($visit:ident, $emu:expr) => {
        $visit!($emu;
            "gba_cpu_r0" => gba_cpu.registers.gpr[0],
            "gba_cpu_r1" => gba_cpu.registers.gpr[1],
            "gba_cpu_r2" => gba_cpu.registers.gpr[2],
            "gba_cpu_r3" => gba_cpu.registers.gpr[3],
            "gba_cpu_r4" => gba_cpu.registers.gpr[4],
            "gba_cpu_r5" => gba_cpu.registers.gpr[5],
            "gba_cpu_r6" => gba_cpu.registers.gpr[6],
            "gba_cpu_r7" => gba_cpu.registers.gpr[7],
            "gba_cpu_r8" => gba_cpu.registers.gpr[8],
            "gba_cpu_r9" => gba_cpu.registers.gpr[9],
            "gba_cpu_r10" => gba_cpu.registers.gpr[10],
            "gba_cpu_r11" => gba_cpu.registers.gpr[11],
            "gba_cpu_r12" => gba_cpu.registers.gpr[12],
            "gba_cpu_r13" => gba_cpu.registers.gpr[13],
            "gba_cpu_r14" => gba_cpu.registers.gpr[14],
            "gba_cpu_r15" => gba_cpu.registers.gpr[15],
            "gba_cpu_cpsr" => gba_cpu.registers.cpsr,
            "gba_cpu_spsr" => gba_cpu.registers.spsr,
            "gba_cpu_halted" => gba_cpu.halted,
            "gba_mmu_waitcnt" => gba_mmu.waitcnt,
            "gba_mmu_ie" => gba_mmu.ie,
            "gba_mmu_if" => gba_mmu.r_if,
            "gba_mmu_ime" => gba_mmu.ime,
            "gba_flash_bank" => gba_mmu.flash.bank,
            "gba_cpu_r13_usr" => gba_cpu.registers.r13_usr,
            "gba_cpu_r14_usr" => gba_cpu.registers.r14_usr,
            "gba_cpu_r13_svc" => gba_cpu.registers.r13_svc,
            "gba_cpu_r14_svc" => gba_cpu.registers.r14_svc,
            "gba_cpu_spsr_svc" => gba_cpu.registers.spsr_svc,
            "gba_cpu_r13_irq" => gba_cpu.registers.r13_irq,
            "gba_cpu_r14_irq" => gba_cpu.registers.r14_irq,
            "gba_cpu_spsr_irq" => gba_cpu.registers.spsr_irq,
            "gba_cpu_r13_abt" => gba_cpu.registers.r13_abt,
            "gba_cpu_r14_abt" => gba_cpu.registers.r14_abt,
            "gba_cpu_spsr_abt" => gba_cpu.registers.spsr_abt,
            "gba_cpu_r13_und" => gba_cpu.registers.r13_und,
            "gba_cpu_r14_und" => gba_cpu.registers.r14_und,
            "gba_cpu_spsr_und" => gba_cpu.registers.spsr_und,
            "gba_cpu_r13_fiq" => gba_cpu.registers.r13_fiq,
            "gba_cpu_r14_fiq" => gba_cpu.registers.r14_fiq,
            "gba_cpu_spsr_fiq" => gba_cpu.registers.spsr_fiq,
            "gba_apu_fifo_a_write_ptr" => gba_mmu.apu.fifo_a.write_ptr,
            "gba_apu_fifo_a_read_ptr" => gba_mmu.apu.fifo_a.read_ptr,
            "gba_apu_fifo_a_count" => gba_mmu.apu.fifo_a.count,
            "gba_apu_fifo_b_write_ptr" => gba_mmu.apu.fifo_b.write_ptr,
            "gba_apu_fifo_b_read_ptr" => gba_mmu.apu.fifo_b.read_ptr,
            "gba_apu_fifo_b_count" => gba_mmu.apu.fifo_b.count,
            "gba_apu_dma_request_a" => gba_mmu.apu.dma_request_a,
            "gba_apu_dma_request_b" => gba_mmu.apu.dma_request_b,
            "gba_apu_current_sample_a" => gba_mmu.apu.current_sample_a,
            "gba_apu_current_sample_b" => gba_mmu.apu.current_sample_b,
            "gba_apu_soundcnt_h" => gba_mmu.apu.soundcnt_h,
            "gba_apu_soundcnt_x" => gba_mmu.apu.soundcnt_x,
            "gba_apu_soundbias" => gba_mmu.apu.soundbias,
            "gba_apu_nr50" => gba_mmu.apu.nr50,
            "gba_apu_nr51" => gba_mmu.apu.nr51,
            "gba_dma_ch0_sad" => gba_mmu.dma.channels[0].sad,
            "gba_dma_ch0_dad" => gba_mmu.dma.channels[0].dad,
            "gba_dma_ch0_count" => gba_mmu.dma.channels[0].count,
            "gba_dma_ch0_control" => gba_mmu.dma.channels[0].control,
            "gba_dma_ch0_cur_src" => gba_mmu.dma.channels[0].cur_src,
            "gba_dma_ch0_cur_dest" => gba_mmu.dma.channels[0].cur_dest,
            "gba_dma_ch0_cur_count" => gba_mmu.dma.channels[0].cur_count,
            "gba_dma_ch0_active" => gba_mmu.dma.channels[0].active,
            "gba_dma_ch1_sad" => gba_mmu.dma.channels[1].sad,
            "gba_dma_ch1_dad" => gba_mmu.dma.channels[1].dad,
            "gba_dma_ch1_count" => gba_mmu.dma.channels[1].count,
            "gba_dma_ch1_control" => gba_mmu.dma.channels[1].control,
            "gba_dma_ch1_cur_src" => gba_mmu.dma.channels[1].cur_src,
            "gba_dma_ch1_cur_dest" => gba_mmu.dma.channels[1].cur_dest,
            "gba_dma_ch1_cur_count" => gba_mmu.dma.channels[1].cur_count,
            "gba_dma_ch1_active" => gba_mmu.dma.channels[1].active,
            "gba_dma_ch2_sad" => gba_mmu.dma.channels[2].sad,
            "gba_dma_ch2_dad" => gba_mmu.dma.channels[2].dad,
            "gba_dma_ch2_count" => gba_mmu.dma.channels[2].count,
            "gba_dma_ch2_control" => gba_mmu.dma.channels[2].control,
            "gba_dma_ch2_cur_src" => gba_mmu.dma.channels[2].cur_src,
            "gba_dma_ch2_cur_dest" => gba_mmu.dma.channels[2].cur_dest,
            "gba_dma_ch2_cur_count" => gba_mmu.dma.channels[2].cur_count,
            "gba_dma_ch2_active" => gba_mmu.dma.channels[2].active,
            "gba_dma_ch3_sad" => gba_mmu.dma.channels[3].sad,
            "gba_dma_ch3_dad" => gba_mmu.dma.channels[3].dad,
            "gba_dma_ch3_count" => gba_mmu.dma.channels[3].count,
            "gba_dma_ch3_control" => gba_mmu.dma.channels[3].control,
            "gba_dma_ch3_cur_src" => gba_mmu.dma.channels[3].cur_src,
            "gba_dma_ch3_cur_dest" => gba_mmu.dma.channels[3].cur_dest,
            "gba_dma_ch3_cur_count" => gba_mmu.dma.channels[3].cur_count,
            "gba_dma_ch3_active" => gba_mmu.dma.channels[3].active,
            "gba_timer_ch0_counter" => gba_mmu.timers[0].counter,
            "gba_timer_ch0_reload" => gba_mmu.timers[0].reload,
            "gba_timer_ch0_control" => gba_mmu.timers[0].control,
            "gba_timer_ch0_cycle_accumulator" => gba_mmu.timers[0].cycle_accumulator,
            "gba_timer_ch0_overflowed" => gba_mmu.timers[0].overflowed,
            "gba_timer_ch1_counter" => gba_mmu.timers[1].counter,
            "gba_timer_ch1_reload" => gba_mmu.timers[1].reload,
            "gba_timer_ch1_control" => gba_mmu.timers[1].control,
            "gba_timer_ch1_cycle_accumulator" => gba_mmu.timers[1].cycle_accumulator,
            "gba_timer_ch1_overflowed" => gba_mmu.timers[1].overflowed,
            "gba_timer_ch2_counter" => gba_mmu.timers[2].counter,
            "gba_timer_ch2_reload" => gba_mmu.timers[2].reload,
            "gba_timer_ch2_control" => gba_mmu.timers[2].control,
            "gba_timer_ch2_cycle_accumulator" => gba_mmu.timers[2].cycle_accumulator,
            "gba_timer_ch2_overflowed" => gba_mmu.timers[2].overflowed,
            "gba_timer_ch3_counter" => gba_mmu.timers[3].counter,
            "gba_timer_ch3_reload" => gba_mmu.timers[3].reload,
            "gba_timer_ch3_control" => gba_mmu.timers[3].control,
            "gba_timer_ch3_cycle_accumulator" => gba_mmu.timers[3].cycle_accumulator,
            "gba_timer_ch3_overflowed" => gba_mmu.timers[3].overflowed,
        )
    };
}

macro_rules! field_keys {
    ($emu:expr; $($key:literal => $($seg:ident $([$idx:literal])?).+),* $(,)?) => {
        &[$($key),*]
    };
}

const GBA_RESUME_KEYS: &[&str] = gba_resume_fields!(field_keys, ());
const GBC_CORE_KEYS: &[&str] = gbc_core_fields!(field_keys, ());
const GBA_CORE_KEYS: &[&str] = gba_core_fields!(field_keys, ());

const EXTRA_KNOWN_KEYS: &[&str] = &[
    "state_version",
    "state_hash",
    "rom_hash",
    "console_type",
    "playback_state",
    "ticks",
    "player_x",
    "player_y",
    "buttons",
    "speed",
    "frame_skip",
    "cpu_cycles",
    "rendered_frames",
    "up",
    "down",
    "left",
    "right",
    "a",
    "b",
    "start",
    "select",
    "l",
    "r",
    "gbc_rom_loaded",
    "gbc_mmu_vram",
    "gbc_mmu_wram",
    "gbc_mmu_oam",
    "gbc_mmu_io",
    "gbc_mmu_hram",
    "gbc_mmu_bg_palette_ram",
    "gbc_mmu_obj_palette_ram",
    "gbc_mmu_mbc_ram",
    "gbc_apu_ch3_wave_ram",
    "gba_rom_loaded",
    "gba_flash_state",
    "gba_mmu_ewram",
    "gba_mmu_iwram",
    "gba_mmu_palette_ram",
    "gba_mmu_vram",
    "gba_mmu_oam",
    "gba_mmu_io",
    "gba_flash_data",
    "gba_cpu_r8_usr",
    "gba_cpu_r8_fiq",
    "gba_cpu_pipeline",
    "gba_apu_fifo_a_buffer",
    "gba_apu_fifo_b_buffer",
    "gba_apu_ch3_wave_ram",
];

/// Lightweight NDS-only scratch target for validating a snapshot without
/// allocating GBC, GBA, raw video, or audio buffers (~10+ MB saved per load).
struct NdsScratch {
    arm9: crate::nds::cpu::Arm9Cpu,
    arm7: crate::nds::cpu::Arm7Cpu,
    mmu: crate::nds::mmu::NdsMmu,
    ppu: crate::nds::ppu::NdsPpu,
    front_video: Vec<u16>,
    ticks: u32,
    cpu_cycles: u64,
    rendered_frames: u32,
    state: EmulatorState,
    arm9_ahead: u32,
    arm7_ahead: u32,
    discard_next_frame: bool,
}

impl NdsScratch {
    fn new(backup_kind: crate::nds::backup::BackupKind) -> Self {
        let mut mmu = crate::nds::mmu::NdsMmu::new();
        mmu.backup = crate::nds::backup::NdsBackup::new(backup_kind);
        Self {
            arm9: crate::nds::cpu::Arm9Cpu::new(),
            arm7: crate::nds::cpu::Arm7Cpu::new(),
            mmu,
            ppu: crate::nds::ppu::NdsPpu::new(),
            front_video: vec![0u16; 256 * 384],
            ticks: 0,
            cpu_cycles: 0,
            rendered_frames: 0,
            state: EmulatorState::Splash,
            arm9_ahead: 0,
            arm7_ahead: 0,
            discard_next_frame: false,
        }
    }
}

fn read_json_state(path: &Path) -> Result<Value, String> {
    use std::io::Read;
    let file = std::fs::File::open(path).map_err(|e| format!("LOAD_STATE_ERROR {e}"))?;
    let mut content = String::new();
    file.take(MAX_JSON_STATE_BYTES as u64 + 1)
        .read_to_string(&mut content)
        .map_err(|e| format!("LOAD_STATE_ERROR {e}"))?;
    if content.len() > MAX_JSON_STATE_BYTES {
        return Err("LOAD_STATE_ERROR State file too large".to_string());
    }
    let value: Value = serde_json::from_str(&content)
        .map_err(|e| format!("LOAD_STATE_ERROR Invalid JSON: {e}"))?;
    if !value.is_object() {
        return Err("LOAD_STATE_ERROR Invalid JSON object".to_string());
    }
    Ok(value)
}

/// Zero-per-byte-alloc lowercase hex encoder (1 allocation total).
fn to_hex(bytes: &[u8]) -> String {
    let mut out = Vec::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX_DIGITS[(b >> 4) as usize]);
        out.push(HEX_DIGITS[(b & 0x0F) as usize]);
    }
    // SAFETY: HEX_DIGITS contains only ASCII hex bytes.
    String::from_utf8(out).unwrap_or_default()
}

#[inline]
fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Zero-per-byte-alloc hex decoder preserving legacy pair-skipping semantics.
fn from_hex(hex: &str) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(hex.len() / 2);
    let mut chars = hex.chars();
    while let (Some(c1), Some(c2)) = (chars.next(), chars.next()) {
        if c1.is_ascii() && c2.is_ascii() {
            if let (Some(hi), Some(lo)) = (hex_nibble(c1 as u8), hex_nibble(c2 as u8)) {
                bytes.push((hi << 4) | lo);
            }
        }
    }
    bytes
}

fn restore_region(region: &mut Vec<u8>, hex: &str) {
    let bytes = from_hex(hex);
    if bytes.len() == region.len() {
        *region = bytes;
    }
}

fn restore_array(dst: &mut [u8], hex: &str) {
    let bytes = from_hex(hex);
    if bytes.len() == dst.len() {
        dst.copy_from_slice(&bytes);
    }
}

fn restore_i8_array(dst: &mut [i8], hex: &str) {
    let bytes = from_hex(hex);
    for (slot, &b) in dst.iter_mut().zip(bytes.iter()) {
        *slot = b as i8;
    }
}

fn get_json_bool(json: &Value, key: &str) -> Option<bool> {
    json.get(key).or_else(|| json.get("buttons")?.get(key))?.as_bool()
}

fn get_json_string(json: &Value, key: &str) -> Option<String> {
    json.get(key)?.as_str().map(str::to_owned)
}

fn get_json_number(json: &Value, key: &str) -> Option<String> {
    let value = json.get(key).or_else(|| json.get("buttons")?.get(key))?;
    value.is_number().then(|| value.to_string())
}

fn get_json_array_of_numbers(json: &Value, key: &str) -> Option<Vec<u32>> {
    json.get(key)?
        .as_array()?
        .iter()
        .map(|value| value.as_u64().and_then(|n| u32::try_from(n).ok()))
        .collect()
}

fn json_scalar_text(json: &Value, key: &str) -> Option<String> {
    json.get(key).map(Value::to_string)
}

fn json_scalar<T: std::str::FromStr>(json: &Value, key: &str) -> Option<T> {
    json_scalar_text(json, key)?.parse().ok()
}

fn scalar_parses_like<T: std::str::FromStr>(raw: &str, _field: &T) -> bool {
    raw.parse::<T>().is_ok()
}

fn to_json_val<T: ToString>(v: &T) -> Value {
    // Parse scalar text once only for numeric/bool uniformity; integers/bools
    // stay exact JSON numbers/booleans without string quoting.
    serde_json::from_str(&v.to_string()).unwrap_or_else(|_| Value::String(v.to_string()))
}

fn put_u32_slice(map: &mut Map<String, Value>, key: &str, vals: &[u32]) {
    map.insert(
        key.to_string(),
        Value::Array(vals.iter().map(|&x| Value::from(x)).collect()),
    );
}

fn validate_gba_resume(json: &Value, emu: &Emulator) -> Result<(), String> {
    macro_rules! check_fields {
        ($emu:expr; $($key:literal => $($seg:ident $([$idx:literal])?).+),* $(,)?) => {
            $(
                if let Some(raw) = json_scalar_text(json, $key) {
                    if !scalar_parses_like(&raw, &$emu.$($seg $([$idx])?).+) {
                        return Err(format!("LOAD_STATE_ERROR Invalid {}", $key));
                    }
                }
            )*
        };
    }
    gba_resume_fields!(check_fields, emu);
    for (key, limit) in [
        ("gba_ppu_cycle_accumulator", 1232u32),
        ("gba_apu_frame_seq_timer", 8192),
        ("gba_apu_frame_seq_step", 8),
        ("gba_apu_psg_cycle_acc", 4),
    ] {
        if json_scalar::<u32>(json, key).is_some_and(|value| value >= limit) {
            return Err(format!("LOAD_STATE_ERROR Invalid {key}"));
        }
    }
    if let Some(hex) = get_json_string(json, "gba_apu_ch3_wave_ram") {
        if hex.len() != 32 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err("LOAD_STATE_ERROR Invalid gba_apu_ch3_wave_ram".to_string());
        }
    }
    Ok(())
}

fn save_gba_resume(emu: &Emulator, map: &mut Map<String, Value>) {
    macro_rules! write_fields {
        ($emu:expr; $($key:literal => $($seg:ident $([$idx:literal])?).+),* $(,)?) => {
            $(map.insert($key.to_string(), to_json_val(&$emu.$($seg $([$idx])?).+));)*
        };
    }
    gba_resume_fields!(write_fields, emu);
    map.insert(
        "gba_apu_ch3_wave_ram".to_string(),
        Value::from(to_hex(&emu.gba_mmu.apu.ch3.wave_ram)),
    );
}

fn restore_gba_resume(emu: &mut Emulator, json: &Value) {
    macro_rules! read_fields {
        ($emu:expr; $($key:literal => $($seg:ident $([$idx:literal])?).+),* $(,)?) => {
            $($emu.$($seg $([$idx])?).+ = json_scalar(json, $key).unwrap_or_default();)*
        };
    }
    gba_resume_fields!(read_fields, emu);
    emu.gba_mmu.apu.ch3.wave_ram = [0; 16];
    if let Some(hex) = get_json_string(json, "gba_apu_ch3_wave_ram") {
        restore_array(&mut emu.gba_mmu.apu.ch3.wave_ram, &hex);
    }
    if json_scalar_text(json, "gba_ppu_cycle_accumulator").is_none() {
        emu.gba_ppu.cycle_accumulator = if emu.gba_mmu.io[4] & 2 != 0 { 960 } else { 0 };
    }
}

fn validate_gbc_hdma(json: &Value) -> Result<(), String> {
    let active = json_scalar::<bool>(json, "gbc_mmu_hdma_active").unwrap_or(false);
    let blocks = json_scalar::<u8>(json, "gbc_mmu_hdma_blocks").unwrap_or(0);
    for key in GBC_HDMA_KEYS {
        if let Some(raw) = json_scalar_text(json, key) {
            let valid = match *key {
                "gbc_mmu_hdma_active" => raw.parse::<bool>().is_ok(),
                "gbc_mmu_hdma_blocks" => raw.parse::<u8>().is_ok(),
                _ => raw.parse::<u16>().is_ok(),
            };
            if !valid {
                return Err(format!("LOAD_STATE_ERROR Invalid {key}"));
            }
        }
    }
    if blocks > 128
        || (active
            && (blocks == 0 || GBC_HDMA_KEYS.iter().any(|key| json_scalar_text(json, key).is_none())))
    {
        return Err("LOAD_STATE_ERROR Invalid GBC HDMA transfer".to_string());
    }
    Ok(())
}

fn restore_gbc_hdma(emu: &mut Emulator, json: &Value) {
    emu.gbc_mmu.hdma_active = json_scalar(json, "gbc_mmu_hdma_active").unwrap_or(false);
    emu.gbc_mmu.hdma_src = json_scalar(json, "gbc_mmu_hdma_src").unwrap_or(0);
    emu.gbc_mmu.hdma_dst = json_scalar(json, "gbc_mmu_hdma_dst").unwrap_or(0x8000);
    emu.gbc_mmu.hdma_blocks = json_scalar(json, "gbc_mmu_hdma_blocks").unwrap_or(0);
    if json_scalar_text(json, "gbc_mmu_hdma_active").is_none() {
        emu.gbc_mmu.io[0x55] |= 0x80;
    }
}

pub(crate) fn parse_extra_fields(json: &Value) -> Vec<(String, String)> {
    json.as_object()
        .into_iter()
        .flatten()
        .filter(|(key, _)| {
            let k = key.as_str();
            !EXTRA_KNOWN_KEYS.contains(&k)
                && !GBC_CORE_KEYS.contains(&k)
                && !GBA_CORE_KEYS.contains(&k)
                && !GBA_RESUME_KEYS.contains(&k)
                && !GBC_HDMA_KEYS.contains(&k)
        })
        .map(|(key, value)| (key.clone(), value.to_string()))
        .collect()
}

fn parse_required<T: std::str::FromStr>(
    content: &Value,
    key: &str,
    label: &str,
) -> Result<T, String> {
    let raw = get_json_number(content, key).ok_or_else(|| format!("LOAD_STATE_ERROR Missing {key}"))?;
    raw.parse::<T>().map_err(|_| format!("LOAD_STATE_ERROR Invalid {label}"))
}

impl Emulator {
    fn validate_state_regions(&self, json: &Value) -> Result<(), String> {
        for (key, len) in [
            ("gbc_mmu_vram", self.gbc_mmu.vram.len()),
            ("gbc_mmu_wram", self.gbc_mmu.wram.len()),
            ("gbc_mmu_oam", self.gbc_mmu.oam.len()),
            ("gbc_mmu_io", self.gbc_mmu.io.len()),
            ("gbc_mmu_hram", self.gbc_mmu.hram.len()),
            ("gbc_mmu_bg_palette_ram", self.gbc_mmu.bg_palette_ram.len()),
            ("gbc_mmu_obj_palette_ram", self.gbc_mmu.obj_palette_ram.len()),
            ("gbc_mmu_mbc_ram", self.gbc_mmu.mbc.ram.len()),
            ("gbc_apu_ch3_wave_ram", self.gbc_mmu.apu.ch3.wave_ram.len()),
            ("gba_mmu_ewram", self.gba_mmu.ewram.len()),
            ("gba_mmu_iwram", self.gba_mmu.iwram.len()),
            ("gba_mmu_palette_ram", self.gba_mmu.palette_ram.len()),
            ("gba_mmu_vram", self.gba_mmu.vram.len()),
            ("gba_mmu_oam", self.gba_mmu.oam.len()),
            ("gba_mmu_io", self.gba_mmu.io.len()),
            ("gba_flash_data", self.gba_mmu.flash.data.len()),
            ("gba_apu_fifo_a_buffer", self.gba_mmu.apu.fifo_a.buffer.len()),
            ("gba_apu_fifo_b_buffer", self.gba_mmu.apu.fifo_b.buffer.len()),
        ] {
            if let Some(value) = json.get(key) {
                if !value
                    .as_str()
                    .is_some_and(|hex| hex.len() == len * 2 && hex.bytes().all(|b| b.is_ascii_hexdigit()))
                {
                    return Err(format!("LOAD_STATE_ERROR Invalid {key}"));
                }
            }
        }
        for (key, len) in [("gba_cpu_pipeline", 2), ("gba_cpu_r8_usr", 5), ("gba_cpu_r8_fiq", 5)] {
            if json.get(key).is_some()
                && !get_json_array_of_numbers(json, key).is_some_and(|v| v.len() == len)
            {
                return Err(format!("LOAD_STATE_ERROR Invalid {key}"));
            }
        }
        Ok(())
    }

    fn legacy_slot_basename(&self, slot: &str) -> String {
        match self.rom_path.file_stem().and_then(|s| s.to_str()) {
            Some(name) => format!("{name}_savestate_{slot}"),
            None => format!("savestate_{slot}"),
        }
    }

    fn slot_basename(&self, slot: &str) -> String {
        match (self.rom_path.file_stem().and_then(|s| s.to_str()), self.rom_hash) {
            (Some(name), Some(hash)) => format!("{name}_{hash:016x}_savestate_{slot}"),
            _ => self.legacy_slot_basename(slot),
        }
    }

    pub fn state_path(&self, slot: &str, base_dir: &str) -> PathBuf {
        let base = Path::new(base_dir);
        let current = base.join(format!("{}.sav", self.slot_basename(slot)));
        let legacy = base.join(format!("{}.sav", self.legacy_slot_basename(slot)));
        if !current.exists() && legacy.exists() {
            legacy
        } else {
            current
        }
    }

    fn snapshot_header(&self) -> crate::snapshot::Header {
        let console = match self.console_type {
            crate::ffi::ConsoleType::Gbc => 0,
            crate::ffi::ConsoleType::Gba => 1,
            crate::ffi::ConsoleType::Nds => 2,
            _ => u8::MAX,
        };
        let rom = &self.nds_mmu.rom;
        let gamecode = rom
            .get(0x0C..0x10)
            .and_then(|s| <[u8; 4]>::try_from(s).ok())
            .unwrap_or([0; 4]);
        crate::snapshot::Header {
            console,
            gamecode,
            rom_len: rom.len() as u64,
            rom_hash: self.rom_hash.unwrap_or(0),
        }
    }

    fn save_nds_snapshot(&mut self, slot: &str, base_dir: &str) -> String {
        let base = Path::new(base_dir);
        let name = self.slot_basename(slot);
        let (sav, tmp) = (base.join(format!("{name}.sav")), base.join(format!("{name}.tmp")));
        let (safe_sav, safe_tmp) = match (
            crate::rom::validate_path_safety(&sav, base),
            crate::rom::validate_path_safety(&tmp, base),
        ) {
            (Ok(a), Ok(b)) => (a, b),
            _ => return "SAVE_STATE_ERROR Path traversal detected".to_string(),
        };
        if std::env::var("MOCK_DISK_FULL").unwrap_or_default() == "1" {
            return "SAVE_STATE_ERROR Disk full".to_string();
        }
        let mut writer = crate::snapshot::Writer::with_capacity(6 * 1024 * 1024);
        self.snap_nds(&mut writer);
        let file = self.snapshot_header().wrap(&writer.out);
        if let Err(e) = crate::rom::atomic_write(&safe_tmp, &safe_sav, &file) {
            return format!("SAVE_STATE_ERROR {e}");
        }
        "SAVE_STATE_OK".to_string()
    }

    fn load_nds_snapshot(&mut self, safe_sav: &Path) -> String {
        match std::fs::metadata(safe_sav) {
            Ok(m) if m.len() > crate::snapshot::MAX_FILE_BYTES => {
                return "LOAD_STATE_ERROR State file too large".to_string();
            }
            Ok(_) => {}
            Err(e) => return format!("LOAD_STATE_ERROR {e}"),
        }
        let file = match std::fs::read(safe_sav) {
            Ok(f) => f,
            Err(e) => return format!("LOAD_STATE_ERROR {e}"),
        };
        let expect = self.snapshot_header();
        let payload = match crate::snapshot::Header::unwrap_payload(&file, &expect) {
            Ok(p) => p,
            Err(e) => return format!("LOAD_STATE_ERROR {e}"),
        };
        let Some(ver_bytes) = file.get(8..12).and_then(|s| <[u8; 4]>::try_from(s).ok()) else {
            return "LOAD_STATE_ERROR malformed snapshot".to_string();
        };
        let version = u32::from_le_bytes(ver_bytes);

        // Single traversal into a lightweight NDS-only scratch struct, then swap
        // into `self` (preserving cartridge ROM, host audio rate, speed, frame_skip).
        let mut scratch = NdsScratch::new(self.nds_mmu.backup.kind());
        scratch.discard_next_frame = self.speed < 2.0;
        let mut reader = crate::snapshot::Reader::with_version(payload, version);
        crate::emulator::snap_nds_parts(
            &mut reader,
            &mut scratch.arm9,
            &mut scratch.arm7,
            &mut scratch.mmu,
            &mut scratch.ppu,
            &mut scratch.ticks,
            &mut scratch.cpu_cycles,
            &mut scratch.rendered_frames,
            &mut scratch.state,
            &mut scratch.front_video,
            &mut scratch.arm9_ahead,
            &mut scratch.arm7_ahead,
            &mut scratch.discard_next_frame,
            self.speed,
        );
        if let Err(e) = reader.finish() {
            return format!("LOAD_STATE_ERROR {e}");
        }
        // Keep the live cartridge ROM and host-rate audio settings across the swap.
        let rom = std::mem::take(&mut self.nds_mmu.rom);
        scratch.mmu.rom = rom;
        scratch.mmu.apu.resampler.set_output_rate(self.output_hz);
        self.nds_arm9 = scratch.arm9;
        self.nds_arm7 = scratch.arm7;
        self.nds_mmu = scratch.mmu;
        self.nds_ppu = scratch.ppu;
        self.ticks = scratch.ticks;
        self.cpu_cycles = scratch.cpu_cycles;
        self.rendered_frames = scratch.rendered_frames;
        self.state = scratch.state;
        let fo = self.front_offset;
        self.front_video_buffer[fo..fo + 256 * 384].copy_from_slice(&scratch.front_video);
        self.apply_nds_restored_credits(scratch.arm9_ahead, scratch.arm7_ahead, scratch.discard_next_frame);
        self.extra_fields.clear();
        self.nds_mmu.backup.mark_dirty();
        "LOAD_STATE_OK".to_string()
    }

    fn is_binary_snapshot(path: &Path) -> bool {
        let mut magic = [0u8; crate::snapshot::MAGIC.len()];
        match std::fs::File::open(path) {
            Ok(mut f) => {
                use std::io::Read;
                f.read_exact(&mut magic).is_ok() && magic == crate::snapshot::MAGIC
            }
            Err(_) => false,
        }
    }

    fn validate_slot_and_paths(&self, slot: &str, base_dir: &str) -> Result<(PathBuf, PathBuf), ()> {
        if slot.contains("..") || slot.contains('/') || slot.contains('\\') {
            return Err(());
        }
        let base = Path::new(base_dir);
        let name = self.slot_basename(slot);
        let safe_sav = crate::rom::validate_path_safety(&base.join(format!("{name}.sav")), base)
            .map_err(|_| ())?;
        let safe_tmp = crate::rom::validate_path_safety(&base.join(format!("{name}.tmp")), base)
            .map_err(|_| ())?;
        Ok((safe_sav, safe_tmp))
    }

    pub fn save_state(&mut self, slot: &str, base_dir: &str) -> String {
        if slot.contains("..") || slot.contains('/') || slot.contains('\\') {
            return "SAVE_STATE_ERROR Path traversal detected".to_string();
        }
        if self.console_type == crate::ffi::ConsoleType::Nds && self.rom_loaded {
            return self.save_nds_snapshot(slot, base_dir);
        }
        let Ok((safe_sav, safe_tmp)) = self.validate_slot_and_paths(slot, base_dir) else {
            return "SAVE_STATE_ERROR Path traversal detected".to_string();
        };
        if std::env::var("MOCK_DISK_FULL").unwrap_or_default() == "1" {
            return "SAVE_STATE_ERROR Disk full".to_string();
        }
        if self.n64.is_some() {
            return match self.save_n64_state().and_then(|bytes| {
                crate::rom::atomic_write(&safe_tmp, &safe_sav, &bytes).map_err(|e| e.to_string())
            }) {
                Ok(()) => "SAVE_STATE_OK".into(),
                Err(e) => format!("SAVE_STATE_ERROR {e}"),
            };
        }

        let console_str = match self.console_type {
            crate::ffi::ConsoleType::Gbc => "GBC",
            crate::ffi::ConsoleType::Gba => "GBA",
            crate::ffi::ConsoleType::Nds => "NDS",
            _ => "UNKNOWN",
        };
        let mut map = Map::new();
        map.insert("console_type".into(), Value::from(console_str));
        map.insert("playback_state".into(), Value::from(if self.is_playing { "play" } else { "pause" }));
        map.insert("ticks".into(), Value::from(self.ticks));
        map.insert("player_x".into(), Value::from(self.player_x));
        map.insert("player_y".into(), Value::from(self.player_y));
        let mut buttons = Map::new();
        buttons.insert("up".into(), Value::from(self.buttons.up));
        buttons.insert("down".into(), Value::from(self.buttons.down));
        buttons.insert("left".into(), Value::from(self.buttons.left));
        buttons.insert("right".into(), Value::from(self.buttons.right));
        buttons.insert("a".into(), Value::from(self.buttons.a));
        buttons.insert("b".into(), Value::from(self.buttons.b));
        buttons.insert("start".into(), Value::from(self.buttons.start));
        buttons.insert("select".into(), Value::from(self.buttons.select));
        buttons.insert("l".into(), Value::from(self.buttons.l));
        buttons.insert("r".into(), Value::from(self.buttons.r));
        buttons.insert("x".into(), Value::from(self.buttons.x));
        buttons.insert("y".into(), Value::from(self.buttons.y));
        buttons.insert("nds_touch_x".into(), Value::from(self.buttons.nds_touch_x));
        buttons.insert("nds_touch_y".into(), Value::from(self.buttons.nds_touch_y));
        buttons.insert("nds_touch_pressed".into(), Value::from(self.buttons.nds_touch_pressed));
        map.insert("buttons".into(), Value::Object(buttons));
        map.insert("speed".into(), to_json_val(&self.speed));
        map.insert("frame_skip".into(), Value::from(self.frame_skip));
        map.insert("cpu_cycles".into(), Value::from(self.cpu_cycles));
        map.insert("rendered_frames".into(), Value::from(self.rendered_frames));

        if self.console_type == crate::ffi::ConsoleType::Gbc && self.rom_loaded {
            map.insert("gbc_rom_loaded".into(), Value::from(true));
            macro_rules! write_gbc {
                ($emu:expr; $($key:literal => $($seg:ident $([$idx:literal])?).+),* $(,)?) => {
                    $(map.insert($key.to_string(), to_json_val(&$emu.$($seg $([$idx])?).+));)*
                };
            }
            gbc_core_fields!(write_gbc, self);
            for (key, bytes) in [
                ("gbc_mmu_vram", self.gbc_mmu.vram.as_slice()),
                ("gbc_mmu_wram", self.gbc_mmu.wram.as_slice()),
                ("gbc_mmu_oam", self.gbc_mmu.oam.as_slice()),
                ("gbc_mmu_io", self.gbc_mmu.io.as_slice()),
                ("gbc_mmu_hram", self.gbc_mmu.hram.as_slice()),
                ("gbc_mmu_bg_palette_ram", self.gbc_mmu.bg_palette_ram.as_slice()),
                ("gbc_mmu_obj_palette_ram", self.gbc_mmu.obj_palette_ram.as_slice()),
                ("gbc_mmu_mbc_ram", self.gbc_mmu.mbc.ram.as_slice()),
                ("gbc_apu_ch3_wave_ram", self.gbc_mmu.apu.ch3.wave_ram.as_slice()),
            ] {
                map.insert(key.into(), Value::from(to_hex(bytes)));
            }
            map.insert("gbc_mmu_hdma_active".into(), Value::from(self.gbc_mmu.hdma_active));
            map.insert("gbc_mmu_hdma_src".into(), Value::from(self.gbc_mmu.hdma_src));
            map.insert("gbc_mmu_hdma_dst".into(), Value::from(self.gbc_mmu.hdma_dst));
            map.insert("gbc_mmu_hdma_blocks".into(), Value::from(self.gbc_mmu.hdma_blocks));
        } else if self.console_type == crate::ffi::ConsoleType::Gba && self.rom_loaded {
            map.insert("gba_rom_loaded".into(), Value::from(true));
            macro_rules! write_gba {
                ($emu:expr; $($key:literal => $($seg:ident $([$idx:literal])?).+),* $(,)?) => {
                    $(map.insert($key.to_string(), to_json_val(&$emu.$($seg $([$idx])?).+));)*
                };
            }
            gba_core_fields!(write_gba, self);
            map.insert("gba_flash_state".into(), Value::from(self.gba_mmu.flash.state as u32));
            put_u32_slice(&mut map, "gba_cpu_r8_usr", &self.gba_cpu.registers.r8_usr);
            put_u32_slice(&mut map, "gba_cpu_r8_fiq", &self.gba_cpu.registers.r8_fiq);
            put_u32_slice(&mut map, "gba_cpu_pipeline", &self.gba_cpu.pipeline);
            let fifo_a: [u8; 32] = std::array::from_fn(|i| self.gba_mmu.apu.fifo_a.buffer[i] as u8);
            let fifo_b: [u8; 32] = std::array::from_fn(|i| self.gba_mmu.apu.fifo_b.buffer[i] as u8);
            for (key, bytes) in [
                ("gba_mmu_ewram", self.gba_mmu.ewram.as_slice()),
                ("gba_mmu_iwram", self.gba_mmu.iwram.as_slice()),
                ("gba_mmu_palette_ram", self.gba_mmu.palette_ram.as_slice()),
                ("gba_mmu_vram", self.gba_mmu.vram.as_slice()),
                ("gba_mmu_oam", self.gba_mmu.oam.as_slice()),
                ("gba_mmu_io", self.gba_mmu.io.as_slice()),
                ("gba_flash_data", self.gba_mmu.flash.data.as_slice()),
                ("gba_apu_fifo_a_buffer", fifo_a.as_slice()),
                ("gba_apu_fifo_b_buffer", fifo_b.as_slice()),
            ] {
                map.insert(key.into(), Value::from(to_hex(bytes)));
            }
            save_gba_resume(self, &mut map);
        }

        for (key, val) in &self.extra_fields {
            let parsed = serde_json::from_str(val)
                .map_err(|e| format!("SAVE_STATE_ERROR Invalid state: {e}"));
            match parsed {
                Ok(v) => {
                    map.insert(key.clone(), v);
                }
                Err(e) => return e,
            }
        }
        map.insert("state_version".into(), Value::from(1));
        map.insert(
            "rom_hash".into(),
            self.rom_hash.map(|h| Value::from(format!("{h:016x}"))).unwrap_or(Value::Null),
        );
        let mut value = Value::Object(map);
        let hash = crate::snapshot::content_hash(value.to_string().as_bytes());
        if let Some(obj) = value.as_object_mut() {
            obj.insert("state_hash".into(), Value::from(format!("{hash:016x}")));
        }
        let Ok(state_json) = serde_json::to_string_pretty(&value) else {
            return "SAVE_STATE_ERROR Serialization failed".to_string();
        };
        if state_json.len() > MAX_JSON_STATE_BYTES {
            return "SAVE_STATE_ERROR State file too large".to_string();
        }
        if let Err(e) = crate::rom::atomic_write(&safe_tmp, &safe_sav, state_json.as_bytes()) {
            return format!("SAVE_STATE_ERROR {e}");
        }
        "SAVE_STATE_OK".to_string()
    }

    pub fn load_state(&mut self, slot: &str, base_dir: &str) -> String {
        if slot.contains("..") || slot.contains('/') || slot.contains('\\') {
            return "LOAD_STATE_ERROR Path traversal detected".to_string();
        }
        let base = Path::new(base_dir);
        let sav_path = self.state_path(slot, base_dir);
        let safe_sav = match crate::rom::validate_path_safety(&sav_path, base) {
            Ok(p) => p,
            Err(_) => return "LOAD_STATE_ERROR Path traversal detected".to_string(),
        };
        if !safe_sav.exists() {
            return "LOAD_STATE_ERROR File not found".to_string();
        }
        if self.n64.is_some() {
            return match crate::n64::read_bounded(&safe_sav, n64_engine::MAX_STATE_BYTES)
                .and_then(|data| self.restore_n64_state(&data))
            {
                Ok(()) => "LOAD_STATE_OK".into(),
                Err(e) => format!("LOAD_STATE_ERROR {e}"),
            };
        }
        if Self::is_binary_snapshot(&safe_sav) {
            if self.console_type != crate::ffi::ConsoleType::Nds || !self.rom_loaded {
                return "LOAD_STATE_ERROR Slot holds a binary state; load its ROM first"
                    .to_string();
            }
            return self.load_nds_snapshot(&safe_sav);
        }

        let mut content = match read_json_state(&safe_sav) {
            Ok(c) => c,
            Err(e) => return e,
        };

        if let Some(version) = content.get("state_version") {
            if version.as_u64() != Some(1) {
                return "LOAD_STATE_ERROR Invalid state version".to_string();
            }
            let hash = content.as_object_mut().and_then(|o| o.remove("state_hash"));
            let expected =
                format!("{:016x}", crate::snapshot::content_hash(content.to_string().as_bytes()));
            if hash.as_ref().and_then(Value::as_str) != Some(expected.as_str()) {
                return "LOAD_STATE_ERROR Invalid state checksum".to_string();
            }
            let expected_rom =
                self.rom_hash.map(|h| Value::from(format!("{h:016x}"))).unwrap_or(Value::Null);
            if content.get("rom_hash") != Some(&expected_rom) {
                return "LOAD_STATE_ERROR State is for a different ROM; load that ROM first"
                    .to_string();
            }
        } else if content.get("state_hash").is_some() || content.get("rom_hash").is_some() {
            return "LOAD_STATE_ERROR Invalid state metadata".to_string();
        }

        let console_type_str = match get_json_string(&content, "console_type") {
            Some(s) => s,
            None => return "LOAD_STATE_ERROR Missing console_type".to_string(),
        };
        let playback_state_str = match get_json_string(&content, "playback_state") {
            Some(s) => s,
            None => return "LOAD_STATE_ERROR Missing playback_state".to_string(),
        };
        let console_type = match console_type_str.as_str() {
            "GBC" => crate::ffi::ConsoleType::Gbc,
            "GBA" => crate::ffi::ConsoleType::Gba,
            "NDS" => return NDS_LEGACY_PLACEHOLDER.to_string(),
            _ => return "LOAD_STATE_ERROR Invalid console type".to_string(),
        };
        if self.rom_loaded && console_type != self.console_type {
            return "LOAD_STATE_ERROR State is for a different console".to_string();
        }
        let is_playing = match playback_state_str.as_str() {
            "play" => true,
            "pause" => false,
            _ => return "LOAD_STATE_ERROR Invalid playback state".to_string(),
        };
        let ticks = match parse_required::<u32>(&content, "ticks", "ticks") {
            Ok(v) => v,
            Err(e) => return e,
        };
        let player_x = match parse_required::<u8>(&content, "player_x", "player_x") {
            Ok(v) => v,
            Err(e) => return e,
        };
        let player_y = match parse_required::<u8>(&content, "player_y", "player_y") {
            Ok(v) => v,
            Err(e) => return e,
        };
        let speed = match parse_required::<f32>(&content, "speed", "speed") {
            Ok(s) if s.is_finite() && (Self::MIN_SPEED..=Self::MAX_SPEED).contains(&s) => s,
            Ok(_) => return "LOAD_STATE_ERROR Invalid speed".to_string(),
            Err(e) => return e,
        };
        let frame_skip = match parse_required::<u32>(&content, "frame_skip", "frame_skip") {
            Ok(fs) if fs <= Self::MAX_FRAME_SKIP => fs,
            Ok(_) => return "LOAD_STATE_ERROR Invalid frame_skip".to_string(),
            Err(e) => return e,
        };
        let cpu_cycles = match parse_required::<u64>(&content, "cpu_cycles", "cpu_cycles") {
            Ok(v) => v,
            Err(e) => return e,
        };
        let rendered_frames =
            match parse_required::<u32>(&content, "rendered_frames", "rendered_frames") {
                Ok(v) => v,
                Err(e) => return e,
            };

        let resume_validation = match console_type {
            crate::ffi::ConsoleType::Gba => validate_gba_resume(&content, self),
            crate::ffi::ConsoleType::Gbc => validate_gbc_hdma(&content),
            _ => Ok(()),
        };
        if let Err(error) = resume_validation {
            return error;
        }
        if let Err(error) = self.validate_state_regions(&content) {
            return error;
        }

        self.extra_fields = parse_extra_fields(&content);
        self.console_type = console_type;
        self.is_playing = is_playing;
        self.ticks = ticks;
        self.player_x = player_x;
        self.player_y = player_y;
        self.speed = speed;
        self.frame_skip = frame_skip;
        self.cpu_cycles = cpu_cycles;
        self.rendered_frames = rendered_frames;
        self.buttons = crate::ffi::ButtonState {
            up: get_json_bool(&content, "up").unwrap_or(false),
            down: get_json_bool(&content, "down").unwrap_or(false),
            left: get_json_bool(&content, "left").unwrap_or(false),
            right: get_json_bool(&content, "right").unwrap_or(false),
            a: get_json_bool(&content, "a").unwrap_or(false),
            b: get_json_bool(&content, "b").unwrap_or(false),
            start: get_json_bool(&content, "start").unwrap_or(false),
            select: get_json_bool(&content, "select").unwrap_or(false),
            l: get_json_bool(&content, "l").unwrap_or(false),
            r: get_json_bool(&content, "r").unwrap_or(false),
            x: get_json_bool(&content, "x").unwrap_or(false),
            y: get_json_bool(&content, "y").unwrap_or(false),
            nds_touch_x: get_json_number(&content, "nds_touch_x")
                .and_then(|n| n.parse::<u16>().ok())
                .unwrap_or(0),
            nds_touch_y: get_json_number(&content, "nds_touch_y")
                .and_then(|n| n.parse::<u16>().ok())
                .unwrap_or(0),
            nds_touch_pressed: get_json_bool(&content, "nds_touch_pressed").unwrap_or(false),
        };

        if self.console_type == crate::ffi::ConsoleType::Gba {
            self.width = 240;
            self.height = 160;
            if get_json_bool(&content, "gba_rom_loaded") == Some(true) {
                self.rom_loaded = true;
                macro_rules! read_gba {
                    ($emu:expr; $($key:literal => $($seg:ident $([$idx:literal])?).+),* $(,)?) => {
                        $(if let Some(v) = json_scalar(&content, $key) { $emu.$($seg $([$idx])?).+ = v; })*
                    };
                }
                gba_core_fields!(read_gba, self);
                if let Some(st_val) = json_scalar::<u32>(&content, "gba_flash_state") {
                    self.gba_mmu.flash.state = match st_val {
                        1 => crate::gba::flash::FlashState::CommandSeq1,
                        2 => crate::gba::flash::FlashState::CommandSeq2,
                        3 => crate::gba::flash::FlashState::Identify,
                        4 => crate::gba::flash::FlashState::Write,
                        5 => crate::gba::flash::FlashState::BankSelect,
                        6 => crate::gba::flash::FlashState::EraseSeq,
                        7 => crate::gba::flash::FlashState::EraseSeq1,
                        8 => crate::gba::flash::FlashState::EraseSeq2,
                        _ => crate::gba::flash::FlashState::Ready,
                    };
                }
                if let Some(hex) = get_json_string(&content, "gba_mmu_ewram") {
                    restore_region(&mut self.gba_mmu.ewram, &hex);
                }
                if let Some(hex) = get_json_string(&content, "gba_mmu_iwram") {
                    restore_region(&mut self.gba_mmu.iwram, &hex);
                }
                if let Some(hex) = get_json_string(&content, "gba_mmu_palette_ram") {
                    restore_array(&mut self.gba_mmu.palette_ram, &hex);
                }
                if let Some(hex) = get_json_string(&content, "gba_mmu_vram") {
                    restore_region(&mut self.gba_mmu.vram, &hex);
                }
                if let Some(hex) = get_json_string(&content, "gba_mmu_oam") {
                    restore_array(&mut self.gba_mmu.oam, &hex);
                }
                if let Some(hex) = get_json_string(&content, "gba_mmu_io") {
                    restore_array(&mut self.gba_mmu.io, &hex);
                }
                if let Some(hex) = get_json_string(&content, "gba_flash_data") {
                    restore_region(&mut self.gba_mmu.flash.data, &hex);
                }
                if let Some(arr) = get_json_array_of_numbers(&content, "gba_cpu_r8_usr") {
                    if arr.len() == 5 {
                        self.gba_cpu.registers.r8_usr.copy_from_slice(&arr);
                    }
                }
                if let Some(arr) = get_json_array_of_numbers(&content, "gba_cpu_r8_fiq") {
                    if arr.len() == 5 {
                        self.gba_cpu.registers.r8_fiq.copy_from_slice(&arr);
                    }
                }
                if let Some(arr) = get_json_array_of_numbers(&content, "gba_cpu_pipeline") {
                    if arr.len() == 2 {
                        self.gba_cpu.pipeline.copy_from_slice(&arr);
                    }
                }
                if let Some(hex) = get_json_string(&content, "gba_apu_fifo_a_buffer") {
                    restore_i8_array(&mut self.gba_mmu.apu.fifo_a.buffer, &hex);
                }
                if let Some(hex) = get_json_string(&content, "gba_apu_fifo_b_buffer") {
                    restore_i8_array(&mut self.gba_mmu.apu.fifo_b.buffer, &hex);
                }
                self.gba_mmu.apu.fifo_a.write_ptr = self.gba_mmu.apu.fifo_a.write_ptr.min(31);
                self.gba_mmu.apu.fifo_a.read_ptr = self.gba_mmu.apu.fifo_a.read_ptr.min(31);
                self.gba_mmu.apu.fifo_a.count = self.gba_mmu.apu.fifo_a.count.min(32);
                self.gba_mmu.apu.fifo_b.write_ptr = self.gba_mmu.apu.fifo_b.write_ptr.min(31);
                self.gba_mmu.apu.fifo_b.read_ptr = self.gba_mmu.apu.fifo_b.read_ptr.min(31);
                self.gba_mmu.apu.fifo_b.count = self.gba_mmu.apu.fifo_b.count.min(32);
                self.gba_mmu.apu.prev_sample_a = self.gba_mmu.apu.current_sample_a;
                self.gba_mmu.apu.prev_sample_b = self.gba_mmu.apu.current_sample_b;
                restore_gba_resume(self, &content);
                // Keep dirty: tests require restored battery to survive exit/reopen and retry flush.
                self.gba_mmu.flash.is_dirty = true;
            } else {
                self.rom_loaded = false;
            }
        } else {
            self.width = 160;
            self.height = 144;
            if get_json_bool(&content, "gbc_rom_loaded") == Some(true) {
                self.rom_loaded = true;
                macro_rules! read_gbc {
                    ($emu:expr; $($key:literal => $($seg:ident $([$idx:literal])?).+),* $(,)?) => {
                        $(if let Some(v) = json_scalar(&content, $key) { $emu.$($seg $([$idx])?).+ = v; })*
                    };
                }
                gbc_core_fields!(read_gbc, self);
                if let Some(hex) = get_json_string(&content, "gbc_mmu_vram") {
                    restore_region(&mut self.gbc_mmu.vram, &hex);
                }
                if let Some(hex) = get_json_string(&content, "gbc_mmu_wram") {
                    restore_region(&mut self.gbc_mmu.wram, &hex);
                }
                if let Some(hex) = get_json_string(&content, "gbc_mmu_oam") {
                    restore_array(&mut self.gbc_mmu.oam, &hex);
                }
                if let Some(hex) = get_json_string(&content, "gbc_mmu_io") {
                    restore_array(&mut self.gbc_mmu.io, &hex);
                }
                if let Some(hex) = get_json_string(&content, "gbc_mmu_hram") {
                    restore_array(&mut self.gbc_mmu.hram, &hex);
                }
                if let Some(hex) = get_json_string(&content, "gbc_mmu_bg_palette_ram") {
                    restore_array(&mut self.gbc_mmu.bg_palette_ram, &hex);
                }
                if let Some(hex) = get_json_string(&content, "gbc_mmu_obj_palette_ram") {
                    restore_array(&mut self.gbc_mmu.obj_palette_ram, &hex);
                }
                if let Some(hex) = get_json_string(&content, "gbc_mmu_mbc_ram") {
                    restore_region(&mut self.gbc_mmu.mbc.ram, &hex);
                }
                if let Some(hex) = get_json_string(&content, "gbc_apu_ch3_wave_ram") {
                    restore_array(&mut self.gbc_mmu.apu.ch3.wave_ram, &hex);
                }
                restore_gbc_hdma(self, &content);
                self.gbc_mmu.mbc.is_dirty = true;
            } else {
                self.rom_loaded = false;
            }
        }

        "LOAD_STATE_OK".to_string()
    }
}

#[cfg(test)]
mod state_validation_tests {
    use super::{from_hex, restore_region, to_hex, GBA_RESUME_KEYS, GBC_HDMA_KEYS};
    use crate::emulator::Emulator;

    struct Fixture(std::path::PathBuf);

    impl Fixture {
        fn new(label: &str) -> Self {
            let nonce = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let path = std::env::temp_dir()
                .join(format!("emu_maintenance_{label}_{}_{nonce}", std::process::id()));
            std::fs::create_dir(&path).unwrap();
            Self(path)
        }

        fn base(&self) -> &str {
            self.0.to_str().unwrap()
        }
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            if self.0.parent() == Some(std::env::temp_dir().as_path()) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
    }

    #[test]
    fn hex_codec_round_trips_and_skips_invalid_pairs() {
        let data: Vec<u8> = (0..=255).collect();
        let encoded = to_hex(&data);
        assert_eq!(encoded.len(), 512);
        assert_eq!(from_hex(&encoded), data);
        assert_eq!(from_hex("0A0bZZff"), vec![0x0A, 0x0B, 0xFF]);
    }

    #[test]
    fn maintenance_gba_state_resumes_hblank_and_all_psg_channels() {
        let dir = Fixture::new("gba_resume");
        let mut emu = Emulator::new();
        emu.console_type = crate::ffi::ConsoleType::Gba;
        emu.rom_loaded = true;
        emu.gba_ppu.cycle_accumulator = 959;
        emu.gba_ppu.frame_completed = true;
        emu.gba_mmu.io[4] = 0x10;
        emu.gba_mmu.apu.soundcnt_h = 2;
        for (offset, value) in [
            (0x80, 0x77), (0x81, 0xFF),
            (0x60, 0x19), (0x62, 0x81), (0x63, 0xA2), (0x64, 0x80), (0x65, 0xC3),
            (0x68, 0x41), (0x69, 0xB1), (0x6C, 0x30), (0x6D, 0xC4),
            (0x70, 0x80), (0x72, 0x80), (0x73, 0x20), (0x74, 0x70), (0x75, 0xC3),
            (0x78, 0x01), (0x79, 0xC2), (0x7C, 0x19), (0x7D, 0xC0),
        ] {
            emu.gba_mmu.apu.write_psg_register(offset, value);
        }
        for offset in 0x90..=0x9F {
            emu.gba_mmu.apu.write_psg_register(offset, (offset * 7) as u8);
        }
        emu.gba_mmu.apu.ch1.period_timer = 3;
        emu.gba_mmu.apu.ch2.duty_pointer = 5;
        emu.gba_mmu.apu.ch3.sample_pointer = 13;
        emu.gba_mmu.apu.ch4.lfsr = 0x3157;
        emu.gba_mmu.apu.frame_seq_timer = 8191;
        emu.gba_mmu.apu.frame_seq_step = 7;
        emu.gba_mmu.apu.psg_cycle_acc = 3;
        assert_eq!(emu.save_state("resume", dir.base()), "SAVE_STATE_OK");

        let mut video = vec![0; 240 * 160];
        emu.gba_ppu.tick(1, &mut emu.gba_mmu, &mut video, false);
        let expected_irq = emu.gba_mmu.r_if;
        assert_ne!(expected_irq & 2, 0);
        let mut expected_audio = vec![0i16; 256];
        emu.gba_mmu.apu.tick(4096, &mut expected_audio, 0, 1.0);
        assert!(expected_audio.iter().any(|&sample| sample != 0));

        emu.gba_ppu.cycle_accumulator = 117;
        emu.gba_ppu.frame_completed = false;
        emu.gba_mmu.apu = crate::gba::apu::GbaApu::new();
        emu.gba_mmu.r_if = 0;
        assert_eq!(emu.load_state("resume", dir.base()), "LOAD_STATE_OK");
        assert_eq!(emu.gba_ppu.cycle_accumulator, 959);
        assert!(emu.gba_ppu.frame_completed);
        assert!(emu.gba_mmu.apu.ch1.enabled && emu.gba_mmu.apu.ch2.enabled);
        assert!(emu.gba_mmu.apu.ch3.enabled && emu.gba_mmu.apu.ch4.enabled);
        emu.gba_ppu.tick(1, &mut emu.gba_mmu, &mut video, false);
        assert_eq!(emu.gba_mmu.r_if, expected_irq);
        let mut actual_audio = vec![0i16; 256];
        emu.gba_mmu.apu.tick(4096, &mut actual_audio, 0, 1.0);
        assert_eq!(actual_audio, expected_audio);

        assert_eq!(emu.save_state("resume", dir.base()), "SAVE_STATE_OK");
        let saved = std::fs::read_to_string(dir.0.join("savestate_resume.sav")).unwrap();
        for key in GBA_RESUME_KEYS {
            assert_eq!(saved.matches(&format!("\"{key}\":")).count(), 1, "{key}");
        }
    }

    #[test]
    fn maintenance_gbc_state_continues_the_saved_hdma_transfer() {
        let dir = Fixture::new("hdma_resume");
        let mut emu = Emulator::new();
        emu.console_type = crate::ffi::ConsoleType::Gbc;
        emu.rom_loaded = true;
        for i in 0..64 {
            emu.gbc_mmu.wram[i] = (i + 1) as u8;
        }
        for (addr, val) in [(0xFF51, 0xC0), (0xFF52, 0), (0xFF53, 0), (0xFF54, 0), (0xFF55, 0x83)] {
            emu.gbc_mmu.write_byte(addr, val);
        }
        emu.gbc_mmu.hdma_step();
        assert_eq!(emu.save_state("hdma", dir.base()), "SAVE_STATE_OK");
        for _ in 0..3 {
            emu.gbc_mmu.hdma_step();
        }
        let expected = emu.gbc_mmu.vram.clone();
        emu.gbc_mmu.vram.fill(0xFF);
        emu.gbc_mmu.hdma_src = 0xC100;
        emu.gbc_mmu.hdma_dst = 0x8800;
        assert_eq!(emu.load_state("hdma", dir.base()), "LOAD_STATE_OK");
        assert_eq!(emu.gbc_mmu.hdma_blocks, 3);
        assert!(emu.gbc_mmu.hdma_active);
        for _ in 0..3 {
            emu.gbc_mmu.hdma_step();
        }
        assert_eq!(emu.gbc_mmu.vram, expected);
        assert!(!emu.gbc_mmu.hdma_active);
        assert_eq!(emu.gbc_mmu.io[0x55], 0xFF);
    }

    #[test]
    fn maintenance_legacy_slots_use_safe_resume_defaults() {
        let dir = Fixture::new("legacy_resume");
        let mut emu = Emulator::new();
        for console in [crate::ffi::ConsoleType::Gba, crate::ffi::ConsoleType::Gbc] {
            emu.console_type = console;
            emu.rom_loaded = true;
            emu.gba_mmu.io[4] = 2;
            assert_eq!(emu.save_state("old", dir.base()), "SAVE_STATE_OK");
            let path = dir.0.join("savestate_old.sav");
            let saved = std::fs::read_to_string(&path).unwrap();
            let legacy = saved
                .lines()
                .filter(|line| {
                    !GBA_RESUME_KEYS
                        .iter()
                        .chain(GBC_HDMA_KEYS)
                        .chain(["gba_apu_ch3_wave_ram", "state_version", "state_hash", "rom_hash"].iter())
                        .any(|key| line.contains(&format!("\"{key}\":")))
                })
                .collect::<Vec<_>>()
                .join("\n")
                .replace(",\n}", "\n}");
            std::fs::write(path, legacy).unwrap();
            emu.gba_ppu.cycle_accumulator = 1000;
            emu.gba_mmu.apu.ch1.enabled = true;
            emu.gbc_mmu.hdma_active = true;
            emu.gbc_mmu.hdma_blocks = 4;
            assert_eq!(emu.load_state("old", dir.base()), "LOAD_STATE_OK");
            if console == crate::ffi::ConsoleType::Gba {
                assert_eq!(emu.gba_ppu.cycle_accumulator, 960);
                assert!(!emu.gba_mmu.apu.ch1.enabled);
            } else {
                assert!(!emu.gbc_mmu.hdma_active);
                assert_eq!(emu.gbc_mmu.io[0x55] & 0x80, 0x80);
            }
        }
    }

    #[test]
    fn maintenance_invalid_resume_counters_leave_machine_unchanged() {
        let dir = Fixture::new("invalid_resume");
        let mut emu = Emulator::new();
        emu.console_type = crate::ffi::ConsoleType::Gba;
        emu.rom_loaded = true;
        assert_eq!(emu.save_state("bad", dir.base()), "SAVE_STATE_OK");
        let path = dir.0.join("savestate_bad.sav");
        let saved = std::fs::read_to_string(&path).unwrap();
        let mut legacy: serde_json::Value = serde_json::from_str(&saved).unwrap();
        for key in ["state_version", "state_hash", "rom_hash"] {
            legacy.as_object_mut().unwrap().remove(key);
        }
        let saved = serde_json::to_string_pretty(&legacy).unwrap();
        emu.gba_ppu.cycle_accumulator = 321;
        for (key, invalid) in [
            ("gba_ppu_cycle_accumulator", "1232"),
            ("gba_apu_frame_seq_timer", "8192"),
            ("gba_apu_frame_seq_step", "8"),
            ("gba_apu_psg_cycle_acc", "4"),
        ] {
            let bad = saved.replace(&format!("\"{key}\": 0"), &format!("\"{key}\": {invalid}"));
            std::fs::write(&path, bad).unwrap();
            assert!(emu.load_state("bad", dir.base()).starts_with("LOAD_STATE_ERROR Invalid"));
            assert_eq!(emu.gba_ppu.cycle_accumulator, 321);
        }
        assert!(super::validate_gbc_hdma(
            &serde_json::json!({"gbc_mmu_hdma_active":true,"gbc_mmu_hdma_blocks":0})
        )
        .is_err());
    }

    #[test]
    fn maintenance_rejected_state_preserves_unknown_fields() {
        let dir = Fixture::new("rejected_extras");
        let mut emu = Emulator::new();
        emu.console_type = crate::ffi::ConsoleType::Gba;
        emu.rom_loaded = true;
        emu.extra_fields = vec![("slot_metadata".to_string(), "42".to_string())];
        assert_eq!(emu.save_state("extras", dir.base()), "SAVE_STATE_OK");
        let path = dir.0.join("savestate_extras.sav");
        let valid = std::fs::read_to_string(&path).unwrap();
        let invalid = valid.replace(
            "\"gba_ppu_cycle_accumulator\": 0",
            "\"gba_ppu_cycle_accumulator\": 1232",
        );
        std::fs::write(&path, invalid).unwrap();
        let live = vec![("live_metadata".to_string(), "{\"nested\":true}".to_string())];
        emu.extra_fields = live.clone();
        assert!(emu.load_state("extras", dir.base()).starts_with("LOAD_STATE_ERROR Invalid"));
        assert_eq!(emu.extra_fields, live);
        assert!(emu.load_state("missing", dir.base()).starts_with("LOAD_STATE_ERROR"));
        assert_eq!(emu.extra_fields, live);
        std::fs::write(&path, valid).unwrap();
        assert_eq!(emu.load_state("extras", dir.base()), "LOAD_STATE_OK");
        assert_eq!(emu.extra_fields, vec![("slot_metadata".to_string(), "42".to_string())]);
    }

    #[test]
    fn maintenance_oversized_json_is_rejected_before_restore() {
        let dir = Fixture::new("bounded_json");
        let mut emu = Emulator::new();
        let path = dir.0.join("savestate_large.sav");
        let file = std::fs::File::create(path).unwrap();
        file.set_len(16 * 1024 * 1024).unwrap();
        emu.gba_ppu.cycle_accumulator = 123;
        assert_eq!(emu.load_state("large", dir.base()), "LOAD_STATE_ERROR State file too large");
        assert_eq!(emu.gba_ppu.cycle_accumulator, 123);
    }

    #[test]
    fn restore_region_rejects_any_length_change() {
        let mut region = vec![0xAAu8; 8];
        restore_region(&mut region, "0102030405060708");
        assert_eq!(region, vec![1, 2, 3, 4, 5, 6, 7, 8]);
        restore_region(&mut region, "01020304050607zz");
        assert_eq!(region, vec![1, 2, 3, 4, 5, 6, 7, 8]);
        restore_region(&mut region, "0102030405060708090A");
        assert_eq!(region.len(), 8);
        restore_region(&mut region, "");
        assert_eq!(region, vec![1, 2, 3, 4, 5, 6, 7, 8]);
    }

    #[test]
    fn load_state_rejects_out_of_range_speed() {
        let dir = std::env::temp_dir().join("emu_savestate_speed_validation");
        std::fs::create_dir_all(&dir).expect("temp dir");
        let base = dir.to_str().expect("temp path is UTF-8");
        let path = dir.join("savestate_speedtest.sav");

        let mut emu = Emulator::new();
        emu.set_speed(2.0);
        assert_eq!(emu.save_state("speedtest", base), "SAVE_STATE_OK");
        assert_eq!(emu.load_state("speedtest", base), "LOAD_STATE_OK");
        let good = std::fs::read_to_string(&path).expect("state file readable");
        let mut legacy: serde_json::Value = serde_json::from_str(&good).unwrap();
        for key in ["state_version", "state_hash", "rom_hash"] {
            legacy.as_object_mut().unwrap().remove(key);
        }
        let good = serde_json::to_string_pretty(&legacy).unwrap();
        let marker = "\"speed\": ";
        let start = good.find(marker).expect("state carries a speed field") + marker.len();
        let end = start + good[start..].find(',').expect("speed field ends in a comma");
        for bad in ["0.0000036", "0", "-1", "6.1", "16.0", "1000", "NaN", "inf"] {
            let tampered = format!("{}{bad}{}", &good[..start], &good[end..]);
            std::fs::write(&path, &tampered).expect("write tampered state");
            let error = emu.load_state("speedtest", base);
            assert!(error.starts_with("LOAD_STATE_ERROR Invalid"), "speed {bad}: {error}");
        }
        assert_eq!(emu.get_speed(), 2.0);
        for ok in [Emulator::MIN_SPEED, 1.0, Emulator::MAX_SPEED] {
            let patched = format!("{}{ok}{}", &good[..start], &good[end..]);
            std::fs::write(&path, &patched).expect("write patched state");
            assert_eq!(emu.load_state("speedtest", base), "LOAD_STATE_OK", "speed {ok} refused");
            assert_eq!(emu.get_speed(), ok);
        }
        let _ = std::fs::remove_file(&path);
    }
}

#[cfg(test)]
mod nds_snapshot_transaction_tests {
    use super::*;

    fn payload(emu: &mut Emulator) -> Vec<u8> {
        let mut writer = crate::snapshot::Writer::default();
        emu.snap_nds(&mut writer);
        writer.out
    }

    #[test]
    fn nds_snapshot_rejection_preserves_running_machine() {
        let mut emu = Emulator::new();
        emu.console_type = crate::ffi::ConsoleType::Nds;
        emu.rom_loaded = true;
        emu.nds_mmu.rom = vec![0; 16];
        emu.nds_mmu.backup =
            crate::nds::backup::NdsBackup::new(crate::nds::backup::BackupKind::Flash512K);
        emu.nds_arm9.cpu.registers.gpr[0] = 0x1122_3344;
        let saved = payload(&mut emu);
        let valid_file = emu.snapshot_header().wrap(&saved);

        let mut wrong_version = valid_file.clone();
        wrong_version[8] = 2;
        let mut bad_credit9 = saved.clone();
        let end = bad_credit9.len();
        bad_credit9[end - 8..end - 4].copy_from_slice(&u32::MAX.to_le_bytes());
        let mut bad_credit7 = saved.clone();
        bad_credit7[end - 4..].copy_from_slice(&u32::MAX.to_le_bytes());
        let invalid_files = [
            wrong_version,
            emu.snapshot_header().wrap(&bad_credit9),
            emu.snapshot_header().wrap(&bad_credit7),
        ];

        emu.nds_arm9.cpu.registers.gpr[0] = 0xAABB_CCDD;
        emu.nds_mmu.write_word_arm9(0x0200_1000, 0xDEAD_BEEF);
        emu.ticks = 17;
        emu.cpu_cycles = 123456;
        emu.set_audio_sample_rate(48_000);
        emu.set_speed(3.0);
        emu.set_frame_skip(2);
        emu.pause();
        let before = payload(&mut emu);
        let path =
            std::env::temp_dir().join(format!("emu_nds_transaction_{}.sav", std::process::id()));
        for file in invalid_files {
            std::fs::write(&path, file).unwrap();
            let result = emu.load_nds_snapshot(&path);
            assert!(result.starts_with("LOAD_STATE_ERROR"), "{result}");
            assert_eq!(payload(&mut emu), before);
        }

        std::fs::write(&path, valid_file).unwrap();
        assert_eq!(emu.load_nds_snapshot(&path), "LOAD_STATE_OK");
        assert_eq!(emu.nds_arm9.cpu.registers.gpr[0], 0x1122_3344);
        assert_eq!(emu.nds_mmu.rom, vec![0; 16]);
        assert_eq!(emu.output_hz, 48_000);
        assert_eq!(emu.get_speed(), 3.0);
        assert_eq!(emu.frame_skip, 2);
        assert!(!emu.is_playing);
        std::fs::remove_file(path).unwrap();
    }
}
