use crate::gbc::mmu::Mmu;

/// Sharp LR35902 CPU Flags masks.
pub const FLAG_Z: u8 = 0x80;
pub const FLAG_N: u8 = 0x40;
pub const FLAG_H: u8 = 0x20;
pub const FLAG_C: u8 = 0x10;

const TIMER_BITS: [u32; 4] = [9, 3, 5, 7];

/// Sharp LR35902 CPU Register File.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct CpuRegisters {
    pub a: u8,
    pub f: u8,
    pub b: u8,
    pub c: u8,
    pub d: u8,
    pub e: u8,
    pub h: u8,
    pub l: u8,
    pub sp: u16,
    pub pc: u16,
}

impl CpuRegisters {
    #[inline] pub fn get_af(&self) -> u16 { ((self.a as u16) << 8) | self.f as u16 }
    #[inline] pub fn set_af(&mut self, v: u16) { self.a = (v >> 8) as u8; self.f = (v & 0xF0) as u8; }
    #[inline] pub fn get_bc(&self) -> u16 { ((self.b as u16) << 8) | self.c as u16 }
    #[inline] pub fn set_bc(&mut self, v: u16) { self.b = (v >> 8) as u8; self.c = v as u8; }
    #[inline] pub fn get_de(&self) -> u16 { ((self.d as u16) << 8) | self.e as u16 }
    #[inline] pub fn set_de(&mut self, v: u16) { self.d = (v >> 8) as u8; self.e = v as u8; }
    #[inline] pub fn get_hl(&self) -> u16 { ((self.h as u16) << 8) | self.l as u16 }
    #[inline] pub fn set_hl(&mut self, v: u16) { self.h = (v >> 8) as u8; self.l = v as u8; }
    #[inline] pub fn get_flag(&self, mask: u8) -> bool { (self.f & mask) != 0 }
    #[inline] pub fn set_flag(&mut self, mask: u8, val: bool) {
        if val { self.f |= mask; } else { self.f &= !mask; }
    }
}

/// Sharp LR35902 CPU Emulator Core.
pub struct Cpu {
    pub registers: CpuRegisters,
    pub ime: bool,
    pub halted: bool,
    pub double_speed: bool,
    pub ei_delay: bool,
    pub stop_mode: bool,
    pub stop_cycles_left: u32,
    pub div_counter: u16,
    halt_bug: bool,
}

impl Default for Cpu {
    fn default() -> Self {
        Self::new()
    }
}

impl Cpu {
    pub fn new() -> Self {
        let mut cpu = Self {
            registers: CpuRegisters::default(),
            ime: false,
            halted: false,
            double_speed: false,
            ei_delay: false,
            stop_mode: false,
            stop_cycles_left: 0,
            div_counter: 0x1800,
            halt_bug: false,
        };
        cpu.reset();
        cpu
    }

    pub fn reset(&mut self) {
        self.registers = CpuRegisters {
            a: 0x11, f: 0x80, b: 0x00, c: 0x00,
            d: 0xFF, e: 0x56, h: 0x00, l: 0x0D,
            sp: 0xFFFE, pc: 0x0100,
        };
        self.ime = false;
        self.halted = false;
        self.double_speed = false;
        self.ei_delay = false;
        self.stop_mode = false;
        self.stop_cycles_left = 0;
        self.div_counter = 0x1800;
        self.halt_bug = false;
    }

    #[inline]
    pub fn push_word(&mut self, val: u16, mmu: &mut Mmu) {
        self.registers.sp = self.registers.sp.wrapping_sub(1);
        mmu.write_byte(self.registers.sp, (val >> 8) as u8);
        self.registers.sp = self.registers.sp.wrapping_sub(1);
        mmu.write_byte(self.registers.sp, val as u8);
    }

    #[inline]
    pub fn pop_word(&mut self, mmu: &Mmu) -> u16 {
        let lo = mmu.read_byte(self.registers.sp) as u16;
        self.registers.sp = self.registers.sp.wrapping_add(1);
        let hi = mmu.read_byte(self.registers.sp) as u16;
        self.registers.sp = self.registers.sp.wrapping_add(1);
        (hi << 8) | lo
    }

    #[inline]
    fn inc_tima(mmu: &mut Mmu, edges: u32) {
        if edges == 0 {
            return;
        }
        let to_ovf = 256u32 - mmu.io[0x05] as u32;
        if edges >= to_ovf {
            let tma = mmu.io[0x06] as u32;
            let period = (256 - tma).max(1);
            mmu.io[0x05] = (tma + ((edges - to_ovf) % period)) as u8;
            mmu.io[0x0F] |= 0x04;
        } else {
            mmu.io[0x05] = mmu.io[0x05].wrapping_add(edges as u8);
        }
    }

    /// O(1) DIV/TIMA/serial/joypad update (replaces the old per-T-cycle loop).
    pub fn update_timers(&mut self, cycles: u32, mmu: &mut Mmu) {
        let tac = mmu.io[0x07];

        // Apply any falling-edge glitch caused by DIV reset or TAC write.
        if mmu.div_reset_pending {
            mmu.div_reset_pending = false;
            if (tac & 0x04) != 0 {
                let bit = TIMER_BITS[(tac & 0x03) as usize];
                if ((self.div_counter >> bit) & 1) != 0 {
                    Self::inc_tima(mmu, 1);
                }
            }
            self.div_counter = 0;
            mmu.io[0x04] = 0;
        }
        if let Some(old_tac) = mmu.pending_tac_change.take() {
            let old_on = (old_tac & 0x04) != 0
                && ((self.div_counter >> TIMER_BITS[(old_tac & 0x03) as usize]) & 1) != 0;
            let new_on = (tac & 0x04) != 0
                && ((self.div_counter >> TIMER_BITS[(tac & 0x03) as usize]) & 1) != 0;
            if old_on && !new_on {
                Self::inc_tima(mmu, 1);
            }
        }

        // DIV and TIMA both advance at CPU T-cycle frequency (2x in CGB double-speed).
        let old = self.div_counter as u32;
        let new = old + cycles;
        self.div_counter = new as u16;
        mmu.io[0x04] = (self.div_counter >> 8) as u8;
        if (tac & 0x04) != 0 {
            let shift = TIMER_BITS[(tac & 0x03) as usize] + 1;
            let edges = (new >> shift) - (old >> shift);
            Self::inc_tima(mmu, edges);
        }

        // Internal-clock serial transfer completion.
        if mmu.serial_active {
            if cycles >= mmu.serial_cycles {
                mmu.serial_cycles = 0;
                mmu.serial_active = false;
                mmu.io[0x01] = 0xFF;
                mmu.io[0x02] &= 0x7F;
                mmu.io[0x0F] |= 0x08;
            } else {
                mmu.serial_cycles -= cycles;
            }
        }

        mmu.poll_joypad_irq();
    }

    /// Compute the maximum cycle chunk HALT may skip without missing a timer/serial/PPU event.
    #[inline]
    fn halt_skip_cycles(&self, mmu: &Mmu) -> u32 {
        let max_chunk = if self.double_speed { 912u32 } else { 456u32 };
        let mut step = max_chunk.min(mmu.next_ppu_cycles.max(4));
        let tac = mmu.io[0x07];
        if (tac & 0x04) != 0 {
            let period = 1u32 << (TIMER_BITS[(tac & 0x03) as usize] + 1);
            let rem = period - (self.div_counter as u32 & (period - 1));
            let to_ovf = (256u32 - mmu.io[0x05] as u32).saturating_sub(1);
            let to_irq = rem + to_ovf * period;
            step = step.min(to_irq.max(4));
        }
        if mmu.serial_active {
            step = step.min(mmu.serial_cycles.max(4));
        }
        (step & !3).max(4)
    }

    pub fn check_interrupts(&mut self, mmu: &mut Mmu) -> Option<u32> {
        let pending = mmu.ie & mmu.io[0x0F] & 0x1F;
        if pending == 0 {
            return None;
        }
        self.halted = false;
        if !self.ime {
            return None;
        }
        let bit = pending.trailing_zeros();
        self.ime = false;
        mmu.io[0x0F] &= !(1 << bit);
        self.push_word(self.registers.pc, mmu);
        self.registers.pc = 0x0040 + (bit as u16) * 8;
        Some(20)
    }

    pub fn step(&mut self, mmu: &mut Mmu) -> u32 {
        // Consume any GDMA/HDMA stall cycles accrued by the previous transfer.
        if mmu.dma_stall_cycles > 0 {
            let stall = mmu.dma_stall_cycles.min(128);
            mmu.dma_stall_cycles -= stall;
            self.update_timers(stall, mmu);
            return stall;
        }

        if self.stop_mode {
            if self.stop_cycles_left == 0 {
                // DMG STOP: wake when any selected joypad button goes low.
                if mmu.joyp_nibble(mmu.io[0x00]) != 0x0F {
                    self.stop_mode = false;
                }
                return 4;
            }
            let chunk = self.stop_cycles_left.min(256);
            self.stop_cycles_left -= chunk;
            if self.stop_cycles_left == 0 {
                self.stop_mode = false;
            }
            return chunk;
        }

        if let Some(cycles) = self.check_interrupts(mmu) {
            self.update_timers(cycles, mmu);
            return cycles;
        }

        if self.halted {
            let chunk = self.halt_skip_cycles(mmu);
            self.update_timers(chunk, mmu);
            return chunk;
        }

        let opcode = mmu.read_byte(self.registers.pc);
        if self.halt_bug {
            self.halt_bug = false;
        } else {
            self.registers.pc = self.registers.pc.wrapping_add(1);
        }

        if self.ei_delay {
            self.ime = true;
            self.ei_delay = false;
        }

        let cycles = self.execute_opcode(opcode, mmu);
        self.update_timers(cycles, mmu);
        cycles
    }

    #[inline]
    fn read_r8(&self, idx: u8, mmu: &Mmu) -> u8 {
        match idx & 7 {
            0 => self.registers.b,
            1 => self.registers.c,
            2 => self.registers.d,
            3 => self.registers.e,
            4 => self.registers.h,
            5 => self.registers.l,
            6 => mmu.read_byte(self.registers.get_hl()),
            _ => self.registers.a,
        }
    }

    #[inline]
    fn write_r8(&mut self, idx: u8, val: u8, mmu: &mut Mmu) {
        match idx & 7 {
            0 => self.registers.b = val,
            1 => self.registers.c = val,
            2 => self.registers.d = val,
            3 => self.registers.e = val,
            4 => self.registers.h = val,
            5 => self.registers.l = val,
            6 => mmu.write_byte(self.registers.get_hl(), val),
            _ => self.registers.a = val,
        }
    }

    #[inline]
    fn read_r16(&self, idx: u8) -> u16 {
        match idx & 3 {
            0 => self.registers.get_bc(),
            1 => self.registers.get_de(),
            2 => self.registers.get_hl(),
            _ => self.registers.sp,
        }
    }

    #[inline]
    fn write_r16(&mut self, idx: u8, val: u16) {
        match idx & 3 {
            0 => self.registers.set_bc(val),
            1 => self.registers.set_de(val),
            2 => self.registers.set_hl(val),
            _ => self.registers.sp = val,
        }
    }

    #[inline]
    fn cond(&self, cc: u8) -> bool {
        match cc & 3 {
            0 => !self.registers.get_flag(FLAG_Z),
            1 => self.registers.get_flag(FLAG_Z),
            2 => !self.registers.get_flag(FLAG_C),
            _ => self.registers.get_flag(FLAG_C),
        }
    }

    #[inline]
    fn alu_op(&mut self, op: u8, val: u8) {
        match op & 7 {
            0 => self.alu_add(val, false),
            1 => self.alu_add(val, true),
            2 => self.alu_sub(val, false),
            3 => self.alu_sub(val, true),
            4 => { self.registers.a &= val; self.registers.f = FLAG_H | ((self.registers.a == 0) as u8 * FLAG_Z); }
            5 => { self.registers.a ^= val; self.registers.f = (self.registers.a == 0) as u8 * FLAG_Z; }
            6 => { self.registers.a |= val; self.registers.f = (self.registers.a == 0) as u8 * FLAG_Z; }
            _ => self.alu_cp(val),
        }
    }

    /// Compact LR35902 octal-grid decoder (`x = op>>6`, `y = (op>>3)&7`, `z = op&7`).
    fn execute_opcode(&mut self, op: u8, mmu: &mut Mmu) -> u32 {
        let x = op >> 6;
        let y = (op >> 3) & 7;
        let z = op & 7;
        let p = y >> 1;
        let q = y & 1;

        match x {
            1 => {
                if op == 0x76 {
                    // HALT bug: when IME=0 and an enabled IRQ is already pending, PC fails to advance.
                    if !self.ime && (mmu.ie & mmu.io[0x0F] & 0x1F) != 0 {
                        self.halt_bug = true;
                    } else {
                        self.halted = true;
                    }
                    return 4;
                }
                let val = self.read_r8(z, mmu);
                self.write_r8(y, val, mmu);
                if y == 6 || z == 6 { 8 } else { 4 }
            }
            2 => {
                let val = self.read_r8(z, mmu);
                self.alu_op(y, val);
                if z == 6 { 8 } else { 4 }
            }
            0 => match z {
                0 => match y {
                    0 => 4, // NOP
                    1 => {
                        let addr = self.read_u16(mmu);
                        mmu.write_byte(addr, self.registers.sp as u8);
                        mmu.write_byte(addr.wrapping_add(1), (self.registers.sp >> 8) as u8);
                        20
                    }
                    2 => {
                        let _ = self.read_u8(mmu);
                        let key1 = mmu.io[0x4D];
                        if !mmu.is_dmg && (key1 & 0x01) != 0 {
                            let new_speed = (key1 & 0x80) == 0;
                            mmu.io[0x4D] = if new_speed { 0x80 } else { 0x00 };
                            self.double_speed = new_speed;
                            self.div_counter = 0;
                            mmu.io[0x04] = 0;
                            self.stop_mode = true;
                            self.stop_cycles_left = 128_000;
                        } else {
                            self.stop_mode = true;
                            self.stop_cycles_left = 0;
                        }
                        4
                    }
                    3 => {
                        let off = self.read_u8(mmu) as i8 as i16;
                        self.registers.pc = self.registers.pc.wrapping_add(off as u16);
                        12
                    }
                    _ => {
                        let off = self.read_u8(mmu) as i8 as i16;
                        if self.cond(y - 4) {
                            self.registers.pc = self.registers.pc.wrapping_add(off as u16);
                            12
                        } else {
                            8
                        }
                    }
                },
                1 => {
                    if q == 0 {
                        let val = self.read_u16(mmu);
                        self.write_r16(p, val);
                        12
                    } else {
                        let val = self.read_r16(p);
                        self.alu_add_hl(val);
                        8
                    }
                }
                2 => {
                    let addr = match p {
                        0 => self.registers.get_bc(),
                        1 => self.registers.get_de(),
                        2 => { let hl = self.registers.get_hl(); self.registers.set_hl(hl.wrapping_add(1)); hl }
                        _ => { let hl = self.registers.get_hl(); self.registers.set_hl(hl.wrapping_sub(1)); hl }
                    };
                    if q == 0 { mmu.write_byte(addr, self.registers.a); } else { self.registers.a = mmu.read_byte(addr); }
                    8
                }
                3 => {
                    let v = self.read_r16(p);
                    self.write_r16(p, if q == 0 { v.wrapping_add(1) } else { v.wrapping_sub(1) });
                    8
                }
                4 => {
                    let v = self.read_r8(y, mmu);
                    let r = v.wrapping_add(1);
                    self.registers.set_flag(FLAG_N, false);
                    self.registers.set_flag(FLAG_Z, r == 0);
                    self.registers.set_flag(FLAG_H, (v & 0x0F) == 0x0F);
                    self.write_r8(y, r, mmu);
                    if y == 6 { 12 } else { 4 }
                }
                5 => {
                    let v = self.read_r8(y, mmu);
                    let r = v.wrapping_sub(1);
                    self.registers.set_flag(FLAG_N, true);
                    self.registers.set_flag(FLAG_Z, r == 0);
                    self.registers.set_flag(FLAG_H, (v & 0x0F) == 0);
                    self.write_r8(y, r, mmu);
                    if y == 6 { 12 } else { 4 }
                }
                6 => {
                    let v = self.read_u8(mmu);
                    self.write_r8(y, v, mmu);
                    if y == 6 { 12 } else { 8 }
                }
                _ => {
                    match y {
                        0..=3 => {
                            let (r, c) = self.rot_shift(y, self.registers.a);
                            self.registers.a = r;
                            self.registers.f = if c { FLAG_C } else { 0 };
                        }
                        4 => { // DAA
                            let mut a = self.registers.a as u16;
                            if !self.registers.get_flag(FLAG_N) {
                                if self.registers.get_flag(FLAG_H) || (a & 0x0F) > 9 { a += 0x06; }
                                if self.registers.get_flag(FLAG_C) || a > 0x9F {
                                    a += 0x60;
                                    self.registers.set_flag(FLAG_C, true);
                                }
                            } else {
                                if self.registers.get_flag(FLAG_H) { a = a.wrapping_sub(6) & 0xFF; }
                                if self.registers.get_flag(FLAG_C) { a = a.wrapping_sub(0x60); }
                            }
                            self.registers.a = a as u8;
                            self.registers.set_flag(FLAG_Z, self.registers.a == 0);
                            self.registers.set_flag(FLAG_H, false);
                        }
                        5 => { self.registers.a = !self.registers.a; self.registers.f |= FLAG_N | FLAG_H; }
                        6 => { self.registers.f = (self.registers.f & FLAG_Z) | FLAG_C; }
                        _ => {
                            let c = !self.registers.get_flag(FLAG_C);
                            self.registers.f = (self.registers.f & FLAG_Z) | if c { FLAG_C } else { 0 };
                        }
                    }
                    4
                }
            },
            _ => match z { // x == 3
                0 => match y {
                    0..=3 => {
                        if self.cond(y) { self.registers.pc = self.pop_word(mmu); 20 } else { 8 }
                    }
                    4 => { let off = self.read_u8(mmu) as u16; mmu.write_byte(0xFF00 + off, self.registers.a); 12 }
                    5 => { self.registers.sp = self.add_sp_r8(mmu); 16 }
                    6 => { let off = self.read_u8(mmu) as u16; self.registers.a = mmu.read_byte(0xFF00 + off); 12 }
                    _ => { let r = self.add_sp_r8(mmu); self.registers.set_hl(r); 12 }
                },
                1 => {
                    if q == 0 {
                        let val = self.pop_word(mmu);
                        match p {
                            0 => self.registers.set_bc(val),
                            1 => self.registers.set_de(val),
                            2 => self.registers.set_hl(val),
                            _ => self.registers.set_af(val),
                        }
                        12
                    } else {
                        match p {
                            0 => { self.registers.pc = self.pop_word(mmu); 16 }
                            1 => { self.registers.pc = self.pop_word(mmu); self.ime = true; 16 }
                            2 => { self.registers.pc = self.registers.get_hl(); 4 }
                            _ => { self.registers.sp = self.registers.get_hl(); 8 }
                        }
                    }
                }
                2 => match y {
                    0..=3 => {
                        let addr = self.read_u16(mmu);
                        if self.cond(y) { self.registers.pc = addr; 16 } else { 12 }
                    }
                    4 => { mmu.write_byte(0xFF00 + self.registers.c as u16, self.registers.a); 8 }
                    5 => { let addr = self.read_u16(mmu); mmu.write_byte(addr, self.registers.a); 16 }
                    6 => { self.registers.a = mmu.read_byte(0xFF00 + self.registers.c as u16); 8 }
                    _ => { let addr = self.read_u16(mmu); self.registers.a = mmu.read_byte(addr); 16 }
                },
                3 => match y {
                    0 => { self.registers.pc = self.read_u16(mmu); 16 }
                    1 => { let cb = self.read_u8(mmu); self.execute_cb(cb, mmu) }
                    6 => { self.ime = false; self.ei_delay = false; 4 } // DI cancels pending EI
                    7 => { self.ei_delay = true; 4 }
                    _ => 4, // illegal opcodes
                },
                4 => {
                    if y < 4 {
                        let addr = self.read_u16(mmu);
                        if self.cond(y) {
                            let next = self.registers.pc;
                            self.push_word(next, mmu);
                            self.registers.pc = addr;
                            24
                        } else {
                            12
                        }
                    } else {
                        4
                    }
                }
                5 => {
                    if q == 0 {
                        let val = match p {
                            0 => self.registers.get_bc(),
                            1 => self.registers.get_de(),
                            2 => self.registers.get_hl(),
                            _ => self.registers.get_af(),
                        };
                        self.push_word(val, mmu);
                        16
                    } else if p == 0 {
                        let addr = self.read_u16(mmu);
                        let next = self.registers.pc;
                        self.push_word(next, mmu);
                        self.registers.pc = addr;
                        24
                    } else {
                        4
                    }
                }
                6 => {
                    let val = self.read_u8(mmu);
                    self.alu_op(y, val);
                    8
                }
                _ => {
                    let next = self.registers.pc;
                    self.push_word(next, mmu);
                    self.registers.pc = (y as u16) * 8;
                    16
                }
            },
        }
    }

    #[inline]
    fn rot_shift(&self, op: u8, mut val: u8) -> (u8, bool) {
        let c = self.registers.get_flag(FLAG_C) as u8;
        let carry = match op {
            0 => { let b = (val & 0x80) != 0; val = val.rotate_left(1); b } // RLC
            1 => { let b = (val & 0x01) != 0; val = val.rotate_right(1); b } // RRC
            2 => { let b = (val & 0x80) != 0; val = (val << 1) | c; b } // RL
            3 => { let b = (val & 0x01) != 0; val = (val >> 1) | (c << 7); b } // RR
            4 => { let b = (val & 0x80) != 0; val <<= 1; b } // SLA
            5 => { let b = (val & 0x01) != 0; val = ((val as i8) >> 1) as u8; b } // SRA
            6 => { val = val.rotate_left(4); false } // SWAP
            _ => { let b = (val & 0x01) != 0; val >>= 1; b } // SRL
        };
        (val, carry)
    }

    fn execute_cb(&mut self, cb: u8, mmu: &mut Mmu) -> u32 {
        let mode = cb >> 6;
        let bit = (cb >> 3) & 7;
        let reg = cb & 7;
        let mut val = self.read_r8(reg, mmu);
        match mode {
            0 => {
                let (r, c) = self.rot_shift(bit, val);
                val = r;
                self.registers.f = ((val == 0) as u8 * FLAG_Z) | (c as u8 * FLAG_C);
            }
            1 => {
                let zero = (val & (1 << bit)) == 0;
                self.registers.set_flag(FLAG_Z, zero);
                self.registers.set_flag(FLAG_N, false);
                self.registers.set_flag(FLAG_H, true);
                return if reg == 6 { 12 } else { 8 };
            }
            2 => val &= !(1 << bit),
            _ => val |= 1 << bit,
        }
        self.write_r8(reg, val, mmu);
        if reg == 6 { 16 } else { 8 }
    }

    /// Compute `SP + signed r8` and flags using the *pre-addition* SP value.
    #[inline]
    fn add_sp_r8(&mut self, mmu: &Mmu) -> u16 {
        let sp = self.registers.sp;
        let off = self.read_u8(mmu) as i8 as i16 as u16;
        let res = sp.wrapping_add(off);
        self.registers.f = 0;
        self.registers.set_flag(FLAG_H, ((sp & 0x0F) + (off & 0x0F)) > 0x0F);
        self.registers.set_flag(FLAG_C, ((sp & 0xFF) + (off & 0xFF)) > 0xFF);
        res
    }

    #[inline]
    fn alu_add(&mut self, val: u8, use_carry: bool) {
        let c = if use_carry && self.registers.get_flag(FLAG_C) { 1u16 } else { 0 };
        let a = self.registers.a as u16;
        let v = val as u16;
        let res = a + v + c;
        self.registers.a = res as u8;
        self.registers.f = ((self.registers.a == 0) as u8 * FLAG_Z)
            | (((a & 0x0F) + (v & 0x0F) + c > 0x0F) as u8 * FLAG_H)
            | ((res > 0xFF) as u8 * FLAG_C);
    }

    #[inline]
    fn alu_sub(&mut self, val: u8, use_carry: bool) {
        let c = if use_carry && self.registers.get_flag(FLAG_C) { 1u16 } else { 0 };
        let a = self.registers.a as u16;
        let v = val as u16;
        let res = a.wrapping_sub(v).wrapping_sub(c);
        self.registers.a = res as u8;
        self.registers.f = FLAG_N
            | ((self.registers.a == 0) as u8 * FLAG_Z)
            | (((a & 0x0F) < (v & 0x0F) + c) as u8 * FLAG_H)
            | ((a < v + c) as u8 * FLAG_C);
    }

    #[inline]
    fn alu_cp(&mut self, val: u8) {
        let a = self.registers.a;
        self.registers.f = FLAG_N
            | ((a == val) as u8 * FLAG_Z)
            | (((a & 0x0F) < (val & 0x0F)) as u8 * FLAG_H)
            | ((a < val) as u8 * FLAG_C);
    }

    #[inline]
    fn alu_add_hl(&mut self, val: u16) {
        let hl = self.registers.get_hl() as u32;
        let v = val as u32;
        let res = hl + v;
        self.registers.set_flag(FLAG_N, false);
        self.registers.set_flag(FLAG_H, (hl & 0x0FFF) + (v & 0x0FFF) > 0x0FFF);
        self.registers.set_flag(FLAG_C, res > 0xFFFF);
        self.registers.set_hl(res as u16);
    }

    #[inline]
    fn read_u8(&mut self, mmu: &Mmu) -> u8 {
        let pc = self.registers.pc;
        self.registers.pc = pc.wrapping_add(1);
        mmu.read_byte(pc)
    }

    #[inline]
    fn read_u16(&mut self, mmu: &Mmu) -> u16 {
        let lo = self.read_u8(mmu) as u16;
        let hi = self.read_u8(mmu) as u16;
        (hi << 8) | lo
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ld_a_d8_and_ld_hl_a_and_push_pop() {
        let mut cpu = Cpu::new();
        let mut mmu = Mmu::new(vec![0u8; 0x8000], None);
        mmu.write_byte(0xC000, 0x3E);
        mmu.write_byte(0xC001, 0x42);
        cpu.registers.pc = 0xC000;
        cpu.step(&mut mmu);
        assert_eq!(cpu.registers.a, 0x42);
        assert_eq!(cpu.registers.pc, 0xC002);

        cpu.registers.set_hl(0xC123);
        mmu.write_byte(0xC002, 0x77);
        cpu.step(&mut mmu);
        assert_eq!(mmu.read_byte(0xC123), 0x42);

        cpu.registers.sp = 0xC0FF;
        cpu.registers.a = 0xAB;
        cpu.registers.f = 0xC0;
        mmu.write_byte(0xC003, 0xF5);
        cpu.step(&mut mmu);
        assert_eq!(cpu.registers.sp, 0xC0FD);
        cpu.registers.a = 0;
        cpu.registers.f = 0;
        mmu.write_byte(0xC004, 0xF1);
        cpu.step(&mut mmu);
        assert_eq!((cpu.registers.sp, cpu.registers.a, cpu.registers.f), (0xC0FF, 0xAB, 0xC0));
    }

    #[test]
    fn add_sp_r8_uses_pre_add_sp_for_flags() {
        let mut cpu = Cpu::new();
        let mut mmu = Mmu::new(vec![0u8; 0x8000], None);
        cpu.registers.sp = 0x000F;
        cpu.registers.pc = 0xC000;
        mmu.write_byte(0xC000, 0xE8); // ADD SP, +1 -> 0x0010 (H=1, C=0)
        mmu.write_byte(0xC001, 0x01);
        cpu.step(&mut mmu);
        assert_eq!(cpu.registers.sp, 0x0010);
        assert!(cpu.registers.get_flag(FLAG_H), "0x0F + 0x01 must set H");
        assert!(!cpu.registers.get_flag(FLAG_C));
    }

    #[test]
    fn ld_nn_sp_wraps_at_ffff() {
        let mut cpu = Cpu::new();
        let mut mmu = Mmu::new(vec![0u8; 0x8000], None);
        cpu.registers.sp = 0x1234;
        cpu.registers.pc = 0xC000;
        mmu.write_byte(0xC000, 0x08);
        mmu.write_byte(0xC001, 0xFF);
        mmu.write_byte(0xC002, 0xFF);
        cpu.step(&mut mmu);
        assert_eq!(mmu.ie, 0x34);
    }

    #[test]
    fn halt_bug_if_mask_and_di_after_ei() {
        let mut cpu = Cpu::new();
        let mut mmu = Mmu::new(vec![0u8; 0x8000], None);
        // IE high bits (0xE0) must NOT wake HALT.
        mmu.ie = 0xE0;
        mmu.io[0x0F] = 0xE1;
        cpu.halted = true;
        assert!(cpu.check_interrupts(&mut mmu).is_none());
        assert!(cpu.halted);

        // HALT bug: IME=0 with enabled pending IRQ repeats next byte.
        cpu.halted = false;
        cpu.ime = false;
        mmu.ie = 0x01;
        mmu.io[0x0F] = 0xE1;
        cpu.registers.b = 0;
        cpu.registers.pc = 0xC000;
        mmu.write_byte(0xC000, 0x76); // HALT
        mmu.write_byte(0xC001, 0x04); // INC B (executes twice)
        cpu.step(&mut mmu);
        assert!(!cpu.halted);
        cpu.step(&mut mmu);
        assert_eq!(cpu.registers.b, 1);
        assert_eq!(cpu.registers.pc, 0xC001);
        cpu.step(&mut mmu);
        assert_eq!(cpu.registers.b, 2);
        assert_eq!(cpu.registers.pc, 0xC002);

        // DI immediately after EI must clear ei_delay.
        cpu.ime = false;
        cpu.ei_delay = false;
        mmu.ie = 0;
        mmu.write_byte(0xC002, 0xFB); // EI
        mmu.write_byte(0xC003, 0xF3); // DI
        cpu.step(&mut mmu);
        cpu.step(&mut mmu);
        assert!(!cpu.ime && !cpu.ei_delay);
    }

    #[test]
    fn o1_timers_match_double_speed_and_div_reset() {
        let mut cpu = Cpu::new();
        let mut mmu = Mmu::new(vec![0u8; 0x8000], None);
        cpu.div_counter = 0;
        cpu.double_speed = true;
        mmu.io[0x07] = 0x05; // enable, 16 T-cycle period
        mmu.io[0x05] = 0xFE;
        mmu.io[0x06] = 0x10;
        mmu.io[0x0F] = 0xE0;
        cpu.update_timers(32, &mut mmu); // 2 edges -> 0xFE -> 0xFF -> reload 0x10 + IRQ
        assert_eq!(mmu.io[0x05], 0x10);
        assert_eq!(mmu.io[0x0F] & 0x04, 0x04);
        assert_eq!(mmu.io[0x04], 0);

        mmu.write_byte(0xFF04, 0x55);
        cpu.update_timers(4, &mut mmu);
        assert_eq!(cpu.div_counter, 4);
    }
}
