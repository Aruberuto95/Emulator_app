// core/src/nds/spi.rs

use crate::snapshot::{snap_bytes, snap_enum, Snap, Visitor};

pub const FIRMWARE_BYTES: usize = 0x40000;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TscState {
    #[default]
    ExpectControl,
    ExpectData,
}

#[derive(Clone, Debug, Default)]
pub struct TouchScreenController {
    pub touch_x: u16,
    pub touch_y: u16,
    pub touch_pressed: bool,
    pub state: TscState,
    pub current_channel: u8,
    pub mode_8bit: bool,
    pub result: u16,
    pub byte_count: usize,
    #[cfg(test)]
    pub conv_counts: [u32; 8],
    #[cfg(test)]
    pub io_log: Vec<(u8, u8)>,
    #[cfg(test)]
    pub io_log_on: bool,
}

impl TouchScreenController {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn process_byte(&mut self, val: u8) -> u8 {
        let out = self.process_byte_inner(val);
        #[cfg(test)]
        if self.io_log_on && self.io_log.len() < 4096 {
            self.io_log.push((val, out));
        }
        out
    }

    fn latch_control(&mut self, val: u8) {
        self.current_channel = (val >> 4) & 0x7;
        #[cfg(test)]
        {
            let idx = self.current_channel as usize;
            self.conv_counts[idx] = self.conv_counts[idx].wrapping_add(1);
        }
        self.mode_8bit = (val & 0x08) != 0;
        self.byte_count = 0;
        self.state = TscState::ExpectData;
        self.result = self.calculate_result();
    }

    fn process_byte_inner(&mut self, val: u8) -> u8 {
        match self.state {
            TscState::ExpectControl => {
                if (val & 0x80) != 0 {
                    self.latch_control(val);
                }
                0
            }
            TscState::ExpectData => {
                let response = if self.mode_8bit {
                    if self.byte_count == 0 {
                        self.byte_count += 1;
                        self.state = TscState::ExpectControl;
                        ((self.result >> 4) & 0xFF) as u8
                    } else {
                        0
                    }
                } else if self.byte_count == 0 {
                    self.byte_count += 1;
                    ((self.result >> 5) & 0x7F) as u8
                } else if self.byte_count == 1 {
                    self.byte_count += 1;
                    self.state = TscState::ExpectControl;
                    ((self.result << 3) & 0xF8) as u8
                } else {
                    0
                };
                // Support overlapped pipelined TSC2046 conversions.
                if (val & 0x80) != 0 {
                    self.latch_control(val);
                }
                response
            }
        }
    }

    pub fn calculate_result(&self) -> u16 {
        if !self.touch_pressed {
            return match self.current_channel {
                1 | 4 => 0xFFF,
                _ => 0,
            };
        }
        match self.current_channel {
            1 => (i32::from(self.touch_y) * 20 + 128).clamp(0, 4095) as u16,
            5 => (i32::from(self.touch_x) * 15 + 128).clamp(0, 4095) as u16,
            3 => 100,
            4 => 200,
            _ => 0,
        }
    }

    pub fn reset_state(&mut self) {
        self.state = TscState::ExpectControl;
        self.byte_count = 0;
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PmicStateEnum {
    #[default]
    ExpectCommand,
    ExpectData,
}

#[derive(Clone, Debug, Default)]
pub struct PmicState {
    pub control: u8,
    pub reg_addr: u8,
    pub is_read: bool,
    pub state: PmicStateEnum,
}

impl PmicState {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn process_byte(&mut self, val: u8) -> u8 {
        match self.state {
            PmicStateEnum::ExpectCommand => {
                self.is_read = (val & 0x80) != 0;
                self.reg_addr = val & 0x7F;
                self.state = PmicStateEnum::ExpectData;
                0
            }
            PmicStateEnum::ExpectData => {
                self.state = PmicStateEnum::ExpectCommand;
                if self.is_read {
                    match self.reg_addr {
                        0 => 0x03, // Both backlights on
                        1 => 0x00, // Full battery
                        _ => 0,
                    }
                } else {
                    0
                }
            }
        }
    }
}

/// Firmware serial flash (SPI device 1, 256 KB).
#[derive(Clone, Debug)]
pub struct FirmwareState {
    cmd: Option<u8>,
    idx: u32,
    addr: u32,
    wel: bool,
    data: Vec<u8>,
    wip_reads: u8,
    #[cfg(test)]
    pub log_on: bool,
    #[cfg(test)]
    pub read_log: Vec<(u32, u8)>,
}

impl Default for FirmwareState {
    fn default() -> Self {
        Self {
            cmd: None,
            idx: 0,
            addr: 0,
            wel: false,
            data: Self::initial_image(),
            wip_reads: 0,
            #[cfg(test)]
            log_on: false,
            #[cfg(test)]
            read_log: Vec::new(),
        }
    }
}

impl FirmwareState {
    pub fn new() -> Self {
        Self::default()
    }

    fn initial_image() -> Vec<u8> {
        let mut d = vec![0xFF; FIRMWARE_BYTES];
        // User-settings offset /8 = 0x7FC0 -> 0x3FE00.
        d[0x20] = 0xC0;
        d[0x21] = 0x7F;
        let settings = crate::nds::hle::build_user_settings();
        d[0x3FE00..0x3FE00 + settings.len()].copy_from_slice(&settings);
        d
    }

    pub fn reset_state(&mut self) {
        if matches!(self.cmd, Some(0x02 | 0x0A | 0x01 | 0xDB)) {
            self.wip_reads = 2;
        }
        self.cmd = None;
        self.idx = 0;
        self.addr = 0;
    }

    pub fn process_byte(&mut self, val: u8) -> u8 {
        match self.cmd {
            None => {
                self.cmd = Some(val);
                match val {
                    0x06 => self.wel = true,
                    0x04 => self.wel = false,
                    _ => {}
                }
                0x00
            }
            Some(0x05) => {
                let mut status = 0u8;
                if self.wip_reads > 0 {
                    status |= 0x01 | if self.wel { 0x02 } else { 0 };
                    self.wip_reads -= 1;
                    if self.wip_reads == 0 {
                        self.wel = false;
                    }
                } else if self.wel {
                    status |= 0x02;
                }
                status
            }
            Some(0x03) => {
                self.idx += 1;
                if self.idx <= 3 {
                    self.addr = (self.addr << 8) | u32::from(val);
                    0x00
                } else {
                    let b = self.data[(self.addr as usize) & 0x3FFFF];
                    #[cfg(test)]
                    if self.idx == 4 && self.log_on && self.read_log.len() < 48 {
                        self.read_log.push((self.addr, b));
                    }
                    self.addr = self.addr.wrapping_add(1);
                    b
                }
            }
            Some(0x02 | 0x0A) => {
                self.idx += 1;
                if self.idx <= 3 {
                    self.addr = (self.addr << 8) | u32::from(val);
                } else {
                    self.data[(self.addr as usize) & 0x3FFFF] = val;
                    self.addr = self.addr.wrapping_add(1);
                }
                0x00
            }
            Some(_) => 0x00,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct SpiController {
    pub spicnt: u16,
    pub spidata: u16,
    pub tsc: TouchScreenController,
    pub pmic: PmicState,
    pub firmware: FirmwareState,
}

impl SpiController {
    pub fn new() -> Self {
        Self { firmware: FirmwareState::new(), ..Self::default() }
    }

    pub fn read_spicnt(&self) -> u16 {
        self.spicnt
    }

    pub fn write_spicnt(&mut self, val: u16) {
        self.spicnt = val & 0xCF03;
        if (self.spicnt & 0x8000) == 0 {
            self.reset_devices();
        }
    }

    pub fn read_spidata(&self) -> u16 {
        self.spidata
    }

    pub fn write_spidata(&mut self, val: u16) {
        if (self.spicnt & 0x8000) == 0 {
            return;
        }
        let byte = (val & 0xFF) as u8;
        self.spidata = match (self.spicnt >> 8) & 3 {
            0 => self.pmic.process_byte(byte),
            1 => self.firmware.process_byte(byte),
            2 => self.tsc.process_byte(byte),
            _ => 0xFF,
        } as u16;
        // CS-Hold is bit 11 on NDS7 SPICNT (bit 10 is bugged transfer size).
        if (self.spicnt & 0x0800) == 0 {
            self.reset_devices();
        }
    }

    fn reset_devices(&mut self) {
        self.tsc.reset_state();
        self.pmic.state = PmicStateEnum::ExpectCommand;
        self.firmware.reset_state();
    }
}

impl Snap for TouchScreenController {
    fn snap(&mut self, v: &mut dyn Visitor) {
        self.touch_x.snap(v);
        self.touch_y.snap(v);
        self.touch_pressed.snap(v);
        snap_enum(
            v,
            &mut self.state,
            |s| match s { TscState::ExpectControl => 0, TscState::ExpectData => 1 },
            |i| match i { 0 => Some(TscState::ExpectControl), 1 => Some(TscState::ExpectData), _ => None },
        );
        self.current_channel.snap(v);
        self.mode_8bit.snap(v);
        self.result.snap(v);
        self.byte_count.snap(v);
    }
}

impl Snap for PmicState {
    fn snap(&mut self, v: &mut dyn Visitor) {
        self.control.snap(v);
        self.reg_addr.snap(v);
        self.is_read.snap(v);
        snap_enum(
            v,
            &mut self.state,
            |s| match s { PmicStateEnum::ExpectCommand => 0, PmicStateEnum::ExpectData => 1 },
            |i| match i { 0 => Some(PmicStateEnum::ExpectCommand), 1 => Some(PmicStateEnum::ExpectData), _ => None },
        );
    }
}

impl Snap for FirmwareState {
    fn snap(&mut self, v: &mut dyn Visitor) {
        self.cmd.snap(v);
        self.idx.snap(v);
        self.addr.snap(v);
        self.wel.snap(v);
        snap_bytes(v, &mut self.data, FIRMWARE_BYTES, "firmware image size mismatch");
        self.wip_reads.snap(v);
    }
}

impl Snap for SpiController {
    fn snap(&mut self, v: &mut dyn Visitor) {
        self.spicnt.snap(v);
        self.spidata.snap(v);
        self.tsc.snap(v);
        self.pmic.snap(v);
        self.firmware.snap(v);
    }
}

#[cfg(test)]
mod tsc_tests {
    use super::*;

    #[test]
    fn touch_transform_round_trips_without_saturating() {
        let mut tsc = TouchScreenController::new();
        tsc.touch_pressed = true;
        for x in 0..256u16 {
            tsc.touch_x = x;
            tsc.current_channel = 5;
            let adc = i32::from(tsc.calculate_result());
            assert!((1..4095).contains(&adc));
            assert_eq!(32 + (adc - 608) * (224 - 32) / (3488 - 608), i32::from(x));
        }
        for y in 0..192u16 {
            tsc.touch_y = y;
            tsc.current_channel = 1;
            let adc = i32::from(tsc.calculate_result());
            assert!((1..4095).contains(&adc));
            assert_eq!(24 + (adc - 608) * (168 - 24) / (3488 - 608), i32::from(y));
        }
    }

    #[test]
    fn tsc_overlapped_pipelined_and_pen_up() {
        let mut tsc = TouchScreenController { touch_x: 128, touch_y: 96, touch_pressed: true, ..Default::default() };
        assert_eq!(tsc.process_byte(0xD1), 0);
        let (hi1, lo1) = (tsc.process_byte(0x00), tsc.process_byte(0xD1));
        let (hi2, lo2) = (tsc.process_byte(0x00), tsc.process_byte(0xD1));
        assert_eq!((hi2, lo2), (hi1, lo1));
        assert_eq!((u16::from(hi1) << 5) | (u16::from(lo1) >> 3), 128 * 15 + 128);
        let _ = tsc.process_byte(0x91);
        let (hi_y, lo_y) = (tsc.process_byte(0x00), tsc.process_byte(0x00));
        assert_eq!((u16::from(hi_y) << 5) | (u16::from(lo_y) >> 3), 96 * 20 + 128);

        tsc.touch_pressed = false;
        tsc.process_byte(0x91);
        let (hi, lo) = (tsc.process_byte(0x00), tsc.process_byte(0x00));
        assert_eq!((u16::from(hi) << 5) | (u16::from(lo) >> 3), 0xFFF);
        tsc.process_byte(0xD1);
        assert_eq!(tsc.process_byte(0x00), 0);
    }
}
