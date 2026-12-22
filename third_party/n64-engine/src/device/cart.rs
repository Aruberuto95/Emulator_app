use chrono::{Datelike, Timelike};
use std::sync::Arc;

use crate::{device, ui};

pub mod rom;
pub mod sram;

const JCMD_STATUS: u8 = 0x00;
const JCMD_EEPROM_READ: u8 = 0x04;
const JCMD_EEPROM_WRITE: u8 = 0x05;
const JCMD_AF_RTC_STATUS: u8 = 0x06;
const JCMD_AF_RTC_READ: u8 = 0x07;
const JCMD_AF_RTC_WRITE: u8 = 0x08;
const JCMD_RESET: u8 = 0xFF;

const JDT_AF_RTC: u16 = 0x1000;
const JDT_EEPROM_4K: u16 = 0x8000;
const JDT_EEPROM_16K: u16 = 0xC000;
const EEPROM_BLOCK_SIZE: usize = 8;
pub const EEPROM_MAX_SIZE: usize = 0x800;

#[derive(serde::Serialize, serde::Deserialize)]
pub struct AfRtc {
    pub control: u16,
}

fn byte2bcd(mut n: u32) -> u8 {
    n %= 100;
    (((n / 10) << 4) | (n % 10)) as u8
}

#[derive(serde::Serialize, serde::Deserialize)]
pub struct Cart {
    #[serde(skip, default = "empty_rom")]
    pub rom: Arc<[u8]>,
    pub pal: bool,
    pub latch: u32,
    pub cic_seed: u8,
    pub rtc: AfRtc,
    pub flashram: sram::Flashram,
    pub rtc_timestamp: i64,
}

fn empty_rom() -> Arc<[u8]> {
    Arc::from([])
}

pub fn process(device: &mut device::Device, channel: usize) {
    let ch = device.pif.channels[channel];
    let (Some(tx_buf), Some(rx), Some(rx_buf)) = (ch.tx_buf, ch.rx, ch.rx_buf) else {
        return;
    };
    if tx_buf >= device::pif::PIF_RAM_SIZE || rx >= device::pif::PIF_RAM_SIZE {
        return;
    }
    match device.pif.ram[tx_buf] {
        JCMD_RESET | JCMD_STATUS => {
            let eeprom_type = if device
                .ui
                .storage
                .save_type
                .contains(&ui::storage::SaveTypes::Eeprom16k)
            {
                JDT_EEPROM_16K
            } else if device
                .ui
                .storage
                .save_type
                .contains(&ui::storage::SaveTypes::Eeprom4k)
            {
                JDT_EEPROM_4K
            } else {
                device.pif.ram[rx] |= 0x80;
                return;
            };
            if rx_buf + 3 <= device::pif::PIF_RAM_SIZE {
                device.pif.ram[rx_buf] = eeprom_type as u8;
                device.pif.ram[rx_buf + 1] = (eeprom_type >> 8) as u8;
                device.pif.ram[rx_buf + 2] = 0;
            }
        }
        JCMD_EEPROM_READ => eeprom_read_block(device, tx_buf + 1, rx_buf),
        JCMD_EEPROM_WRITE => eeprom_write_block(device, tx_buf + 1, tx_buf + 2, rx_buf),
        JCMD_AF_RTC_STATUS => {
            if rx_buf + 3 <= device::pif::PIF_RAM_SIZE {
                device.pif.ram[rx_buf] = JDT_AF_RTC as u8;
                device.pif.ram[rx_buf + 1] = (JDT_AF_RTC >> 8) as u8;
                device.pif.ram[rx_buf + 2] = 0;
            }
        }
        JCMD_AF_RTC_READ => af_rtc_read_block(device, tx_buf + 1, rx_buf, rx_buf + 8),
        JCMD_AF_RTC_WRITE => af_rtc_write_block(device, tx_buf + 1, tx_buf + 2, rx_buf),
        _ => device.pif.ram[rx] |= 0x80,
    }
}

pub fn format_eeprom(device: &mut device::Device) {
    if device.ui.storage.saves.eeprom.data.len() < EEPROM_MAX_SIZE {
        device
            .ui
            .storage
            .saves
            .eeprom
            .data
            .resize(EEPROM_MAX_SIZE, 0xFF);
    }
}

fn eeprom_read_block(device: &mut device::Device, block: usize, offset: usize) {
    if block >= device::pif::PIF_RAM_SIZE || offset + EEPROM_BLOCK_SIZE > device::pif::PIF_RAM_SIZE {
        return;
    }
    let address = device.pif.ram[block] as usize * EEPROM_BLOCK_SIZE;
    format_eeprom(device);
    device.pif.ram[offset..offset + EEPROM_BLOCK_SIZE].copy_from_slice(
        &device.ui.storage.saves.eeprom.data[address..address + EEPROM_BLOCK_SIZE],
    );
}

fn eeprom_write_block(device: &mut device::Device, block: usize, offset: usize, status: usize) {
    if block >= device::pif::PIF_RAM_SIZE
        || offset + EEPROM_BLOCK_SIZE > device::pif::PIF_RAM_SIZE
        || status >= device::pif::PIF_RAM_SIZE
    {
        return;
    }
    let address = device.pif.ram[block] as usize * EEPROM_BLOCK_SIZE;
    format_eeprom(device);
    device.ui.storage.saves.eeprom.data[address..address + EEPROM_BLOCK_SIZE]
        .copy_from_slice(&device.pif.ram[offset..offset + EEPROM_BLOCK_SIZE]);
    device.pif.ram[status] = 0;
    device.ui.storage.saves.eeprom.written = true;
}

fn time2data(device: &mut device::Device, offset: usize) {
    let elapsed = (device.vi.frame_time * device.vi.vi_counter as f64) as i64;
    let timestamp = device.cart.rtc_timestamp.saturating_add(elapsed);
    let now = chrono::DateTime::from_timestamp(timestamp, 0)
        .unwrap_or_else(|| chrono::DateTime::from_timestamp(0, 0).unwrap_or_default());
    let year_off = (now.year() - 1900).max(0) as u32;
    device.pif.ram[offset] = byte2bcd(now.second());
    device.pif.ram[offset + 1] = byte2bcd(now.minute());
    device.pif.ram[offset + 2] = 0x80 + byte2bcd(now.hour());
    device.pif.ram[offset + 3] = byte2bcd(now.day());
    device.pif.ram[offset + 4] = byte2bcd(now.weekday().num_days_from_sunday());
    device.pif.ram[offset + 5] = byte2bcd(now.month());
    device.pif.ram[offset + 6] = byte2bcd(year_off);
    device.pif.ram[offset + 7] = byte2bcd(year_off / 100);
}

fn af_rtc_read_block(device: &mut device::Device, block: usize, offset: usize, status: usize) {
    if block >= device::pif::PIF_RAM_SIZE
        || offset + 8 > device::pif::PIF_RAM_SIZE
        || status >= device::pif::PIF_RAM_SIZE
    {
        return;
    }
    match device.pif.ram[block] {
        0 => {
            device.pif.ram[offset] = device.cart.rtc.control as u8;
            device.pif.ram[offset + 1] = (device.cart.rtc.control >> 8) as u8;
            device.pif.ram[status] = 0;
        }
        1 => {
            device.pif.ram[offset..offset + 8].fill(0);
            device.pif.ram[status] = 0;
        }
        2 => {
            time2data(device, offset);
            device.pif.ram[status] = 0;
        }
        _ => device.pif.ram[status] = 0x80,
    }
}

fn af_rtc_write_block(device: &mut device::Device, block: usize, offset: usize, status: usize) {
    if block >= device::pif::PIF_RAM_SIZE
        || offset + 2 > device::pif::PIF_RAM_SIZE
        || status >= device::pif::PIF_RAM_SIZE
    {
        return;
    }
    match device.pif.ram[block] {
        0 => {
            device.cart.rtc.control =
                ((device.pif.ram[offset + 1] as u16) << 8) | device.pif.ram[offset] as u16;
            device.pif.ram[status] = 0;
        }
        1 | 2 => device.pif.ram[status] = 0,
        _ => device.pif.ram[status] = 0x80,
    }
}
