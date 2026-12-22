use crate::{device, savestates, ui};

pub mod mempak;
pub mod rumble;

pub const JCMD_STATUS: u8 = 0x00;
pub const JCMD_CONTROLLER_READ: u8 = 0x01;
const JCMD_PAK_READ: u8 = 0x02;
const JCMD_PAK_WRITE: u8 = 0x03;
pub const JCMD_RESET: u8 = 0xFF;

const JDT_JOY_ABS_COUNTERS: u16 = 0x0001;
const JDT_JOY_PORT: u16 = 0x0004;
const PAK_CHUNK_SIZE: usize = 0x20;
const CONT_STATUS_PAK_PRESENT: u8 = 1;
const CONT_STATUS_PAK_NOT_PRESENT: u8 = 2;
const CONT_FLAVOR: u16 = JDT_JOY_ABS_COUNTERS | JDT_JOY_PORT;

#[derive(Copy, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum PakType {
    None = 0,
    MemPak = 1,
    RumblePak = 2,
}

#[derive(Copy, Clone, serde::Serialize, serde::Deserialize)]
pub struct PakHandler {
    #[serde(skip, default = "savestates::default_pak_handler")]
    pub read: fn(&mut device::Device, usize, u16, usize, usize),
    #[serde(skip, default = "savestates::default_pak_handler")]
    pub write: fn(&mut device::Device, usize, u16, usize, usize),
    pub pak_type: PakType,
}

impl PakHandler {
    pub const fn mempak() -> Self {
        Self {
            read: mempak::read,
            write: mempak::write,
            pak_type: PakType::MemPak,
        }
    }
    pub fn for_type(pak_type: PakType) -> Option<Self> {
        match pak_type {
            PakType::MemPak => Some(Self::mempak()),
            PakType::RumblePak => Some(Self {
                read: rumble::read,
                write: rumble::write,
                pak_type,
            }),
            PakType::None => None,
        }
    }
}

pub fn process(device: &mut device::Device, channel: usize) {
    let ch = device.pif.channels[channel];
    let (Some(tx_buf), Some(rx_buf)) = (ch.tx_buf, ch.rx_buf) else {
        return;
    };
    if tx_buf >= device::pif::PIF_RAM_SIZE {
        return;
    }
    match device.pif.ram[tx_buf] {
        JCMD_RESET | JCMD_STATUS => {
            if rx_buf + 3 > device::pif::PIF_RAM_SIZE {
                return;
            }
            device.pif.ram[rx_buf] = CONT_FLAVOR as u8;
            device.pif.ram[rx_buf + 1] = (CONT_FLAVOR >> 8) as u8;
            device.pif.ram[rx_buf + 2] = if ch.pak_handler.is_some() {
                CONT_STATUS_PAK_PRESENT
            } else {
                CONT_STATUS_PAK_NOT_PRESENT
            };
        }
        JCMD_CONTROLLER_READ => {
            if let Some(dst) = device.pif.ram.get_mut(rx_buf..rx_buf + 4) {
                dst.copy_from_slice(&ui::input::get(&device.ui, channel).to_ne_bytes());
            }
        }
        JCMD_PAK_READ => pak_transfer(device, tx_buf + 1, rx_buf, rx_buf + PAK_CHUNK_SIZE, channel, false),
        JCMD_PAK_WRITE => pak_transfer(device, tx_buf + 1, tx_buf + 3, rx_buf, channel, true),
        _ => {}
    }
}

fn pak_transfer(
    device: &mut device::Device,
    addr_acrc: usize,
    data: usize,
    dcrc: usize,
    channel: usize,
    is_write: bool,
) {
    if addr_acrc + 2 > device::pif::PIF_RAM_SIZE
        || data + PAK_CHUNK_SIZE > device::pif::PIF_RAM_SIZE
        || dcrc >= device::pif::PIF_RAM_SIZE
    {
        return;
    }
    let address =
        ((device.pif.ram[addr_acrc] as u16) << 8) | (device.pif.ram[addr_acrc + 1] & 0xE0) as u16;
    if let Some(handler) = device.pif.channels[channel].pak_handler {
        let func = if is_write { handler.write } else { handler.read };
        func(device, channel, address, data, PAK_CHUNK_SIZE);
        device.pif.ram[dcrc] = data_crc(&device.pif.ram, data, PAK_CHUNK_SIZE);
    } else {
        device.pif.ram[dcrc] = !data_crc(&device.pif.ram, data, PAK_CHUNK_SIZE);
    }
}

fn data_crc(ram: &[u8; device::pif::PIF_RAM_SIZE], data_offset: usize, size: usize) -> u8 {
    let mut crc = 0u8;
    for i in 0..=size {
        let byte = if i < size { ram[data_offset + i] } else { 0 };
        for bit in (0..8).rev() {
            let xor_tap = if crc & 0x80 != 0 { 0x85 } else { 0 };
            crc = (crc << 1) | ((byte >> bit) & 1);
            crc ^= xor_tap;
        }
    }
    crc
}
