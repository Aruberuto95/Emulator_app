mod rom;
use crate::device;

#[derive(serde::Serialize, serde::Deserialize)]
pub struct Pif {
    #[serde(with = "serde_big_array::BigArray")]
    pub rom: [u8; 1984],
    #[serde(with = "serde_big_array::BigArray")]
    pub ram: [u8; 64],
    pub channels: [PifChannel; 5],
}

#[derive(Copy, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct PifChannel {
    pub tx: Option<usize>,
    pub tx_buf: Option<usize>,
    pub rx: Option<usize>,
    pub rx_buf: Option<usize>,
    #[serde(skip)]
    pub process: Option<fn(&mut device::Device, usize)>,
    pub pak_handler: Option<device::controller::PakHandler>,
}

pub const PIF_RAM_SIZE: usize = 64;
const PIF_CHANNELS_COUNT: usize = 5;
const PIF_RAM_OFFSET: usize = 0x7C0;
const PIF_MASK: usize = 0xFFFF;
const CHL_LEN: usize = 0x20;

pub fn read_mem(
    device: &mut device::Device,
    address: u64,
    _access_size: device::memory::AccessSize,
) -> u32 {
    device::cop0::add_cycles(device, 3000);
    let masked = address as usize & PIF_MASK;
    if masked < PIF_RAM_OFFSET {
        device
            .pif
            .rom
            .get(masked..masked + 4)
            .map_or(0, |b| u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
    } else {
        let off = masked - PIF_RAM_OFFSET;
        device
            .pif
            .ram
            .get(off..off + 4)
            .map_or(0, |b| u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
    }
}

pub fn write_mem(device: &mut device::Device, address: u64, value: u32, mask: u32) {
    let masked = address as usize & PIF_MASK;
    if masked < PIF_RAM_OFFSET {
        return; // PIF ROM is read-only on hardware.
    }
    let off = masked - PIF_RAM_OFFSET;
    let Some(dst) = device.pif.ram.get_mut(off..off + 4) else {
        return;
    };
    let mut data = u32::from_be_bytes([dst[0], dst[1], dst[2], dst[3]]);
    device::memory::masked_write_32(&mut data, value, mask);
    dst.copy_from_slice(&data.to_be_bytes());
    device.si.dma_dir = device::si::DmaDir::Write;
    device::events::create_event(device, device::events::EVENT_TYPE_SI, 3200);
    device.si.regs[device::si::SI_STATUS_REG] |=
        device::si::SI_STATUS_DMA_BUSY | device::si::SI_STATUS_IO_BUSY;
}

fn process_channel(device: &mut device::Device, channel: usize) -> usize {
    let (Some(tx), Some(rx)) = (device.pif.channels[channel].tx, device.pif.channels[channel].rx)
    else {
        return 0;
    };
    if tx >= PIF_RAM_SIZE || rx >= PIF_RAM_SIZE {
        return 0;
    }
    device.pif.ram[tx] &= 0x3F;
    device.pif.ram[rx] &= 0x3F;
    let Some(handler) = device.pif.channels[channel].process else {
        device.pif.ram[rx] |= 0x80;
        return 0;
    };
    handler(device, channel);
    1
}

pub fn update_pif_ram(device: &mut device::Device) -> u64 {
    let mut active_channels = 0;
    for k in 0..PIF_CHANNELS_COUNT {
        active_channels += process_channel(device, k);
    }
    (24000 + active_channels * 30000) as u64
}

fn disable_pif_channel(channel: &mut PifChannel) {
    channel.tx = None;
    channel.rx = None;
    channel.tx_buf = None;
    channel.rx_buf = None;
}

fn setup_pif_channel(device: &mut device::Device, channel: usize, buf: usize) -> usize {
    if buf + 2 > PIF_RAM_SIZE {
        disable_pif_channel(&mut device.pif.channels[channel]);
        return PIF_RAM_SIZE;
    }
    let tx = (device.pif.ram[buf] & 0x3F) as usize;
    let rx = (device.pif.ram[buf + 1] & 0x3F) as usize;
    let total = 2 + tx + rx;
    if buf + total > PIF_RAM_SIZE {
        disable_pif_channel(&mut device.pif.channels[channel]);
        return PIF_RAM_SIZE;
    }
    let ch = &mut device.pif.channels[channel];
    ch.tx = Some(buf);
    ch.rx = Some(buf + 1);
    ch.tx_buf = Some(buf + 2);
    ch.rx_buf = Some(buf + 2 + tx);
    total
}

fn setup_channels_format(device: &mut device::Device) {
    let mut i = 0usize;
    let mut k = 0usize;
    while i < PIF_RAM_SIZE && k < PIF_CHANNELS_COUNT {
        match device.pif.ram[i] {
            0x00 | 0xFD => {
                disable_pif_channel(&mut device.pif.channels[k]);
                k += 1;
                i += 1;
            }
            0xFF => i += 1,
            0xFE => {
                while k < PIF_CHANNELS_COUNT {
                    disable_pif_channel(&mut device.pif.channels[k]);
                    k += 1;
                }
            }
            _ => {
                // Skip bogus byte sent by some games (Yoshi's Story, Top Gear Rally 2, etc.).
                if i + 1 < PIF_RAM_SIZE && device.pif.ram[i + 1] == 0xFE {
                    i += 1;
                    continue;
                }
                if i + 2 >= PIF_RAM_SIZE {
                    break;
                }
                i += setup_pif_channel(device, k, i);
                k += 1;
            }
        }
    }
}

pub fn process_ram(device: &mut device::Device) {
    let mut clrmask = 0x00u8;
    let command = device.pif.ram[0x3F];
    if command & 0x01 != 0 {
        setup_channels_format(device);
        clrmask |= 0x01;
    }
    if command & 0x02 != 0 {
        for k in 0..PIF_CHANNELS_COUNT {
            disable_pif_channel(&mut device.pif.channels[k]);
        }
        process_cic_challenge(device);
        clrmask |= 0x02;
    }
    if command & 0x08 != 0 {
        clrmask |= 0x08;
    }
    if command & 0x10 != 0 {
        device.pif.rom.fill(0);
    }
    if command & 0x20 != 0 {
        device.pif.ram[0x3F] = 0x80;
    }
    device.pif.ram[0x3F] &= !clrmask;
}

pub fn connect_pif_channels(device: &mut device::Device) {
    for i in 0..4 {
        device.pif.channels[i].process =
            device.ui.controllers[i].then_some(device::controller::process);
    }
    device.pif.channels[4].process = Some(device::cart::process);
}

pub(crate) fn get_default_handler(device: &device::Device) -> device::controller::PakHandler {
    if device.ui.game_id == "NCT" {
        device::controller::PakHandler {
            read: device::controller::rumble::read,
            write: device::controller::rumble::write,
            pak_type: device::controller::PakType::RumblePak,
        }
    } else {
        device::controller::PakHandler::mempak()
    }
}

pub fn init(device: &mut device::Device) {
    device.pif.rom = if device.cart.pal {
        rom::PAL_PIF_ROM
    } else {
        rom::NTSC_PIF_ROM
    };
    device.pif.ram[0x26] = device.cart.cic_seed;
    device.pif.ram[0x27] = device.cart.cic_seed;
    let default_handler = get_default_handler(device);
    connect_pif_channels(device);
    for i in 0..4 {
        if device.ui.controllers[i] {
            device.pif.channels[i].pak_handler = Some(default_handler);
        }
    }
}

fn process_cic_challenge(device: &mut device::Device) {
    let mut challenge = [0u8; 30];
    let mut response = [0u8; 30];
    for i in 0..15 {
        let b = device.pif.ram[0x30 + i];
        challenge[i * 2] = (b >> 4) & 0x0F;
        challenge[i * 2 + 1] = b & 0x0F;
    }
    n64_cic_nus_6105(challenge, &mut response, CHL_LEN - 2);
    device.pif.ram[0x2E] = 0;
    device.pif.ram[0x2F] = 0;
    for i in 0..15 {
        device.pif.ram[0x30 + i] = (response[i * 2] << 4) + response[i * 2 + 1];
    }
}

fn n64_cic_nus_6105(chl: [u8; 30], rsp: &mut [u8; 30], len: usize) {
    const LUT0: [u8; 0x10] = [
        0x4, 0x7, 0xA, 0x7, 0xE, 0x5, 0xE, 0x1, 0xC, 0xF, 0x8, 0xF, 0x6, 0x3, 0x6, 0x9,
    ];
    const LUT1: [u8; 0x10] = [
        0x4, 0x1, 0xA, 0x7, 0xE, 0x5, 0xE, 0x1, 0xC, 0x9, 0x8, 0x5, 0x6, 0x3, 0xC, 0x9,
    ];
    let mut key = 0xB;
    let mut use_lut1 = false;
    for i in 0..len {
        let lut = if use_lut1 { &LUT1 } else { &LUT0 };
        let r = (key + 5 * chl[i]) & 0xF;
        rsp[i] = r;
        key = lut[r as usize];
        let sgn = (r >> 3) & 1;
        let mag = (if sgn == 1 { !r } else { r }) & 7;
        let mut modd = if mag % 3 == 1 { sgn } else { 1 - sgn };
        if use_lut1 && (r == 0x1 || r == 0x9) {
            modd = 1;
        }
        if use_lut1 && (r == 0xB || r == 0xE) {
            modd = 0;
        }
        use_lut1 = modd == 1;
    }
}
