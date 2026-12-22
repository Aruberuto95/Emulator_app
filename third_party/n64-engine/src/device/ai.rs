use crate::{device, ui};

const AI_DRAM_ADDR_REG: usize = 0;
const AI_LEN_REG: usize = 1;
const AI_STATUS_REG: usize = 3;
const AI_DACRATE_REG: usize = 4;
pub const AI_REGS_COUNT: usize = 6;

const AI_LEN_MASK: u32 = 0x3_FFFF;
const AI_STATUS_BUSY: u32 = 0x4000_0000;
const AI_STATUS_FULL: u32 = 0x8000_0000;

#[derive(serde::Serialize, serde::Deserialize)]
pub struct Ai {
    pub regs: [u32; AI_REGS_COUNT],
    pub fifo: [AiDma; 2],
    pub last_read: u64,
    pub delayed_carry: bool,
    pub freq: u64,
}

#[derive(Copy, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct AiDma {
    pub address: u64,
    pub length: u64,
    pub duration: u64,
}

fn get_remaining_dma_length(device: &device::Device) -> u64 {
    let duration = device.ai.fifo[0].duration;
    if duration == 0 {
        return 0;
    }
    let Some(next_ai_event) = device::events::get_event(device, device::events::EVENT_TYPE_AI)
    else {
        return 0;
    };
    let remaining = next_ai_event
        .count
        .saturating_sub(device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG]);
    let dma_length = (remaining.saturating_mul(device.ai.fifo[0].length)) / duration;
    dma_length & !7
}

fn get_dma_duration(device: &device::Device) -> u64 {
    let dac_div = 1u64.saturating_add(device.ai.regs[AI_DACRATE_REG] as u64);
    let samples_per_sec = device.vi.clock / dac_div;
    let bytes_per_sec = 4u64.saturating_mul(samples_per_sec);
    if bytes_per_sec == 0 {
        return 1;
    }
    let length = (device.ai.regs[AI_LEN_REG] & !7) as u64;
    let cycles_per_byte = (device.cpu.clock_rate / bytes_per_sec).max(1);
    length.saturating_mul(cycles_per_byte)
}

fn do_dma(device: &mut device::Device) {
    device.ai.last_read = device.ai.fifo[0].length;
    if device.ai.delayed_carry {
        device.ai.fifo[0].address =
            (device.ai.fifo[0].address + 0x2000) & device::rdram::RDRAM_MASK as u64;
    }
    device.ai.delayed_carry = ((device.ai.fifo[0].address + device.ai.fifo[0].length) & 0x1FFF) == 0;
    device::events::create_event(
        device,
        device::events::EVENT_TYPE_AI,
        device.ai.fifo[0].duration,
    );
    device::mi::set_rcp_interrupt(device, device::mi::MI_INTR_AI);
}

fn fifo_push(device: &mut device::Device) {
    let entry = AiDma {
        address: device.ai.regs[AI_DRAM_ADDR_REG] as u64 & device::rdram::RDRAM_MASK as u64,
        length: (device.ai.regs[AI_LEN_REG] & !7) as u64,
        duration: get_dma_duration(device),
    };
    if (device.ai.regs[AI_STATUS_REG] & AI_STATUS_BUSY) != 0 {
        device.ai.fifo[1] = entry;
        device.ai.regs[AI_STATUS_REG] |= AI_STATUS_FULL;
    } else {
        device.ai.fifo[0] = entry;
        device.ai.regs[AI_STATUS_REG] |= AI_STATUS_BUSY;
        do_dma(device);
    }
}

fn fifo_pop(device: &mut device::Device) {
    if device.ai.regs[AI_STATUS_REG] & AI_STATUS_FULL != 0 {
        device.ai.fifo[0] = device.ai.fifo[1];
        device.ai.regs[AI_STATUS_REG] &= !AI_STATUS_FULL;
        do_dma(device);
    } else {
        device.ai.regs[AI_STATUS_REG] &= !AI_STATUS_BUSY;
        device.ai.delayed_carry = false;
    }
}

pub fn read_regs(
    device: &mut device::Device,
    address: u64,
    _access_size: device::memory::AccessSize,
) -> u32 {
    let reg = ((address & 0xFFFF) >> 2) as usize;
    let return_value = if reg == AI_LEN_REG {
        let value = get_remaining_dma_length(device);
        if value < device.ai.last_read {
            let diff = device.ai.fifo[0].length.saturating_sub(device.ai.last_read);
            ui::audio::play_audio(
                device,
                (device.ai.fifo[0].address + diff) as usize,
                device.ai.last_read - value,
            );
            device.ai.last_read = value;
        }
        value as u32
    } else {
        device.ai.regs.get(reg).copied().unwrap_or(0)
    };
    device::cop0::add_cycles(device, 20);
    return_value
}

pub fn write_regs(device: &mut device::Device, address: u64, value: u32, mask: u32) {
    let reg = ((address & 0xFFFF) >> 2) as usize;
    if reg >= AI_REGS_COUNT {
        return;
    }
    match reg {
        AI_DRAM_ADDR_REG => {
            device::memory::masked_write_32(
                &mut device.ai.regs[reg],
                value & device::rdram::RDRAM_MASK as u32,
                mask,
            );
        }
        AI_LEN_REG => {
            device::memory::masked_write_32(&mut device.ai.regs[reg], value & AI_LEN_MASK, mask);
            if device.ai.regs[reg] != 0 {
                fifo_push(device);
            }
        }
        AI_STATUS_REG => device::mi::clear_rcp_interrupt(device, device::mi::MI_INTR_AI),
        AI_DACRATE_REG => {
            let next = value & mask;
            if device.ai.regs[reg] != next {
                device.ai.freq = device.vi.clock / 1u64.saturating_add(next as u64);
                ui::audio::init_game_audio(&mut device.ui, device.ai.freq);
            }
            device::memory::masked_write_32(&mut device.ai.regs[reg], value, mask);
        }
        _ => device::memory::masked_write_32(&mut device.ai.regs[reg], value, mask),
    }
}

pub fn dma_event(device: &mut device::Device) {
    if device.ai.last_read != 0 {
        let diff = device.ai.fifo[0].length.saturating_sub(device.ai.last_read);
        ui::audio::play_audio(
            device,
            (device.ai.fifo[0].address + diff) as usize,
            device.ai.last_read,
        );
        device.ai.last_read = 0;
    }
    fifo_pop(device);
}
