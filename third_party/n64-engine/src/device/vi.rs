use crate::{device, ui};

const VI_STATUS_REG: usize = 0;
const VI_ORIGIN_REG: usize = 1;
const VI_CURRENT_REG: usize = 4;
const VI_V_SYNC_REG: usize = 6;
const VI_H_SYNC_REG: usize = 7;
pub const VI_REGS_COUNT: usize = 14;

#[derive(serde::Serialize, serde::Deserialize)]
pub struct Vi {
    pub regs: [u32; VI_REGS_COUNT],
    pub clock: u64,
    pub delay: u64,
    pub field: u32,
    pub count_per_scanline: u64,
    pub vi_counter: u64,
    pub last_origin: u32,
    pub internal_frame_counter: u64,
    pub frame_time: f64,
}

pub fn set_expected_refresh_rate(device: &mut device::Device) {
    let v_sync = device.vi.regs[VI_V_SYNC_REG].saturating_add(1) as f64;
    let h_sync = ((device.vi.regs[VI_H_SYNC_REG] & 0xFFF) + 1) as f64;
    if v_sync == 0.0 || h_sync == 0.0 || device.vi.clock == 0 {
        return;
    }
    let expected_refresh_rate = device.vi.clock as f64 / v_sync / h_sync * 2.0;
    if !expected_refresh_rate.is_finite() || expected_refresh_rate <= 0.0 {
        return;
    }
    device.vi.frame_time = 1.0 / expected_refresh_rate;
    let delay = (device.cpu.clock_rate as f64 / expected_refresh_rate) as u64;
    device.vi.delay = delay.max(1);
    device.vi.count_per_scanline =
        (device.vi.delay / (device.vi.regs[VI_V_SYNC_REG].saturating_add(1) as u64).max(1)).max(1);
}

fn set_vertical_interrupt(device: &mut device::Device) {
    if device.vi.delay != 0
        && device::events::get_event(device, device::events::EVENT_TYPE_VI).is_none()
    {
        device::events::create_event(device, device::events::EVENT_TYPE_VI, device.vi.delay);
    }
}

fn set_current_line(device: &mut device::Device) {
    let delay = device.vi.delay;
    let cps = device.vi.count_per_scanline;
    if let Some(next_vi) = device::events::get_event(device, device::events::EVENT_TYPE_VI)
        && cps != 0
    {
        let remaining = next_vi
            .count
            .saturating_sub(device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG]);
        let mut line = (delay.saturating_sub(remaining) / cps) as u32;
        let v_sync = device.vi.regs[VI_V_SYNC_REG];
        if v_sync != 0 && line >= v_sync {
            line -= v_sync;
        }
        device.vi.regs[VI_CURRENT_REG] = line;
    }
    device.vi.regs[VI_CURRENT_REG] = (device.vi.regs[VI_CURRENT_REG] & !1) | device.vi.field;
    ui::video::set_register(
        &mut device.ui,
        VI_CURRENT_REG as u32,
        device.vi.regs[VI_CURRENT_REG],
    );
}

pub fn read_regs(
    device: &mut device::Device,
    address: u64,
    _access_size: device::memory::AccessSize,
) -> u32 {
    let reg = ((address & 0xFFFF) >> 2) as usize;
    if reg == VI_CURRENT_REG {
        set_current_line(device);
    }
    device::cop0::add_cycles(device, 20);
    device.vi.regs.get(reg).copied().unwrap_or(0)
}

pub fn write_regs(device: &mut device::Device, address: u64, value: u32, mask: u32) {
    let reg = ((address & 0xFFFF) >> 2) as usize;
    if reg >= VI_REGS_COUNT {
        return;
    }
    match reg {
        VI_CURRENT_REG => device::mi::clear_rcp_interrupt(device, device::mi::MI_INTR_VI),
        VI_V_SYNC_REG => {
            if device.vi.regs[reg] != value & mask {
                device::memory::masked_write_32(&mut device.vi.regs[reg], value, mask);
                set_expected_refresh_rate(device);
                set_vertical_interrupt(device);
            }
        }
        VI_H_SYNC_REG => {
            if device.vi.regs[reg] != value & mask {
                device::memory::masked_write_32(&mut device.vi.regs[reg], value, mask);
                set_expected_refresh_rate(device);
            }
        }
        VI_ORIGIN_REG => {
            device::memory::masked_write_32(&mut device.vi.regs[reg], value, mask);
            if device.vi.regs[reg] != device.vi.last_origin {
                device.vi.last_origin = device.vi.regs[reg];
                device.vi.internal_frame_counter += 1;
            }
        }
        _ => device::memory::masked_write_32(&mut device.vi.regs[reg], value, mask),
    }
    ui::video::set_register(&mut device.ui, reg as u32, device.vi.regs[reg]);
}

pub fn vertical_interrupt_event(device: &mut device::Device) {
    device.vi.vi_counter += 1;
    // Toggle VI field when interlaced.
    device.vi.field ^= (device.vi.regs[VI_STATUS_REG] >> 6) & 1;
    device::mi::set_rcp_interrupt(device, device::mi::MI_INTR_VI);
    device::events::create_event_at(
        device,
        device::events::EVENT_TYPE_VI,
        device.cpu.next_event_count.saturating_add(device.vi.delay),
    );
}

pub fn init(device: &mut device::Device) {
    device.vi.clock = if device.cart.pal {
        49_656_530
    } else {
        48_681_812
    };
}
