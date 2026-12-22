use crate::device;

pub const EVENT_TYPE_NONE: usize = 0;
pub const EVENT_TYPE_AI: usize = 1;
pub const EVENT_TYPE_SI: usize = 2;
pub const EVENT_TYPE_VI: usize = 3;
pub const EVENT_TYPE_PI: usize = 4;
pub const EVENT_TYPE_DP: usize = 5;
pub const EVENT_TYPE_SP: usize = 6;
pub const EVENT_TYPE_INT: usize = 7;
pub const EVENT_TYPE_SPDMA: usize = 8;
pub const EVENT_TYPE_COMPARE: usize = 9;
pub const EVENT_TYPE_COUNT: usize = 10;

#[derive(PartialEq, Copy, Clone, serde::Serialize, serde::Deserialize)]
pub struct Event {
    pub enabled: bool,
    pub count: u64,
}

pub fn create_event(device: &mut device::Device, name: usize, when: u64) {
    let count = device.cpu.cop0.regs[device::cop0::COP0_COUNT_REG];
    device.cpu.events[name] = Event {
        enabled: true,
        count: count.saturating_add(when),
    };
    set_next_event(device);
}

pub fn create_event_at(device: &mut device::Device, name: usize, when: u64) {
    device.cpu.events[name] = Event {
        enabled: true,
        count: when,
    };
    set_next_event(device);
}

pub fn get_event(device: &device::Device, name: usize) -> Option<&Event> {
    let ev = &device.cpu.events[name];
    ev.enabled.then_some(ev)
}

pub fn remove_event(device: &mut device::Device, name: usize) {
    if device.cpu.events[name].enabled {
        device.cpu.events[name].enabled = false;
        set_next_event(device);
    }
}

fn get_event_handler(name: usize) -> fn(&mut device::Device) {
    match name {
        EVENT_TYPE_AI => device::ai::dma_event,
        EVENT_TYPE_SI => device::si::dma_event,
        EVENT_TYPE_VI => device::vi::vertical_interrupt_event,
        EVENT_TYPE_PI => device::pi::dma_event,
        EVENT_TYPE_DP => device::rdp::rdp_interrupt_event,
        EVENT_TYPE_SP => device::rsp_interface::rsp_event,
        EVENT_TYPE_INT => device::exceptions::interrupt_exception,
        EVENT_TYPE_SPDMA => device::rsp_interface::fifo_pop,
        EVENT_TYPE_COMPARE => device::cop0::compare_event,
        _ => dummy_event,
    }
}

pub fn trigger_event(device: &mut device::Device) {
    let name = device.cpu.next_event;
    if name >= EVENT_TYPE_COUNT || !device.cpu.events[name].enabled {
        set_next_event(device);
        return;
    }
    device.cpu.events[name].enabled = false;
    let handler = get_event_handler(name);
    device.cpu.cop0.is_event = true;
    handler(device);
    device.cpu.cop0.is_event = false;
    set_next_event(device);
}

fn set_next_event(device: &mut device::Device) {
    let mut next_count = u64::MAX;
    let mut next_name = EVENT_TYPE_NONE;
    for (pos, ev) in device.cpu.events.iter().enumerate() {
        if ev.enabled && ev.count < next_count {
            next_count = ev.count;
            next_name = pos;
        }
    }
    device.cpu.next_event_count = next_count;
    device.cpu.next_event = next_name;
}

pub fn translate_events(device: &mut device::Device, old_count: u64, new_count: u64) {
    for ev in device.cpu.events.iter_mut() {
        if ev.enabled {
            ev.count = ev.count.saturating_sub(old_count).saturating_add(new_count);
        }
    }
    set_next_event(device);
}

pub fn dummy_event(_device: &mut device::Device) {}
