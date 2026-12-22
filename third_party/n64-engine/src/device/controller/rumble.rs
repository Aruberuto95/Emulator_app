use crate::device;

pub fn read(device: &mut device::Device, _channel: usize, address: u16, data: usize, size: usize) {
    let value = if (0x8000..0x9000).contains(&address) {
        0x80
    } else {
        0x00
    };
    if let Some(dst) = device.pif.ram.get_mut(data..data + size) {
        dst.fill(value);
    }
}

pub fn write(device: &mut device::Device, channel: usize, address: u16, data: usize, size: usize) {
    if address == 0xC000
        && size != 0
        && let Some(&rumble) = device.pif.ram.get(data + size - 1)
    {
        device::ui::input::set_rumble(&device.ui, channel, rumble);
    }
}
