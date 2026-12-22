use crate::device;

pub const MEMPAK_SIZE: usize = 0x8000;
const MPK_PAGE_SIZE: usize = 256;

const PAGE_0: [u8; MPK_PAGE_SIZE] = {
    let mut p = [0u8; MPK_PAGE_SIZE];
    let mut i = 0;
    while i < 32 {
        p[i] = if i == 0 { 0x81 } else { i as u8 };
        i += 1;
    }
    const ID: [u8; 32] = [
        0xff, 0xff, 0xff, 0xff, 0x05, 0x1a, 0x5f, 0x13, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x01, 0xff, 0x66, 0x25,
        0x99, 0xcd,
    ];
    let mut k = 0;
    while k < 32 {
        p[32 + k] = ID[k];
        p[96 + k] = ID[k];
        p[128 + k] = ID[k];
        p[192 + k] = ID[k];
        k += 1;
    }
    p
};

fn format_mempak(device: &mut device::Device) {
    let buf = &mut device.ui.storage.saves.mempak.data;
    if buf.len() >= MEMPAK_SIZE * 4 {
        return;
    }
    buf.resize(MEMPAK_SIZE * 4, 0);
    for port in 0..4 {
        let offset = port * MEMPAK_SIZE;
        buf[offset..offset + MPK_PAGE_SIZE].copy_from_slice(&PAGE_0);
        // INODE page 1 header + entries (start page 5) + checksum 0x71.
        let start_page = 5;
        buf[offset + MPK_PAGE_SIZE..offset + MPK_PAGE_SIZE + 2 * start_page].fill(0);
        for i in (MPK_PAGE_SIZE + 2 * start_page..2 * MPK_PAGE_SIZE).step_by(2) {
            buf[offset + i] = 0x00;
            buf[offset + i + 1] = 0x03;
        }
        buf[offset + MPK_PAGE_SIZE + 1] = 0x71;
        // Page 2 mirrors page 1.
        buf.copy_within(
            offset + MPK_PAGE_SIZE..offset + 2 * MPK_PAGE_SIZE,
            offset + 2 * MPK_PAGE_SIZE,
        );
    }
}

pub fn read(device: &mut device::Device, channel: usize, address: u16, data: usize, size: usize) {
    let addr = address as usize;
    if data.saturating_add(size) > device::pif::PIF_RAM_SIZE {
        return;
    }
    if channel < 4 && addr.saturating_add(size) <= MEMPAK_SIZE {
        format_mempak(device);
        let offset = channel * MEMPAK_SIZE + addr;
        device.pif.ram[data..data + size]
            .copy_from_slice(&device.ui.storage.saves.mempak.data[offset..offset + size]);
    } else {
        device.pif.ram[data..data + size].fill(0);
    }
}

pub fn write(device: &mut device::Device, channel: usize, address: u16, data: usize, size: usize) {
    let addr = address as usize;
    if channel < 4
        && addr.saturating_add(size) <= MEMPAK_SIZE
        && data.saturating_add(size) <= device::pif::PIF_RAM_SIZE
    {
        format_mempak(device);
        let offset = channel * MEMPAK_SIZE + addr;
        device.ui.storage.saves.mempak.data[offset..offset + size]
            .copy_from_slice(&device.pif.ram[data..data + size]);
        device.ui.storage.saves.mempak.written = true;
    }
}
