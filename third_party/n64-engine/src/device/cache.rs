use crate::{device, savestates};

#[derive(Copy, Clone, serde::Serialize, serde::Deserialize)]
pub struct ICache {
    pub valid: bool,
    pub tag: u32,
    pub index: u16,
    pub words: [u32; 8],
    #[serde(skip, default = "savestates::default_instructions")]
    pub instruction: [fn(&mut device::Device, u32); 8],
}

impl Default for ICache {
    fn default() -> Self {
        Self {
            valid: false,
            tag: 0,
            index: 0,
            words: [0; 8],
            instruction: [device::cop0::reserved; 8],
        }
    }
}

#[derive(Copy, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct DCache {
    pub valid: bool,
    pub dirty: bool,
    pub tag: u32,
    pub index: u16,
    pub words: [u32; 4],
}

#[inline]
pub fn icache_hit(device: &device::Device, line_index: usize, phys_address: u64) -> bool {
    let line = &device.memory.icache[line_index];
    line.valid && (line.tag & 0x1FFF_FFFC) == (phys_address & !0xFFF) as u32
}

pub fn icache_writeback(device: &mut device::Device, line_index: usize) {
    device::cop0::add_cycles(device, device::rdram::rdram_calculate_cycles(32));
    let line = device.memory.icache[line_index];
    let cache_address = ((line.tag | line.index as u32) & 0x1FFF_FFFC) as u64;
    let map_idx = ((cache_address >> 16) as usize) & 0x1FFF;
    let writer = device.memory.memory_map_write[map_idx];
    for (i, &word) in line.words.iter().enumerate() {
        writer(device, cache_address | (i as u64 * 4), word, 0xFFFF_FFFF);
    }
}

pub fn icache_fill(device: &mut device::Device, line_index: usize, phys_address: u64) {
    device::cop0::add_cycles(device, 8);
    let tag = (phys_address & !0xFFF) as u32;
    let index = device.memory.icache[line_index].index;
    let cache_address = ((tag | index as u32) & 0x1FFF_FFFC) as u64;
    let map_idx = ((cache_address >> 16) as usize) & 0x1FFF;
    let reader = device.memory.memory_map_read[map_idx];
    let mut words = [0u32; 8];
    let mut instrs = [device::cop0::reserved as fn(&mut device::Device, u32); 8];
    for i in 0..8 {
        let word = reader(
            device,
            cache_address | (i as u64 * 4),
            device::memory::AccessSize::Icache,
        );
        words[i] = word;
        instrs[i] = device::cpu::decode_opcode(device, word);
    }
    let line = &mut device.memory.icache[line_index];
    line.valid = true;
    line.tag = tag;
    line.words = words;
    line.instruction = instrs;
}

#[inline]
pub fn dcache_hit(device: &device::Device, line_index: usize, phys_address: u64) -> bool {
    let line = &device.memory.dcache[line_index];
    line.valid && (line.tag & 0x1FFF_FFFC) == (phys_address & !0xFFF) as u32
}

pub fn dcache_writeback(device: &mut device::Device, line_index: usize) {
    device::cop0::add_cycles(device, device::rdram::rdram_calculate_cycles(16));
    let line = &mut device.memory.dcache[line_index];
    line.dirty = false;
    let cache_address = ((line.tag | line.index as u32) & 0x1FFF_FFFC) as u64;
    let words = line.words;
    let map_idx = ((cache_address >> 16) as usize) & 0x1FFF;
    let writer = device.memory.memory_map_write[map_idx];
    for (i, &word) in words.iter().enumerate() {
        writer(device, cache_address | (i as u64 * 4), word, 0xFFFF_FFFF);
    }
}

fn dcache_fill(device: &mut device::Device, line_index: usize, phys_address: u64) {
    device::cop0::add_cycles(device, 7);
    let tag = (phys_address & !0xFFF) as u32;
    let index = device.memory.dcache[line_index].index;
    let cache_address = ((tag | index as u32) & 0x1FFF_FFFC) as u64;
    let map_idx = ((cache_address >> 16) as usize) & 0x1FFF;
    let reader = device.memory.memory_map_read[map_idx];
    let mut words = [0u32; 4];
    for i in 0..4 {
        words[i] = reader(
            device,
            cache_address | (i as u64 * 4),
            device::memory::AccessSize::Dcache,
        );
    }
    let line = &mut device.memory.dcache[line_index];
    line.valid = true;
    line.dirty = false;
    line.tag = tag;
    line.words = words;
}

#[inline]
pub fn dcache_read(device: &mut device::Device, phys_address: u64) -> u32 {
    let line_index = ((phys_address >> 4) & 0x1FF) as usize;
    if !dcache_hit(device, line_index, phys_address) {
        if device.memory.dcache[line_index].valid && device.memory.dcache[line_index].dirty {
            dcache_writeback(device, line_index);
        }
        dcache_fill(device, line_index, phys_address);
    } else {
        device::cop0::add_cycles(device, 1);
    }
    device.memory.dcache[line_index].words[((phys_address >> 2) & 3) as usize]
}

#[inline]
pub fn dcache_write(device: &mut device::Device, phys_address: u64, value: u32, mask: u32) {
    let line_index = ((phys_address >> 4) & 0x1FF) as usize;
    if !dcache_hit(device, line_index, phys_address) {
        if device.memory.dcache[line_index].valid && device.memory.dcache[line_index].dirty {
            dcache_writeback(device, line_index);
        }
        dcache_fill(device, line_index, phys_address);
    } else {
        device::cop0::add_cycles(device, 1);
    }
    let line = &mut device.memory.dcache[line_index];
    device::memory::masked_write_32(
        &mut line.words[((phys_address >> 2) & 3) as usize],
        value,
        mask,
    );
    line.dirty = true;
}

pub fn init(device: &mut device::Device) {
    for (pos, i) in device.memory.icache.iter_mut().enumerate() {
        i.index = (pos << 5) as u16 & 0xFE0;
    }
    for (pos, i) in device.memory.dcache.iter_mut().enumerate() {
        i.index = (pos << 4) as u16 & 0xFF0;
    }
}
