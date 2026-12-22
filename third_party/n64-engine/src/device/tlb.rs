use crate::device;

const LUT_VALID: u32 = 1 << 31;
const LUT_CACHED: u32 = 1 << 30;
const LUT_PHYS_MASK: u32 = 0x1FFF_F000;
const LUT_LEN: usize = 0x100000;

/// Packed 32-bit TLB lookup entry (8 MiB total for R+W instead of 32 MiB).
#[derive(Copy, Clone, Default)]
pub struct TlbLut(pub u32);

impl TlbLut {
    #[inline]
    fn encode(phys: u64, cached: bool) -> Self {
        Self(LUT_VALID | if cached { LUT_CACHED } else { 0 } | (phys as u32 & LUT_PHYS_MASK))
    }
    #[inline]
    pub fn is_valid(self) -> bool {
        self.0 & LUT_VALID != 0
    }
    #[inline]
    pub fn is_cached(self) -> bool {
        self.0 & LUT_CACHED != 0
    }
    #[inline]
    pub fn phys_base(self) -> u64 {
        (self.0 & LUT_PHYS_MASK) as u64
    }
}

#[derive(Copy, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct TlbEntry {
    pub mask: u64,
    pub vpn2: u64,
    pub region: u8,
    pub g: u8,
    pub asid: u8,
    pub pfn_even: u64,
    pub c_even: u8,
    pub d_even: u8,
    pub v_even: u8,
    pub pfn_odd: u64,
    pub c_odd: u8,
    pub d_odd: u8,
    pub v_odd: u8,
    pub start_even: u64,
    pub end_even: u64,
    pub phys_even: u64,
    pub start_odd: u64,
    pub end_odd: u64,
    pub phys_odd: u64,
}

pub fn read(device: &mut device::Device, index: u64) {
    if index > 31 {
        return;
    }
    let e = &device.cpu.cop0.tlb_entries[index as usize];
    let regs = &mut device.cpu.cop0.regs;
    regs[device::cop0::COP0_PAGEMASK_REG] = e.mask << 13;
    regs[device::cop0::COP0_ENTRYHI_REG] =
        ((e.region as u64) << 62) | (e.vpn2 << 13) | e.asid as u64;
    regs[device::cop0::COP0_ENTRYLO0_REG] =
        (e.pfn_even << 6) | ((e.c_even as u64) << 3) | ((e.d_even as u64) << 2)
            | ((e.v_even as u64) << 1) | e.g as u64;
    regs[device::cop0::COP0_ENTRYLO1_REG] =
        (e.pfn_odd << 6) | ((e.c_odd as u64) << 3) | ((e.d_odd as u64) << 2)
            | ((e.v_odd as u64) << 1) | e.g as u64;
}

pub fn write(device: &mut device::Device, index: u64) {
    if index > 31 {
        return;
    }
    tlb_unmap(device, index as usize);
    let regs = &device.cpu.cop0.regs;
    let lo0 = regs[device::cop0::COP0_ENTRYLO0_REG];
    let lo1 = regs[device::cop0::COP0_ENTRYLO1_REG];
    let hi = regs[device::cop0::COP0_ENTRYHI_REG];
    let mut mask = (regs[device::cop0::COP0_PAGEMASK_REG] >> 13) & 0xFFF;
    mask &= 0b1010_1010_1010;
    mask |= mask >> 1;
    let vpn2 = ((hi >> 13) & 0x7FF_FFFF) & !mask;
    let start_even = (vpn2 << 13) & 0xFFFF_FFFF;
    let page_span = (mask << 12) + 0xFFF;
    let end_even = start_even.saturating_add(page_span).min(0xFFFF_FFFF);
    let start_odd = end_even.saturating_add(1).min(0xFFFF_FFFF);
    let end_odd = start_odd.saturating_add(page_span).min(0xFFFF_FFFF);

    let e = &mut device.cpu.cop0.tlb_entries[index as usize];
    e.g = (lo0 & lo1 & 1) as u8;
    e.pfn_even = (lo0 >> 6) & 0xF_FFFF;
    e.pfn_odd = (lo1 >> 6) & 0xF_FFFF;
    e.c_even = ((lo0 >> 3) & 7) as u8;
    e.c_odd = ((lo1 >> 3) & 7) as u8;
    e.d_even = ((lo0 >> 2) & 1) as u8;
    e.d_odd = ((lo1 >> 2) & 1) as u8;
    e.v_even = ((lo0 >> 1) & 1) as u8;
    e.v_odd = ((lo1 >> 1) & 1) as u8;
    e.asid = hi as u8;
    e.mask = mask;
    e.vpn2 = vpn2;
    e.region = (hi >> 62) as u8;
    e.start_even = start_even;
    e.end_even = end_even;
    e.phys_even = e.pfn_even << 12;
    e.start_odd = start_odd;
    e.end_odd = end_odd;
    e.phys_odd = e.pfn_odd << 12;

    tlb_map(device, index as usize);
}

pub fn probe(device: &mut device::Device) {
    let hi = device.cpu.cop0.regs[device::cop0::COP0_ENTRYHI_REG];
    let hi_vpn2 = (hi >> 13) & 0x7FF_FFFF;
    let hi_region = (hi >> 62) as u8;
    let hi_asid = hi as u8;
    let mut result = 0x8000_0000;
    for (pos, e) in device.cpu.cop0.tlb_entries.iter().enumerate() {
        if (e.vpn2 & !e.mask) != (hi_vpn2 & !e.mask) {
            continue;
        }
        if e.region != hi_region || (e.g == 0 && e.asid != hi_asid) {
            continue;
        }
        result = pos as u64;
        break;
    }
    device.cpu.cop0.regs[device::cop0::COP0_INDEX_REG] = result;
}

fn unmap_half(lut_r: &mut [TlbLut; LUT_LEN], lut_w: &mut [TlbLut; LUT_LEN], start: u64, end: u64, v: u8, d: u8) {
    if v == 0 || start >= end || end > 0xFFFF_FFFF {
        return;
    }
    let first = (start >> 12) as usize;
    let last = ((end >> 12) as usize).min(LUT_LEN - 1);
    for page in first..=last {
        if !(0x80000..=0xBFFFF).contains(&page) {
            lut_r[page] = TlbLut(0);
            if d != 0 {
                lut_w[page] = TlbLut(0);
            }
        }
    }
}

fn map_half(
    lut_r: &mut [TlbLut; LUT_LEN],
    lut_w: &mut [TlbLut; LUT_LEN],
    start: u64,
    end: u64,
    phys: u64,
    v: u8,
    d: u8,
    c: u8,
) {
    if v == 0 || start >= end || phys >= 0x2000_0000 || (0x8000_0000..0xC000_0000).contains(&start) {
        return;
    }
    let cached = c != 2;
    let first = (start >> 12) as usize;
    let last = ((end >> 12) as usize).min(LUT_LEN - 1);
    for (step, page) in (first..=last).enumerate() {
        if (0x80000..=0xBFFFF).contains(&page) {
            continue;
        }
        let target = phys.wrapping_add((step as u64) << 12);
        if target >= 0x2000_0000 {
            break;
        }
        let entry = TlbLut::encode(target, cached);
        lut_r[page] = entry;
        if d != 0 {
            lut_w[page] = entry;
        }
    }
}

fn tlb_unmap(device: &mut device::Device, index: usize) {
    let e = device.cpu.cop0.tlb_entries[index];
    let cop0 = &mut device.cpu.cop0;
    unmap_half(&mut cop0.tlb_lut_r, &mut cop0.tlb_lut_w, e.start_even, e.end_even, e.v_even, e.d_even);
    unmap_half(&mut cop0.tlb_lut_r, &mut cop0.tlb_lut_w, e.start_odd, e.end_odd, e.v_odd, e.d_odd);
}

fn tlb_map(device: &mut device::Device, index: usize) {
    let current_asid = device.cpu.cop0.regs[device::cop0::COP0_ENTRYHI_REG] as u8;
    let e = device.cpu.cop0.tlb_entries[index];
    if e.g == 0 && e.asid != current_asid {
        return;
    }
    let cop0 = &mut device.cpu.cop0;
    map_half(&mut cop0.tlb_lut_r, &mut cop0.tlb_lut_w, e.start_even, e.end_even, e.phys_even, e.v_even, e.d_even, e.c_even);
    map_half(&mut cop0.tlb_lut_r, &mut cop0.tlb_lut_w, e.start_odd, e.end_odd, e.phys_odd, e.v_odd, e.d_odd, e.c_odd);
}

/// Swap ASID-scoped LUT entries when EntryHi.ASID changes without flushing global pages.
pub fn on_asid_change(device: &mut device::Device, old_asid: u8, new_asid: u8) {
    if old_asid == new_asid {
        return;
    }
    for i in 0..32 {
        let e = device.cpu.cop0.tlb_entries[i];
        if e.g == 0 && e.asid == old_asid {
            tlb_unmap(device, i);
        }
    }
    for i in 0..32 {
        let e = device.cpu.cop0.tlb_entries[i];
        if e.g == 0 && e.asid == new_asid {
            let cop0 = &mut device.cpu.cop0;
            map_half(&mut cop0.tlb_lut_r, &mut cop0.tlb_lut_w, e.start_even, e.end_even, e.phys_even, e.v_even, e.d_even, e.c_even);
            map_half(&mut cop0.tlb_lut_r, &mut cop0.tlb_lut_w, e.start_odd, e.end_odd, e.phys_odd, e.v_odd, e.d_odd, e.c_odd);
        }
    }
}

pub fn rebuild_luts(device: &mut device::Device) {
    device.cpu.cop0.tlb_lut_r.fill(TlbLut(0));
    device.cpu.cop0.tlb_lut_w.fill(TlbLut(0));
    for i in 0..32 {
        tlb_map(device, i);
    }
}

#[inline]
pub fn get_physical_address(
    device: &mut device::Device,
    address: u64,
    access_type: device::memory::AccessType,
) -> (u64, bool, bool) {
    let page = ((address as u32) >> 12) as usize;
    let entry = if access_type == device::memory::AccessType::Write {
        device.cpu.cop0.tlb_lut_w[page]
    } else {
        device.cpu.cop0.tlb_lut_r[page]
    };
    if entry.is_valid() {
        return (entry.phys_base() | (address & 0xFFF), entry.is_cached(), false);
    }
    device::exceptions::tlb_miss_exception(device, address, access_type);
    (0, false, true)
}
