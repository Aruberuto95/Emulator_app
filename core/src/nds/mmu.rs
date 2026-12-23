// core/src/nds/mmu.rs

use crate::ffi::ButtonState;
use crate::nds::apu::{NdsApu, NdsChannel, NDS_CYCLES_PER_SEC};
use crate::nds::backup::NdsBackup;
use crate::nds::cpu::Cp15Registers;
use crate::nds::gx::GxDecoder;
use crate::nds::spi::SpiController;
use crate::snapshot::{snap_bytes, Snap, Visitor};

pub const IO_BYTES: usize = 8 * 1024;
pub const SHARED_WRAM_BYTES: usize = 32 * 1024;
const MAIN_RAM_BYTES: usize = 4 * 1024 * 1024;
const ARM7_WRAM_BYTES: usize = 64 * 1024;
const ITCM_BYTES: usize = 32 * 1024;
const DTCM_BYTES: usize = 16 * 1024;
const IF_ARM7_SPI: u32 = 1 << 23;
const VRAM_SLOTS: usize = 41; // 656 KB / 16 KB

/// Flat 16 KB-granular read view of a mapped VRAM window (resolved once per scanline).
pub struct VramSlotView<'a> {
    slots: [&'a [u8]; VRAM_SLOTS],
}

impl<'a> VramSlotView<'a> {
    #[inline(always)]
    pub fn read(&self, offset: usize) -> u8 {
        self.slots
            .get(offset >> 14)
            .and_then(|s| s.get(offset & 0x3FFF))
            .copied()
            .unwrap_or(0)
    }

    /// Read a little-endian `u16` with a single bounds check when contained in one 16 KB slot.
    #[inline(always)]
    pub fn read_u16(&self, offset: usize) -> u16 {
        if let Some(s) = self.row_slice(offset, 2) {
            return u16::from_le_bytes([s[0], s[1]]);
        }
        u16::from_le_bytes([self.read(offset), self.read(offset.wrapping_add(1))])
    }

    /// Read a little-endian `u32` with a single bounds check when contained in one 16 KB slot.
    #[inline(always)]
    pub fn read_u32(&self, offset: usize) -> u32 {
        if let Some(s) = self.row_slice(offset, 4) {
            return u32::from_le_bytes([s[0], s[1], s[2], s[3]]);
        }
        u32::from_le_bytes([
            self.read(offset),
            self.read(offset.wrapping_add(1)),
            self.read(offset.wrapping_add(2)),
            self.read(offset.wrapping_add(3)),
        ])
    }

    /// Borrow an 8-byte slice when contained in one mapped 16 KB slot.
    #[inline(always)]
    pub fn row8(&self, offset: usize) -> Option<&'a [u8]> {
        self.row_slice(offset, 8)
    }

    /// Borrow a contiguous slice of `len` bytes when contained in one mapped 16 KB slot.
    #[inline(always)]
    pub fn row_slice(&self, offset: usize, len: usize) -> Option<&'a [u8]> {
        let slot = self.slots.get(offset >> 14)?;
        let inner = offset & 0x3FFF;
        let end = inner.checked_add(len)?;
        slot.get(inner..end)
    }

    #[inline]
    fn fill_bank(&mut self, start_slot: usize, data: &'a [u8]) {
        for (i, chunk) in data.chunks_exact(0x4000).enumerate() {
            if let Some(slot) = self.slots.get_mut(start_slot + i) {
                *slot = chunk;
            }
        }
    }
}

/// Fixed-capacity 16-word directional IPC FIFO ring buffer (O(1) push/pop, zero heap alloc).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct IpcFifo {
    buf: [u32; 16],
    head: u8,
    len: u8,
}

impl IpcFifo {
    #[inline(always)]
    pub const fn new() -> Self {
        Self { buf: [0; 16], head: 0, len: 0 }
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.len as usize
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline(always)]
    pub fn clear(&mut self) {
        self.head = 0;
        self.len = 0;
    }

    #[inline(always)]
    pub fn push(&mut self, val: u32) {
        if self.len < 16 {
            let idx = (self.head.wrapping_add(self.len)) & 0xF;
            self.buf[idx as usize] = val;
            self.len += 1;
        }
    }

    #[inline(always)]
    pub fn pop(&mut self) -> Option<u32> {
        if self.len == 0 {
            return None;
        }
        let val = self.buf[self.head as usize];
        self.head = (self.head + 1) & 0xF;
        self.len -= 1;
        Some(val)
    }

    pub fn from_slice(items: &[u32]) -> Self {
        let mut fifo = Self::new();
        for &v in items.iter().take(16) {
            fifo.push(v);
        }
        fifo
    }

    pub fn to_vec(&self) -> Vec<u32> {
        let mut out = Vec::with_capacity(self.len as usize);
        for i in 0..self.len {
            out.push(self.buf[((self.head + i) & 0xF) as usize]);
        }
        out
    }
}

impl Snap for IpcFifo {
    fn snap(&mut self, v: &mut dyn Visitor) {
        // Wire-compatible with `snap_capped_vec(v, ..., 16)`.
        let mut n = self.len as usize;
        n.snap(v);
        if v.loading() {
            if n > 16 {
                v.fail("vector length over cap");
                return;
            }
            self.head = 0;
            self.len = n as u8;
            for i in 0..n {
                self.buf[i].snap(v);
            }
        } else {
            for i in 0..n {
                let mut elem = self.buf[(self.head as usize + i) & 0xF];
                elem.snap(v);
            }
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct IpcState {
    pub arm9_to_arm7_sync: u8,
    pub arm7_to_arm9_sync: u8,
    pub arm9_sync_irq_enable: bool,
    pub arm7_sync_irq_enable: bool,
    /// Fixed 16-word directional ring buffers (O(1) push/pop).
    pub fifo_9to7: IpcFifo,
    pub fifo_7to9: IpcFifo,
    pub fifo_control_arm9: u16,
    pub fifo_control_arm7: u16,
}

impl IpcState {
    pub fn new() -> Self {
        Self::default()
    }
}

/// Maximum number of 4 KiB dirty-tracking chunks in a single VRAM bank (128 KiB / 4 KiB).
pub const VRAM_BANK_CHUNKS: usize = 32;

#[derive(Clone, Debug)]
pub struct VramBank {
    pub data: Vec<u8>,
    pub control: u8,
    /// Monotonic write version used by `TexSnapshot` to skip unchanged banks.
    pub version: u64,
    /// Per-4 KiB chunk write versions (non-serialized; savestate v5 compatible).
    pub chunk_versions: [u32; VRAM_BANK_CHUNKS],
}

impl VramBank {
    /// Bump bank and touched 4 KiB chunk version for a single-byte write at `offset`.
    #[inline(always)]
    pub fn bump_version_at(&mut self, offset: usize) {
        self.version = self.version.wrapping_add(1);
        let c = (offset >> 12).min(VRAM_BANK_CHUNKS - 1);
        self.chunk_versions[c] = self.chunk_versions[c].wrapping_add(1);
    }

    /// Bump bank and touched 4 KiB chunk versions for a contiguous write `[offset, offset + len)`.
    #[inline(always)]
    pub fn bump_version_range(&mut self, offset: usize, len: usize) {
        if len == 0 {
            return;
        }
        self.version = self.version.wrapping_add(1);
        let first = (offset >> 12).min(VRAM_BANK_CHUNKS - 1);
        let last = (offset.saturating_add(len - 1) >> 12).min(VRAM_BANK_CHUNKS - 1);
        for c in first..=last {
            self.chunk_versions[c] = self.chunk_versions[c].wrapping_add(1);
        }
    }

    /// Bump bank version and every chunk version (used on snapshot load).
    #[inline]
    pub fn bump_all_chunks(&mut self) {
        self.version = self.version.wrapping_add(1);
        let chunks = ((self.data.len() + 0xFFF) >> 12).min(VRAM_BANK_CHUNKS);
        for c in 0..chunks {
            self.chunk_versions[c] = self.chunk_versions[c].wrapping_add(1);
        }
    }

    #[inline]
    pub fn arm7_window_slot(&self, offset: u32) -> Option<usize> {
        if self.control & 0x80 == 0 || self.control & 0x07 != 2 {
            return None;
        }
        let base = u32::from((self.control >> 3) & 1) * 0x20000;
        let rel = offset.wrapping_sub(base);
        if (rel as usize) < self.data.len() && rel < 0x20000 {
            Some(rel as usize)
        } else {
            None
        }
    }
}

/// LCDC linear bank layout: `(byte_offset, size)`.
const LCDC_BANKS: [(usize, usize); 9] = [
    (0, 128 * 1024),
    (128 * 1024, 128 * 1024),
    (256 * 1024, 128 * 1024),
    (384 * 1024, 128 * 1024),
    (512 * 1024, 64 * 1024),
    (576 * 1024, 16 * 1024),
    (592 * 1024, 16 * 1024),
    (608 * 1024, 32 * 1024),
    (640 * 1024, 16 * 1024),
];

const UNMAPPED_VRAM_SLOT: (u8, u8) = (0xFF, 0);

#[derive(Clone, Debug)]
pub struct VramManager {
    pub banks: [VramBank; 9],
    /// Flat 16 KB-granular `(bank_idx, bank_slot_offset)` LUTs (rebuilt on VRAMCNT writes).
    lcdc_lut: [(u8, u8); VRAM_SLOTS],
    bg_a_lut: [(u8, u8); VRAM_SLOTS],
    obj_a_lut: [(u8, u8); VRAM_SLOTS],
    bg_b_lut: [(u8, u8); VRAM_SLOTS],
    obj_b_lut: [(u8, u8); VRAM_SLOTS],
    /// Control-register snapshot so direct test mutations to `banks[i].control` stay coherent.
    lut_control_sig: [u8; 9],
}

impl Default for VramManager {
    fn default() -> Self {
        Self::new()
    }
}

impl VramManager {
    pub fn new() -> Self {
        let mut mgr = Self {
            banks: LCDC_BANKS.map(|(_, size)| VramBank {
                data: vec![0; size],
                control: 0,
                version: 1,
                chunk_versions: [1; VRAM_BANK_CHUNKS],
            }),
            lcdc_lut: [UNMAPPED_VRAM_SLOT; VRAM_SLOTS],
            bg_a_lut: [UNMAPPED_VRAM_SLOT; VRAM_SLOTS],
            obj_a_lut: [UNMAPPED_VRAM_SLOT; VRAM_SLOTS],
            bg_b_lut: [UNMAPPED_VRAM_SLOT; VRAM_SLOTS],
            obj_b_lut: [UNMAPPED_VRAM_SLOT; VRAM_SLOTS],
            lut_control_sig: [0; 9],
        };
        mgr.rebuild_luts();
        mgr
    }

    #[inline(always)]
    fn fill_lut(lut: &mut [(u8, u8); VRAM_SLOTS], start_slot: usize, bank_idx: usize, byte_len: usize) {
        let n_slots = byte_len >> 14;
        for s in 0..n_slots {
            if let Some(entry) = lut.get_mut(start_slot + s) {
                *entry = (bank_idx as u8, s as u8);
            }
        }
    }

    /// Rebuild O(1) VRAM window lookup tables from the 9 bank control registers.
    pub fn rebuild_luts(&mut self) {
        self.lcdc_lut = [UNMAPPED_VRAM_SLOT; VRAM_SLOTS];
        self.bg_a_lut = [UNMAPPED_VRAM_SLOT; VRAM_SLOTS];
        self.obj_a_lut = [UNMAPPED_VRAM_SLOT; VRAM_SLOTS];
        self.bg_b_lut = [UNMAPPED_VRAM_SLOT; VRAM_SLOTS];
        self.obj_b_lut = [UNMAPPED_VRAM_SLOT; VRAM_SLOTS];
        for i in 0..9 {
            self.lut_control_sig[i] = self.banks[i].control;
        }

        for (i, &(start, size)) in LCDC_BANKS.iter().enumerate() {
            if (self.banks[i].control & 0x87) == 0x80 {
                Self::fill_lut(&mut self.lcdc_lut, start >> 14, i, size);
            }
        }

        // BG A (target 1) & OBJ A (target 2): reverse order so lower banks win overlaps.
        for (lut, target) in [(&mut self.bg_a_lut, 1u8), (&mut self.obj_a_lut, 2u8)] {
            for i in (5..7).rev() {
                let b = &self.banks[i];
                if b.control & 0x87 == 0x80 | target {
                    let ofs = usize::from((b.control >> 3) & 3);
                    Self::fill_lut(lut, (ofs & 1) + (ofs >> 1) * 4, i, b.data.len());
                }
            }
            if self.banks[4].control & 0x87 == 0x80 | target {
                Self::fill_lut(lut, 0, 4, self.banks[4].data.len());
            }
            let limit = if target == 1 { 4 } else { 2 };
            for i in (0..limit).rev() {
                let b = &self.banks[i];
                if b.control & 0x87 == 0x80 | target {
                    let base_slot = usize::from((b.control >> 3) & 3) * 8;
                    Self::fill_lut(lut, base_slot, i, b.data.len());
                }
            }
        }

        if self.banks[8].control & 0x87 == 0x81 {
            Self::fill_lut(&mut self.bg_b_lut, 2, 8, self.banks[8].data.len());
        }
        if self.banks[7].control & 0x87 == 0x81 {
            Self::fill_lut(&mut self.bg_b_lut, 0, 7, self.banks[7].data.len());
        }
        if self.banks[2].control & 0x87 == 0x84 {
            Self::fill_lut(&mut self.bg_b_lut, 0, 2, self.banks[2].data.len());
        }

        if self.banks[8].control & 0x87 == 0x82 {
            Self::fill_lut(&mut self.obj_b_lut, 0, 8, self.banks[8].data.len());
        }
        if self.banks[3].control & 0x87 == 0x84 {
            Self::fill_lut(&mut self.obj_b_lut, 0, 3, self.banks[3].data.len());
        }
    }

    #[inline(always)]
    fn luts_fresh(&self) -> bool {
        self.lut_control_sig[0] == self.banks[0].control
            && self.lut_control_sig[1] == self.banks[1].control
            && self.lut_control_sig[2] == self.banks[2].control
            && self.lut_control_sig[3] == self.banks[3].control
            && self.lut_control_sig[4] == self.banks[4].control
            && self.lut_control_sig[5] == self.banks[5].control
            && self.lut_control_sig[6] == self.banks[6].control
            && self.lut_control_sig[7] == self.banks[7].control
            && self.lut_control_sig[8] == self.banks[8].control
    }

    #[inline(always)]
    fn lookup_lut(lut: &[(u8, u8); VRAM_SLOTS], offset: u32) -> Option<(usize, usize)> {
        let slot = (offset as usize) >> 14;
        let &(bank_idx, bank_slot) = lut.get(slot)?;
        if bank_idx == 0xFF {
            return None;
        }
        Some((bank_idx as usize, (usize::from(bank_slot) << 14) | ((offset as usize) & 0x3FFF)))
    }

    #[inline(always)]
    fn lcdc_slot(&self, offset: u32) -> Option<(usize, usize)> {
        if self.luts_fresh() {
            return Self::lookup_lut(&self.lcdc_lut, offset);
        }
        let off = offset as usize;
        for (i, &(start, size)) in LCDC_BANKS.iter().enumerate() {
            if off >= start && off < start + size {
                let bank = &self.banks[i];
                if (bank.control & 0x87) == 0x80 {
                    return Some((i, off - start));
                }
                return None;
            }
        }
        None
    }

    #[inline]
    pub fn read_lcdc(&self, offset: u32) -> u8 {
        self.lcdc_slot(offset).map_or(0, |(i, o)| self.banks[i].data[o])
    }

    #[inline]
    pub fn write_lcdc(&mut self, offset: u32, val: u8) {
        if !self.luts_fresh() {
            self.rebuild_luts();
        }
        if let Some((i, o)) = Self::lookup_lut(&self.lcdc_lut, offset) {
            self.banks[i].data[o] = val;
            self.banks[i].bump_version_at(o);
        }
    }

    pub fn lcdc_view(&self) -> VramSlotView<'_> {
        let mut view = VramSlotView { slots: [&[]; VRAM_SLOTS] };
        for (i, &(start, _)) in LCDC_BANKS.iter().enumerate() {
            let b = &self.banks[i];
            if (b.control & 0x87) == 0x80 {
                view.fill_bank(start >> 14, &b.data);
            }
        }
        view
    }

    #[inline(always)]
    fn fg_bank_slot(&self, offset: u32, target: u8) -> Option<(usize, usize)> {
        if self.luts_fresh() {
            let lut = if target == 1 { &self.bg_a_lut } else { &self.obj_a_lut };
            return Self::lookup_lut(lut, offset);
        }
        let limit = if target == 1 { 4 } else { 2 };
        for i in 0..limit {
            let b = &self.banks[i];
            if b.control & 0x87 == 0x80 | target {
                let base = u32::from((b.control >> 3) & 3) * 0x20000;
                if offset >= base && offset < base + 0x20000 {
                    return Some((i, (offset - base) as usize));
                }
            }
        }
        let e = &self.banks[4];
        if e.control & 0x87 == 0x80 | target && offset < 0x10000 {
            return Some((4, offset as usize));
        }
        for i in 5..7 {
            let b = &self.banks[i];
            if b.control & 0x87 == 0x80 | target {
                let ofs = u32::from((b.control >> 3) & 3);
                let base = (ofs & 1) * 0x4000 + (ofs >> 1) * 0x10000;
                if offset >= base && offset < base + 0x4000 {
                    return Some((i, (offset - base) as usize));
                }
            }
        }
        None
    }

    #[inline(always)]
    fn bg_b_slot(&self, offset: u32) -> Option<(usize, usize)> {
        if self.luts_fresh() {
            return Self::lookup_lut(&self.bg_b_lut, offset);
        }
        let c = &self.banks[2];
        if c.control & 0x87 == 0x84 && offset < 0x20000 {
            return Some((2, offset as usize));
        }
        let h = &self.banks[7];
        if h.control & 0x87 == 0x81 && offset < 0x8000 {
            return Some((7, offset as usize));
        }
        let i = &self.banks[8];
        if i.control & 0x87 == 0x81 && (0x8000..0xC000).contains(&offset) {
            return Some((8, (offset - 0x8000) as usize));
        }
        None
    }

    #[inline(always)]
    fn obj_b_slot(&self, offset: u32) -> Option<(usize, usize)> {
        if self.luts_fresh() {
            return Self::lookup_lut(&self.obj_b_lut, offset);
        }
        let d = &self.banks[3];
        if d.control & 0x87 == 0x84 && offset < 0x20000 {
            return Some((3, offset as usize));
        }
        let i = &self.banks[8];
        if i.control & 0x87 == 0x82 && offset < 0x4000 {
            return Some((8, offset as usize));
        }
        None
    }

    #[inline]
    fn fill_fg_view<'a>(&'a self, view: &mut VramSlotView<'a>, target: u8) {
        // Reverse bank order so lower-numbered banks win overlaps, matching fg_bank_slot.
        for i in (5..7).rev() {
            let b = &self.banks[i];
            if b.control & 0x87 == 0x80 | target {
                let ofs = usize::from((b.control >> 3) & 3);
                let base_slot = (ofs & 1) + (ofs >> 1) * 4;
                view.fill_bank(base_slot, &b.data);
            }
        }
        let e = &self.banks[4];
        if e.control & 0x87 == 0x80 | target {
            view.fill_bank(0, &e.data);
        }
        let limit = if target == 1 { 4 } else { 2 };
        for i in (0..limit).rev() {
            let b = &self.banks[i];
            if b.control & 0x87 == 0x80 | target {
                let base_slot = usize::from((b.control >> 3) & 3) * 8;
                view.fill_bank(base_slot, &b.data);
            }
        }
    }

    pub fn bg_a_view(&self) -> VramSlotView<'_> {
        let mut view = VramSlotView { slots: [&[]; VRAM_SLOTS] };
        self.fill_fg_view(&mut view, 1);
        view
    }

    pub fn obj_a_view(&self) -> VramSlotView<'_> {
        let mut view = VramSlotView { slots: [&[]; VRAM_SLOTS] };
        self.fill_fg_view(&mut view, 2);
        view
    }

    pub fn bg_b_view(&self) -> VramSlotView<'_> {
        let mut view = VramSlotView { slots: [&[]; VRAM_SLOTS] };
        if self.banks[8].control & 0x87 == 0x81 {
            view.fill_bank(2, &self.banks[8].data);
        }
        if self.banks[7].control & 0x87 == 0x81 {
            view.fill_bank(0, &self.banks[7].data);
        }
        if self.banks[2].control & 0x87 == 0x84 {
            view.fill_bank(0, &self.banks[2].data);
        }
        view
    }

    pub fn obj_b_view(&self) -> VramSlotView<'_> {
        let mut view = VramSlotView { slots: [&[]; VRAM_SLOTS] };
        if self.banks[8].control & 0x87 == 0x82 {
            view.fill_bank(0, &self.banks[8].data);
        }
        if self.banks[3].control & 0x87 == 0x84 {
            view.fill_bank(0, &self.banks[3].data);
        }
        view
    }

    #[inline]
    pub fn read_bg_a(&self, offset: u32) -> u8 {
        self.fg_bank_slot(offset, 1).map_or(0, |(i, o)| self.banks[i].data[o])
    }
    #[inline]
    pub fn write_bg_a(&mut self, offset: u32, val: u8) {
        if let Some((i, o)) = self.fg_bank_slot(offset, 1) {
            self.banks[i].data[o] = val;
            self.banks[i].bump_version_at(o);
        }
    }
    #[inline]
    pub fn read_bg_b(&self, offset: u32) -> u8 {
        self.bg_b_slot(offset).map_or(0, |(i, o)| self.banks[i].data[o])
    }
    #[inline]
    pub fn write_bg_b(&mut self, offset: u32, val: u8) {
        if let Some((i, o)) = self.bg_b_slot(offset) {
            self.banks[i].data[o] = val;
            self.banks[i].bump_version_at(o);
        }
    }
    #[inline]
    pub fn read_obj_a(&self, offset: u32) -> u8 {
        self.fg_bank_slot(offset, 2).map_or(0, |(i, o)| self.banks[i].data[o])
    }
    #[inline]
    pub fn write_obj_a(&mut self, offset: u32, val: u8) {
        if let Some((i, o)) = self.fg_bank_slot(offset, 2) {
            self.banks[i].data[o] = val;
            self.banks[i].bump_version_at(o);
        }
    }
    #[inline]
    pub fn read_obj_b(&self, offset: u32) -> u8 {
        self.obj_b_slot(offset).map_or(0, |(i, o)| self.banks[i].data[o])
    }
    #[inline]
    pub fn write_obj_b(&mut self, offset: u32, val: u8) {
        if let Some((i, o)) = self.obj_b_slot(offset) {
            self.banks[i].data[o] = val;
            self.banks[i].bump_version_at(o);
        }
    }

    /// Resolve a writable contiguous slice inside VRAM for fast halfword/word/DMA stores.
    #[inline]
    fn write_slice_mut(&mut self, offset: u32, n: usize) -> Option<&mut [u8]> {
        if !self.luts_fresh() {
            self.rebuild_luts();
        }
        let slot = if (0x800000..=0x8A3FFF).contains(&offset) {
            Self::lookup_lut(&self.lcdc_lut, offset - 0x800000)
        } else if offset < 0x200000 {
            Self::lookup_lut(&self.bg_a_lut, offset)
        } else if offset < 0x400000 {
            Self::lookup_lut(&self.bg_b_lut, offset - 0x200000)
        } else if offset < 0x600000 {
            Self::lookup_lut(&self.obj_a_lut, offset - 0x400000)
        } else if offset < 0x800000 {
            Self::lookup_lut(&self.obj_b_lut, offset - 0x600000)
        } else {
            None
        };
        let (bank_idx, off) = slot?;
        let end = off.checked_add(n)?;
        let bank = &mut self.banks[bank_idx];
        let slice = bank.data.get_mut(off..end)?;
        bank.version = bank.version.wrapping_add(1);
        let first = (off >> 12).min(VRAM_BANK_CHUNKS - 1);
        let last = (off.saturating_add(n.saturating_sub(1)) >> 12).min(VRAM_BANK_CHUNKS - 1);
        for c in first..=last {
            bank.chunk_versions[c] = bank.chunk_versions[c].wrapping_add(1);
        }
        Some(slice)
    }

    pub fn read_tex_image(&self, offset: u32) -> u8 {
        for i in 0..4 {
            let b = &self.banks[i];
            if b.control & 0x87 == 0x83 {
                let base = u32::from((b.control >> 3) & 3) * 0x20000;
                if offset >= base && offset < base + 0x20000 {
                    return b.data[(offset - base) as usize];
                }
            }
        }
        0
    }

    pub fn read_tex_pal(&self, offset: u32) -> u8 {
        let e = &self.banks[4];
        if e.control & 0x87 == 0x83 && offset < 0x10000 {
            return e.data[offset as usize];
        }
        for i in 5..7 {
            let b = &self.banks[i];
            if b.control & 0x87 == 0x83 {
                let ofs = u32::from((b.control >> 3) & 3);
                let base = (ofs & 1) * 0x4000 + (ofs >> 1) * 0x10000;
                if offset >= base && offset < base + 0x4000 {
                    return b.data[(offset - base) as usize];
                }
            }
        }
        0
    }
}

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
struct TcmWindow {
    base: u32,
    size: u32,
}

impl TcmWindow {
    #[inline]
    fn region_size(control_reg: u32) -> u32 {
        512u32.checked_shl((control_reg >> 1) & 0x1F).unwrap_or(u32::MAX)
    }

    #[inline]
    fn derive(control: u32, enable_bit: u32, region: u32) -> Self {
        if control & (1 << enable_bit) == 0 {
            return Self::default();
        }
        Self { base: region & 0xFFFF_F000, size: Self::region_size(region) }
    }

    #[inline(always)]
    fn contains(self, addr: u32) -> bool {
        addr.wrapping_sub(self.base) < self.size
    }
}

pub const CODE_PAGE_BITS: u32 = 10;
pub const CODE_MASK_ARM9: u8 = 1;
pub const CODE_MASK_ARM7: u8 = 2;
pub const CODE_PAGES_MAIN: usize = MAIN_RAM_BYTES >> CODE_PAGE_BITS;
pub const CODE_PAGES_ITCM: usize = ITCM_BYTES >> CODE_PAGE_BITS;
pub const CODE_PAGES_ARM7_WRAM: usize = ARM7_WRAM_BYTES >> CODE_PAGE_BITS;
const CODE_PAGES_BIOS9: usize = (16 * 1024) >> CODE_PAGE_BITS;
const CODE_PAGES_BIOS7: usize = (16 * 1024) >> CODE_PAGE_BITS;
const CODE_PAGES_SHARED: usize = SHARED_WRAM_BYTES >> CODE_PAGE_BITS;
pub const CODE_BASE_SHARED: usize =
    CODE_PAGES_MAIN + CODE_PAGES_ITCM + CODE_PAGES_ARM7_WRAM + CODE_PAGES_BIOS9 + CODE_PAGES_BIOS7;
const CODE_PAGES: usize = CODE_BASE_SHARED + CODE_PAGES_SHARED;

/// Zero-allocation Real-Time Clock (S-35199 at ARM7 0x04000138).
#[derive(Clone, Debug, Default)]
pub struct NdsRtc {
    prev_pins: u8,
    bit_count: u8,
    shift: u8,
    cmd: Option<u8>,
    response: [u8; 7],
    response_len: u8,
    out_pos: usize,
}

impl NdsRtc {
    fn write(&mut self, val: u8) {
        let rising_sck = (val & 0x02) != 0 && (self.prev_pins & 0x02) == 0;
        if (val & 0x04) == 0 {
            self.bit_count = 0;
            self.shift = 0;
            self.cmd = None;
            self.response_len = 0;
            self.out_pos = 0;
        } else if rising_sck && (val & 0x10) != 0 {
            self.shift |= (val & 1) << self.bit_count;
            self.bit_count += 1;
            if self.bit_count == 8 {
                self.consume_byte();
            }
        } else if rising_sck && self.cmd.is_some() {
            self.out_pos += 1;
        }
        self.prev_pins = val;
    }

    #[inline]
    fn read(&self) -> u8 {
        if (self.prev_pins & 0x10) == 0 && self.cmd.is_some() {
            let idx = self.out_pos / 8;
            let byte = if idx < self.response_len as usize { self.response[idx] } else { 0 };
            (self.prev_pins & !1) | ((byte >> (self.out_pos % 8)) & 1)
        } else {
            self.prev_pins
        }
    }

    fn consume_byte(&mut self) {
        let mut b = self.shift;
        self.bit_count = 0;
        self.shift = 0;
        if self.cmd.is_none() {
            if (b >> 4) != 0b0110 {
                b = b.reverse_bits();
            }
            let cmd = (b >> 1) & 7;
            self.cmd = Some(cmd);
            self.out_pos = 0;
            if (b & 1) != 0 {
                match cmd {
                    0 => {
                        self.response[0] = 0x02;
                        self.response_len = 1;
                    }
                    2 => {
                        self.response = [0x24, 0x01, 0x01, 0x01, 0x12, 0x00, 0x00];
                        self.response_len = 7;
                    }
                    3 => {
                        self.response[..3].copy_from_slice(&[0x12, 0x00, 0x00]);
                        self.response_len = 3;
                    }
                    _ => {
                        self.response[0] = 0x00;
                        self.response_len = 1;
                    }
                }
            } else {
                self.response_len = 0;
            }
        }
    }
}

/// Batched 4-channel 16-bit timer block (shared layout for ARM9 and ARM7).
#[derive(Clone, Copy, Default)]
pub struct NdsTimers {
    pub reload: [u16; 4],
    pub counter: [u16; 4],
    pub control: [u16; 4],
    acc: [u32; 4],
}

const PRESCALE_SHIFTS: [u32; 4] = [0, 6, 8, 10];

impl NdsTimers {
    #[inline(always)]
    pub fn has_active(&self) -> bool {
        ((self.control[0] | self.control[1] | self.control[2] | self.control[3]) & 0x80) != 0
    }

    /// Bus cycles until the earliest enabled non-cascade timer overflows (`u32::MAX` if none).
    #[inline(always)]
    pub fn next_overflow(&self) -> u32 {
        let mut min_cyc = u32::MAX;
        for ch in 0..4 {
            let c = self.control[ch];
            if (c & 0x84) != 0x80 {
                continue;
            }
            let shift = PRESCALE_SHIFTS[(c & 3) as usize];
            let until_ticks = 0x1_0000u32 - u32::from(self.counter[ch]);
            let cyc = (until_ticks << shift).saturating_sub(self.acc[ch]).max(1);
            if cyc < min_cyc {
                min_cyc = cyc;
            }
        }
        min_cyc
    }

    #[inline]
    fn read_byte(&self, off: u32) -> u8 {
        let ch = (off / 4) as usize;
        match off % 4 {
            0 => self.counter[ch] as u8,
            1 => (self.counter[ch] >> 8) as u8,
            2 => self.control[ch] as u8,
            _ => 0,
        }
    }

    #[inline]
    fn write_byte(&mut self, off: u32, val: u8) {
        let ch = (off / 4) as usize;
        match off % 4 {
            0 => self.reload[ch] = (self.reload[ch] & 0xFF00) | u16::from(val),
            1 => self.reload[ch] = (self.reload[ch] & 0x00FF) | (u16::from(val) << 8),
            2 => {
                let old = self.control[ch];
                let new = u16::from(val) & 0xC7;
                if (new & 0x80) != 0 && (old & 0x80) == 0 {
                    self.counter[ch] = self.reload[ch];
                    self.acc[ch] = 0;
                }
                self.control[ch] = new;
            }
            _ => {}
        }
    }

    fn advance(&mut self, mut ch: usize, mut ticks: u64, iff: &mut u32) {
        while ticks > 0 {
            let until_overflow = 0x1_0000 - u64::from(self.counter[ch]);
            if ticks < until_overflow {
                self.counter[ch] = (u64::from(self.counter[ch]) + ticks) as u16;
                return;
            }
            let period = 0x1_0000 - u64::from(self.reload[ch]);
            let overflows = 1 + (ticks - until_overflow) / period;
            self.counter[ch] = (u64::from(self.reload[ch]) + (ticks - until_overflow) % period) as u16;
            if (self.control[ch] & 0x40) != 0 {
                *iff |= 1 << (3 + ch);
            }
            let next = ch + 1;
            if next < 4 && (self.control[next] & 0x84) == 0x84 {
                ch = next;
                ticks = overflows;
                continue;
            }
            return;
        }
    }

    fn tick(&mut self, cycles: u32, iff: &mut u32) {
        if !self.has_active() {
            return;
        }
        for ch in 0..4 {
            let c = self.control[ch];
            if (c & 0x84) != 0x80 {
                continue;
            }
            let shift = PRESCALE_SHIFTS[(c & 3) as usize];
            let mask = (1u32 << shift) - 1;
            let total = self.acc[ch] + cycles;
            self.acc[ch] = total & mask;
            let ticks = u64::from(total >> shift);
            if ticks > 0 {
                self.advance(ch, ticks, iff);
            }
        }
    }
}

#[derive(Default)]
pub struct GamecardState {
    pub(crate) src: u32,
    pub(crate) bytes_left: u32,
    fill: Option<u32>,
}

pub struct NdsMmu {
    pub main_ram: Vec<u8>,
    pub shared_wram: Vec<u8>,
    pub arm7_wram: Vec<u8>,
    pub itcm: Vec<u8>,
    pub dtcm: Vec<u8>,
    pub code_versions: Vec<u32>,
    pub code_watch: bool,
    pub code_block_pages: Vec<u8>,
    pub code_write_epoch: u64,
    pub code_write_epoch7: u64,
    pub vram: VramManager,
    pub wram_control: u8,
    pub ipc: IpcState,
    arm9_cp15: Cp15Registers,
    itcm_win: TcmWindow,
    dtcm_win: TcmWindow,
    apu_pending: u32,
    apu_mix_dirty: bool,
    tcm_overlaps_main_cached: bool,
    gxfifo_irq_armed: bool,
    pub hblank_dma_mask: u8,
    vblank_dma_mask: u8,
    pub ipc_yield: bool,
    pub spi: SpiController,
    pub backup: NdsBackup,
    pub buttons: ButtonState,
    pub arm9_ie: u32,
    pub arm9_if: u32,
    pub arm9_ime: u32,
    pub arm7_ie: u32,
    pub arm7_if: u32,
    pub arm7_ime: u32,
    pub arm9_io: Vec<u8>,
    pub arm7_io: Vec<u8>,
    pub rom: Vec<u8>,
    pub gamecard: GamecardState,
    pub(crate) dma9_internal_src: [u32; 4],
    pub(crate) dma9_internal_dst: [u32; 4],
    pub(crate) dma7_internal_src: [u32; 4],
    pub(crate) dma7_internal_dst: [u32; 4],
    pub palette_ram: [u8; 4096],
    pub oam: [u8; 2048],
    /// Monotonic OAM write counter used by `NdsPpu` scanline bucketing (non-serialized).
    pub oam_version: u32,
    pub has_3d_activity: bool,
    pub timers9: NdsTimers,
    pub timers7: NdsTimers,
    pub rtc: NdsRtc,
    pub apu: NdsApu,
    pub gx: GxDecoder,
    pub div_cnt: u16,
    pub div_numer: i64,
    pub div_denom: i64,
    pub sqrt_cnt: u16,
    pub sqrt_param: u64,
    pub(crate) aux_txn_core: Option<bool>,
    pub arm7_bios: Vec<u8>,
    pub arm9_bios: Vec<u8>,
    pub arm9_exec_pc: u32,
    pub arm9_exec_lr: u32,
    pub prof_cpu_ns: u64,
    pub prof_cpu9_ns: u64,
    pub prof_cpu_on: bool,
    pub arm7_cycles_run: u64,
    pub gx_raster_enabled: bool,
    /// When true (non-final frames during fast-forward), skip audio mixing/resampling
    /// while still advancing active channel cursors, loops, and one-shot state.
    pub apu_skip_mix: bool,
    /// Read unconditionally by `jit::runner` / `jit::exec_mem`; always `false` in release.
    pub tp_read_watch_on: bool,

    #[cfg(test)]
    pub arm9_halt_cycles: u64,
}

impl Default for NdsMmu {
    fn default() -> Self {
        Self::new()
    }
}

#[inline(always)]
fn zero_buttons() -> ButtonState {
    ButtonState {
        up: false, down: false, left: false, right: false,
        a: false, b: false, start: false, select: false,
        l: false, r: false, x: false, y: false,
        nds_touch_x: 0, nds_touch_y: 0, nds_touch_pressed: false,
    }
}

#[inline(always)]
fn read_io_u32(io: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([io[off], io[off + 1], io[off + 2], io[off + 3]])
}

#[inline(always)]
fn write_io_u32(io: &mut [u8], off: usize, val: u32) {
    io[off..off + 4].copy_from_slice(&val.to_le_bytes());
}

#[inline(always)]
fn set_byte_u32(target: &mut u32, byte_idx: u32, val: u8) {
    let sh = (byte_idx & 3) * 8;
    *target = (*target & !(0xFF << sh)) | (u32::from(val) << sh);
}

#[inline(always)]
fn set_byte_u16(target: &mut u16, byte_idx: u32, val: u8) {
    let sh = (byte_idx & 1) * 8;
    *target = (*target & !(0xFF << sh)) | (u16::from(val) << sh);
}

impl NdsMmu {
    pub fn new() -> Self {
        Self {
            main_ram: vec![0; MAIN_RAM_BYTES],
            shared_wram: vec![0; SHARED_WRAM_BYTES],
            arm7_wram: vec![0; ARM7_WRAM_BYTES],
            itcm: vec![0; ITCM_BYTES],
            dtcm: vec![0; DTCM_BYTES],
            code_versions: vec![0; CODE_PAGES],
            code_watch: false,
            code_block_pages: vec![0; CODE_PAGES],
            code_write_epoch: 0,
            code_write_epoch7: 0,
            vram: VramManager::new(),
            wram_control: 0,
            ipc: IpcState::new(),
            arm9_cp15: Cp15Registers::default(),
            itcm_win: TcmWindow::default(),
            dtcm_win: TcmWindow::default(),
            apu_pending: 0,
            apu_mix_dirty: false,
            tcm_overlaps_main_cached: false,
            gxfifo_irq_armed: false,
            hblank_dma_mask: 0,
            vblank_dma_mask: 0,
            ipc_yield: false,
            spi: SpiController::new(),
            backup: NdsBackup::default(),
            buttons: zero_buttons(),
            arm9_ie: 0, arm9_if: 0, arm9_ime: 0,
            arm7_ie: 0, arm7_if: 0, arm7_ime: 0,
            arm9_io: vec![0; IO_BYTES],
            arm7_io: vec![0; IO_BYTES],
            rom: Vec::new(),
            gamecard: GamecardState::default(),
            dma9_internal_src: [0; 4], dma9_internal_dst: [0; 4],
            dma7_internal_src: [0; 4], dma7_internal_dst: [0; 4],
            palette_ram: [0; 4096],
            oam: [0; 2048],
            oam_version: 1,
            has_3d_activity: false,
            timers9: NdsTimers::default(),
            timers7: NdsTimers::default(),
            rtc: NdsRtc::default(),
            apu: NdsApu::new(),
            gx: GxDecoder::new(),
            div_cnt: 0, div_numer: 0, div_denom: 0,
            sqrt_cnt: 0, sqrt_param: 0,
            aux_txn_core: None,
            arm7_bios: Self::build_bios_irq_stub(&[
                0xE92D_500F, 0xE3A0_0404, 0xE28F_E000, 0xE510_F004, 0xE8BD_500F, 0xE25E_F004,
            ]),
            arm9_bios: Self::build_bios_irq_stub(&[
                0xE92D_500F, 0xE59F_000C, 0xE28F_E000, 0xE590_F000, 0xE8BD_500F, 0xE25E_F004,
                0x0B00_3FFC,
            ]),
            arm9_exec_pc: 0, arm9_exec_lr: 0,
            prof_cpu_ns: 0, prof_cpu9_ns: 0, prof_cpu_on: false,
            arm7_cycles_run: 0,
            gx_raster_enabled: true,
            apu_skip_mix: false,
            tp_read_watch_on: false,
            #[cfg(test)] arm9_halt_cycles: 0,
        }
    }

    fn build_bios_irq_stub(words: &[u32]) -> Vec<u8> {
        let mut bios = vec![0u8; 0x4000];
        for (i, w) in words.iter().enumerate() {
            bios[0x18 + i * 4..0x18 + i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        bios
    }

    pub fn reset(&mut self) {
        self.main_ram.fill(0);
        self.shared_wram.fill(0);
        self.arm7_wram.fill(0);
        self.itcm.fill(0);
        self.dtcm.fill(0);
        self.arm9_io.fill(0);
        self.arm7_io.fill(0);
        self.vram = VramManager::new();
        self.wram_control = 0;
        self.ipc = IpcState::new();
        self.timers9 = NdsTimers::default();
        self.timers7 = NdsTimers::default();
        self.rtc = NdsRtc::default();
        let out_hz = self.apu.resampler.output_hz().round() as u32;
        self.apu = NdsApu::new();
        self.apu.resampler.set_output_rate(out_hz);
        self.dma9_internal_src = [0; 4];
        self.dma9_internal_dst = [0; 4];
        self.dma7_internal_src = [0; 4];
        self.dma7_internal_dst = [0; 4];
        self.set_cp15(Cp15Registers::default());
        self.spi = SpiController::new();
        self.gx = GxDecoder::new();
        self.gamecard = GamecardState::default();
        self.backup.deselect();
        self.aux_txn_core = None;
        self.buttons = zero_buttons();
        self.arm9_ie = 0; self.arm9_if = 0; self.arm9_ime = 0;
        self.arm7_ie = 0; self.arm7_if = 0; self.arm7_ime = 0;
        self.div_cnt = 0; self.div_numer = 0; self.div_denom = 0;
        self.sqrt_cnt = 0; self.sqrt_param = 0;
        self.palette_ram = [0; 4096];
        self.oam = [0; 2048];
        self.oam_version = self.oam_version.wrapping_add(1);
        self.has_3d_activity = false;
        self.apu_pending = 0;
        self.apu_mix_dirty = false;
        self.apu_skip_mix = false;
        self.gxfifo_irq_armed = false;
        self.hblank_dma_mask = 0;
        self.vblank_dma_mask = 0;
        self.ipc_yield = false;
    }

    // --- CP15 / TCM / JIT Code-Page Tracking ---
    pub fn cp15(&self) -> Cp15Registers {
        self.arm9_cp15
    }

    pub fn set_cp15(&mut self, regs: Cp15Registers) {
        self.arm9_cp15 = regs;
        self.itcm_win = TcmWindow::derive(regs.control, 18, regs.itcm_control);
        self.dtcm_win = TcmWindow::derive(regs.control, 16, regs.dtcm_control);
        // Must cover the entire 0x02xx_xxxx mirror space (not just 0x0200_0000..0x0240_0000)
        // because read/write/contiguous fast paths check `(addr >> 24) == 0x02` before TCM.
        self.tcm_overlaps_main_cached = self.tcm_overlaps_region(0x0200_0000, 0x0300_0000);
        self.invalidate_all_code();
    }

    pub fn code_page_arm9(&self, addr: u32) -> Option<usize> {
        if self.in_itcm_arm9(addr) {
            let off = (addr.wrapping_sub(self.itcm_base()) as usize) % ITCM_BYTES;
            return Some(CODE_PAGES_MAIN + (off >> CODE_PAGE_BITS));
        }
        if self.in_dtcm_arm9(addr) {
            return None;
        }
        match addr >> 24 {
            0x00 => Some(CODE_PAGES_MAIN + CODE_PAGES_ITCM + CODE_PAGES_ARM7_WRAM + (((addr as usize) & 0x3FFF) >> CODE_PAGE_BITS)),
            0xFF => Some(CODE_PAGES_MAIN + CODE_PAGES_ITCM + CODE_PAGES_ARM7_WRAM + (((addr as usize) & 0x3FFF) >> CODE_PAGE_BITS)),
            0x02 => Some(((addr as usize) & (MAIN_RAM_BYTES - 1)) >> CODE_PAGE_BITS),
            0x03 => self.shared_wram_page_arm9(addr & 0x00FF_FFFF),
            _ => None,
        }
    }

    pub fn code_page_arm7(&self, addr: u32) -> Option<usize> {
        match addr >> 24 {
            0x00 => Some(CODE_PAGES_MAIN + CODE_PAGES_ITCM + CODE_PAGES_ARM7_WRAM + CODE_PAGES_BIOS9 + (((addr as usize) & 0x3FFF) >> CODE_PAGE_BITS)),
            0x02 => Some(((addr as usize) & (MAIN_RAM_BYTES - 1)) >> CODE_PAGE_BITS),
            0x03 => {
                let off = addr & 0x00FF_FFFF;
                if off < 0x80_0000 {
                    match self.wram_control & 3 {
                        3 => Some(CODE_BASE_SHARED + (((off as usize) & 0x7FFF) >> CODE_PAGE_BITS)),
                        2 => Some(CODE_BASE_SHARED + ((0x4000 + ((off as usize) & 0x3FFF)) >> CODE_PAGE_BITS)),
                        1 => Some(CODE_BASE_SHARED + (((off as usize) & 0x3FFF) >> CODE_PAGE_BITS)),
                        _ => Some(CODE_PAGES_MAIN + CODE_PAGES_ITCM + (((off as usize) & 0xFFFF) >> CODE_PAGE_BITS)),
                    }
                } else {
                    Some(CODE_PAGES_MAIN + CODE_PAGES_ITCM + (((off as usize) & 0xFFFF) >> CODE_PAGE_BITS))
                }
            }
            _ => None,
        }
    }

    #[inline]
    fn shared_wram_page_arm9(&self, off: u32) -> Option<usize> {
        match self.wram_control & 3 {
            0 => Some(CODE_BASE_SHARED + (((off as usize) & 0x7FFF) >> CODE_PAGE_BITS)),
            1 => Some(CODE_BASE_SHARED + ((0x4000 + ((off as usize) & 0x3FFF)) >> CODE_PAGE_BITS)),
            2 => Some(CODE_BASE_SHARED + (((off as usize) & 0x3FFF) >> CODE_PAGE_BITS)),
            _ => None,
        }
    }

    pub fn code_version(&self, page: usize) -> u32 {
        self.code_versions.get(page).copied().unwrap_or(0)
    }

    pub fn invalidate_all_code(&mut self) {
        if !self.code_watch {
            return;
        }
        for v in &mut self.code_versions {
            *v = v.wrapping_add(1);
        }
        self.code_write_epoch = self.code_write_epoch.wrapping_add(1);
        self.code_write_epoch7 = self.code_write_epoch7.wrapping_add(1);
    }

    pub fn mark_code_page(&mut self, page: usize, mask: u8) {
        if let Some(p) = self.code_block_pages.get_mut(page) {
            *p |= mask;
        }
    }

    #[inline(always)]
    fn dirty_range(&mut self, base_page: usize, off: usize, len: usize) {
        if !self.code_watch || len == 0 {
            return;
        }
        let first = base_page + (off >> CODE_PAGE_BITS);
        let last = base_page + ((off + len - 1) >> CODE_PAGE_BITS);
        for page in first..=last {
            if let Some(v) = self.code_versions.get_mut(page) {
                *v = v.wrapping_add(1);
            }
            let mask = self.code_block_pages.get(page).copied().unwrap_or(0);
            if mask & CODE_MASK_ARM9 != 0 {
                self.code_write_epoch = self.code_write_epoch.wrapping_add(1);
            }
            if mask & CODE_MASK_ARM7 != 0 {
                self.code_write_epoch7 = self.code_write_epoch7.wrapping_add(1);
            }
        }
    }

    #[inline(always)]
    pub fn in_itcm_arm9(&self, addr: u32) -> bool { self.itcm_win.contains(addr) }
    #[inline(always)]
    pub fn in_dtcm_arm9(&self, addr: u32) -> bool { self.dtcm_win.contains(addr) }
    /// True if either enabled TCM window overlaps the base 4 MiB Main RAM window (`0x0200_0000..0x0240_0000`).
    #[inline(always)]
    pub fn tcm_overlaps_main_ram(&self) -> bool {
        self.tcm_overlaps_region(0x0200_0000, 0x0240_0000)
    }

    // --- JIT fastmem accessors ---
    /// True if either enabled TCM window overlaps `[lo, hi)`.
    #[inline(always)]
    pub fn tcm_overlaps_region(&self, lo: u32, hi: u32) -> bool {
        let overlaps = |win: &TcmWindow| {
            win.size != 0 && win.base < hi && win.base.saturating_add(win.size) > lo
        };
        overlaps(&self.itcm_win) || overlaps(&self.dtcm_win)
    }

    /// True if an enabled ITCM window overlaps `[lo, hi)`.
    #[inline(always)]
    pub fn itcm_overlaps_region(&self, lo: u32, hi: u32) -> bool {
        self.itcm_win.size != 0
            && self.itcm_win.base < hi
            && self.itcm_win.base.saturating_add(self.itcm_win.size) > lo
    }

    /// True if an enabled DTCM window overlaps `[lo, hi)`.
    #[inline(always)]
    pub fn dtcm_overlaps_region(&self, lo: u32, hi: u32) -> bool {
        self.dtcm_win.size != 0
            && self.dtcm_win.base < hi
            && self.dtcm_win.base.saturating_add(self.dtcm_win.size) > lo
    }

    /// True if enabled ITCM and DTCM windows overlap each other.
    #[inline(always)]
    pub fn itcm_overlaps_dtcm(&self) -> bool {
        self.itcm_win.size != 0
            && self.dtcm_win.size != 0
            && self.itcm_win.base < self.dtcm_win.base.saturating_add(self.dtcm_win.size)
            && self.dtcm_win.base < self.itcm_win.base.saturating_add(self.itcm_win.size)
    }

    /// Enabled DTCM window `(base, size)`. Returns `(0, 0)` when disabled.
    #[inline(always)]
    pub fn dtcm_window(&self) -> (u32, u32) {
        (self.dtcm_win.base, self.dtcm_win.size)
    }

    /// Enabled ITCM window `(base, size)`. Returns `(0, 0)` when disabled.
    #[inline(always)]
    pub fn itcm_window(&self) -> (u32, u32) {
        (self.itcm_win.base, self.itcm_win.size)
    }

    /// Direct pointer to the 8 KiB ARM9 IO backing array for whitelisted side-effect-free fastmem.
    #[inline(always)]
    pub fn arm9_io_ptr(&mut self) -> *mut u8 {
        self.arm9_io.as_mut_ptr()
    }

    /// Direct pointer to the 8 KiB ARM7 IO backing array for whitelisted side-effect-free fastmem.
    #[inline(always)]
    pub fn arm7_io_ptr(&mut self) -> *mut u8 {
        self.arm7_io.as_mut_ptr()
    }

    /// Resolve ARM9's active `0x03xx_xxxx` Shared WRAM window to `(ptr, mask, code_page_base)`.
    /// Returns `(null, 0, 0)` in mode 3 (unmapped).
    #[inline(always)]
    pub fn shared_wram_fastmem_arm9(&mut self) -> (*mut u8, u32, u32) {
        let base_ptr = self.shared_wram.as_mut_ptr();
        match self.wram_control & 3 {
            0 => (base_ptr, 0x7FFF, CODE_BASE_SHARED as u32),
            1 => (
                base_ptr.wrapping_add(0x4000),
                0x3FFF,
                (CODE_BASE_SHARED + (0x4000 >> CODE_PAGE_BITS)) as u32,
            ),
            2 => (base_ptr, 0x3FFF, CODE_BASE_SHARED as u32),
            _ => (std::ptr::null_mut(), 0, 0),
        }
    }

    /// Resolve ARM7's active `0x0300_0000..0x037F_FFFF` WRAM window to `(ptr, mask, code_page_base)`.
    #[inline(always)]
    pub fn shared_wram_fastmem_arm7(&mut self) -> (*mut u8, u32, u32) {
        match self.wram_control & 3 {
            3 => (self.shared_wram.as_mut_ptr(), 0x7FFF, CODE_BASE_SHARED as u32),
            2 => (
                self.shared_wram.as_mut_ptr().wrapping_add(0x4000),
                0x3FFF,
                (CODE_BASE_SHARED + (0x4000 >> CODE_PAGE_BITS)) as u32,
            ),
            1 => (self.shared_wram.as_mut_ptr(), 0x3FFF, CODE_BASE_SHARED as u32),
            _ => (
                self.arm7_wram.as_mut_ptr(),
                0xFFFF,
                (CODE_PAGES_MAIN + CODE_PAGES_ITCM) as u32,
            ),
        }
    }
    pub fn itcm_enabled(&self) -> bool { (self.arm9_cp15.control & (1 << 18)) != 0 }
    pub fn dtcm_enabled(&self) -> bool { (self.arm9_cp15.control & (1 << 16)) != 0 }
    pub fn itcm_base(&self) -> u32 { self.arm9_cp15.itcm_control & 0xFFFF_F000 }
    pub fn dtcm_base(&self) -> u32 { self.arm9_cp15.dtcm_control & 0xFFFF_F000 }

    pub fn update_arm9_irq_handler_ptr(&mut self) {
        let ptr = self.dtcm_base().wrapping_add(0x3FFC);
        self.arm9_bios[0x30..0x34].copy_from_slice(&ptr.to_le_bytes());
    }

    pub fn in_itcm_range_arm9(&self, addr: u32) -> bool {
        TcmWindow { base: self.itcm_base(), size: TcmWindow::region_size(self.arm9_cp15.itcm_control) }
            .contains(addr)
    }

    pub fn in_dtcm_range_arm9(&self, addr: u32) -> bool {
        TcmWindow { base: self.dtcm_base(), size: TcmWindow::region_size(self.arm9_cp15.dtcm_control) }
            .contains(addr)
    }

    // --- Shared WRAM (32 KB GBATEK layout: two 16 KB blocks) ---
    #[inline]
    fn shared_wram_idx_arm9(&self, offset: u32) -> Option<usize> {
        let off = offset as usize;
        match self.wram_control & 3 {
            0 => Some(off & 0x7FFF),
            1 => Some(0x4000 + (off & 0x3FFF)),
            2 => Some(off & 0x3FFF),
            _ => None,
        }
    }

    #[inline]
    fn read_shared_wram_arm9(&self, offset: u32) -> u8 {
        self.shared_wram_idx_arm9(offset).map_or(0, |i| self.shared_wram[i])
    }

    #[inline]
    fn write_shared_wram_arm9(&mut self, offset: u32, val: u8) {
        if let Some(idx) = self.shared_wram_idx_arm9(offset) {
            self.shared_wram[idx] = val;
            self.dirty_range(CODE_BASE_SHARED, idx, 1);
        }
    }

    #[inline]
    fn read_shared_wram_arm7(&self, offset: u32) -> u8 {
        let off = offset as usize;
        match self.wram_control & 3 {
            3 => self.shared_wram[off & 0x7FFF],
            2 => self.shared_wram[0x4000 + (off & 0x3FFF)],
            1 => self.shared_wram[off & 0x3FFF],
            _ => self.arm7_wram[off & 0xFFFF],
        }
    }

    #[inline]
    fn write_shared_wram_arm7(&mut self, offset: u32, val: u8) {
        let off = offset as usize;
        match self.wram_control & 3 {
            3 => {
                let idx = off & 0x7FFF;
                self.shared_wram[idx] = val;
                self.dirty_range(CODE_BASE_SHARED, idx, 1);
            }
            2 => {
                let idx = 0x4000 + (off & 0x3FFF);
                self.shared_wram[idx] = val;
                self.dirty_range(CODE_BASE_SHARED, idx, 1);
            }
            1 => {
                let idx = off & 0x3FFF;
                self.shared_wram[idx] = val;
                self.dirty_range(CODE_BASE_SHARED, idx, 1);
            }
            _ => {
                let idx = off & 0xFFFF;
                self.arm7_wram[idx] = val;
                self.dirty_range(CODE_PAGES_MAIN + CODE_PAGES_ITCM, idx, 1);
            }
        }
    }

    // --- Timers & Interrupts ---
    #[inline(always)]
    pub fn has_active_timers(&self) -> bool {
        self.timers9.has_active() || self.timers7.has_active()
    }

    #[inline(always)]
    pub fn next_timer_event(&self) -> u32 {
        self.timers9.next_overflow().min(self.timers7.next_overflow())
    }

    #[inline(always)]
    pub fn add_apu_pending(&mut self, cycles: u32) {
        self.apu_pending = self.apu_pending.saturating_add(cycles);
    }

    #[inline(always)]
    pub fn next_apu_event(&self) -> u32 {
        if self.apu_skip_mix || self.apu_mix_dirty {
            u32::MAX
        } else {
            self.apu.next_edge.saturating_sub(self.apu_pending).max(1)
        }
    }

    pub fn tick_nds_timers(&mut self, cycles: u32) {
        if self.timers9.has_active() {
            let mut if9 = self.arm9_if;
            self.timers9.tick(cycles, &mut if9);
            self.arm9_if = if9;
        }
        if self.timers7.has_active() {
            let mut if7 = self.arm7_if;
            self.timers7.tick(cycles, &mut if7);
            self.arm7_if = if7;
        }
    }

    #[inline(always)]
    pub fn trigger_interrupt_arm9(&mut self, mask: u32) { self.arm9_if |= mask; }
    #[inline(always)]
    pub fn trigger_interrupt_arm7(&mut self, mask: u32) { self.arm7_if |= mask; }

    #[inline(always)]
    fn maybe_raise_gxfifo_irq(&mut self) {
        if self.gxfifo_irq_armed {
            self.trigger_interrupt_arm9(1 << 21);
        }
    }

    // --- Hardware Maths (ARM9 Divider / Sqrt) ---
    #[inline]
    fn div_effective_denom(&self) -> i64 {
        match self.div_cnt & 3 {
            0 | 1 => self.div_denom as i32 as i64,
            _ => self.div_denom,
        }
    }

    fn div_results(&self) -> (i64, i64) {
        let n = match self.div_cnt & 3 {
            0 => self.div_numer as i32 as i64,
            _ => self.div_numer,
        };
        let d = self.div_effective_denom();
        if d == 0 {
            // GBATEK div-by-zero: quotient is -1 for >=0, +1 for <0; remainder = numerator.
            let q = if n < 0 { 1 } else { -1 };
            return (q, n);
        }
        (n.wrapping_div(d), n.wrapping_rem(d))
    }

    fn sqrt_result(&self) -> u32 {
        let v = if self.sqrt_cnt & 1 != 0 { self.sqrt_param } else { u64::from(self.sqrt_param as u32) };
        let mut x = (v as f64).sqrt() as u64;
        while x.checked_mul(x).is_none_or(|s| s > v) {
            x -= 1;
        }
        while (x + 1).checked_mul(x + 1).is_some_and(|s| s <= v) {
            x += 1;
        }
        x as u32
    }

    // --- AUXSPI (Cartridge Backup) ---
    fn read_auxspi_byte(&self, arm9: bool, offset: u32) -> u8 {
        let io = if arm9 { &self.arm9_io } else { &self.arm7_io };
        match offset {
            0x0001A0 => io[0x1A0] & !0x80,
            0x0001A1 => io[0x1A1],
            0x0001A2 => if self.backup.is_present() { self.backup.last_out } else { 0xFF },
            _ => 0,
        }
    }

    fn write_auxspi_byte(&mut self, arm9: bool, offset: u32, val: u8) {
        match offset {
            0x0001A0 | 0x0001A1 => {
                let io = if arm9 { &mut self.arm9_io } else { &mut self.arm7_io };
                io[offset as usize] = val;
                if u16::from_le_bytes([io[0x1A0], io[0x1A1]]) & 0x8000 == 0 {
                    self.aux_end_transaction(arm9);
                }
            }
            0x0001A2 => {
                let io = if arm9 { &self.arm9_io } else { &self.arm7_io };
                let cnt = u16::from_le_bytes([io[0x1A0], io[0x1A1]]);
                if cnt & 0xA000 != 0xA000 {
                    return;
                }
                self.aux_txn_core = Some(arm9);
                self.backup.transfer(val);
                if cnt & 0x0040 == 0 {
                    self.aux_end_transaction(arm9);
                }
            }
            _ => {}
        }
    }

    fn aux_end_transaction(&mut self, _arm9: bool) {
        self.aux_txn_core = None;
        self.backup.deselect();
    }

    fn write_word_auxspicnt(&mut self, arm9: bool, addr: u32, val: u32) -> bool {
        if addr != 0x0400_01A0 {
            return false;
        }
        for (i, &b) in val.to_le_bytes().iter().take(2).enumerate() {
            let off = 0x0001A0 + i as u32;
            self.write_auxspi_byte(arm9, off, b);
        }
        true
    }

    // --- APU ---
    pub(crate) fn apu_write_byte(&mut self, offset: u32, val: u8) {
        // Flush deferred fast-forward cycles before mutating registers so parameter
        // changes apply at the exact write boundary instead of retroactively.
        if self.apu_skip_mix && self.apu_pending > 0 {
            let pending = std::mem::take(&mut self.apu_pending);
            self.apu_advance_channels_fast(pending);
        }
        self.apu_mix_dirty = true;
        match offset {
            0x500 | 0x501 => {
                set_byte_u16(&mut self.apu.soundcnt, offset - 0x500, val);
                self.apu.sync_soundcnt();
            }
            0x504 | 0x505 => set_byte_u16(&mut self.apu.soundbias, offset - 0x504, val),
            o if (0x400..0x500).contains(&o) => {
                let i = ((o - 0x400) / 16) as usize;
                let reg = o & 0xF;
                {
                    let ch = &mut self.apu.channels[i];
                    match reg {
                        0..=2 => set_byte_u32(&mut ch.cnt, reg, val),
                        3 => {
                            let was_started = ch.cnt & (1 << 31) != 0;
                            set_byte_u32(&mut ch.cnt, 3, val);
                            if val & 0x80 != 0 {
                                if !was_started {
                                    self.apu_key_on(i);
                                    self.apu.sync_channel(i);
                                    return;
                                }
                            } else {
                                ch.active = false;
                                ch.held = false;
                            }
                        }
                        4..=7 => {
                            set_byte_u32(&mut ch.sad, reg - 4, val);
                            ch.sad &= 0x07FF_FFFF;
                        }
                        8 | 9 => set_byte_u16(&mut ch.tmr, reg - 8, val),
                        0xA | 0xB => set_byte_u16(&mut ch.pnt, reg - 0xA, val),
                        _ => {
                            set_byte_u32(&mut ch.len, reg - 0xC, val);
                            ch.len &= 0x003F_FFFF;
                        }
                    }
                }
                self.apu.sync_channel(i);
            }
            0x508 | 0x509 => {
                self.apu.cap_cnt[(offset - 0x508) as usize] = val;
            }
            0x510..=0x513 | 0x518..=0x51B => {
                let u = usize::from(offset >= 0x518);
                set_byte_u32(&mut self.apu.cap_dad[u], offset & 3, val);
                self.apu.cap_dad[u] &= 0x07FF_FFFF;
            }
            0x514 | 0x515 | 0x51C | 0x51D => {
                let u = usize::from(offset >= 0x518);
                set_byte_u16(&mut self.apu.cap_len[u], offset & 1, val);
            }
            _ => {}
        }
    }

    fn apu_key_on(&mut self, i: usize) {
        let mut ch = self.apu.channels[i];
        ch.active = true;
        ch.held = false;
        ch.timer_acc = 0;
        ch.sample = 0;
        ch.adpcm_high = false;
        ch.psg_phase = 0;
        ch.noise_lfsr = 0x7FFF;
        ch.refresh_period();
        if ch.format() == 2 {
            let hdr = self.read_word_arm7(ch.sad);
            ch.adpcm_val = hdr as u16 as i16 as i32;
            ch.adpcm_idx = (((hdr >> 16) & 0x7F) as i32).min(88);
            ch.adpcm_loop_val = ch.adpcm_val;
            ch.adpcm_loop_idx = ch.adpcm_idx;
            ch.cursor = 4;
        } else {
            ch.cursor = 0;
        }
        self.apu.channels[i] = ch;
    }

    pub fn tick_apu(&mut self, cycles: u32, audio_buffer: &mut [i16], audio_offset: usize, speed: f32) {
        self.apu_pending = self.apu_pending.saturating_add(cycles);
        if self.apu_skip_mix {
            return;
        }
        if !self.apu_mix_dirty && self.apu_pending < self.apu.next_edge {
            return;
        }
        self.flush_apu(audio_buffer, audio_offset, speed);
    }

    pub fn flush_apu(&mut self, audio_buffer: &mut [i16], audio_offset: usize, speed: f32) {
        let cycles = std::mem::take(&mut self.apu_pending);
        self.apu_mix_dirty = false;
        if cycles == 0 {
            return;
        }
        if self.apu_skip_mix {
            self.apu_advance_channels_fast(cycles);
            return;
        }
        self.render_apu(cycles, audio_buffer, audio_offset, speed);
    }

    fn render_apu(&mut self, cycles: u32, audio_buffer: &mut [i16], audio_offset: usize, speed: f32) {
        let cps = ((NDS_CYCLES_PER_SEC * speed as f64) / self.apu.resampler.output_hz()).max(1.0);
        if self.apu.active_mask == 0 {
            let (l, r) = self.apu.mix_cached();
            self.apu.resampler.tick(cycles, l, r, cps, audio_buffer, audio_offset);
            return;
        }
        let mut remaining = cycles;
        let mut needed = (cps - self.apu.resampler.cycle_accumulator()).max(0.0);
        let mut batch_cyc = 0.0f64;
        let mut batch_l = 0.0f64;
        let mut batch_r = 0.0f64;

        while remaining > 0 {
            let span = self.apu.next_edge.clamp(1, remaining);
            let (l, r) = self.apu.mix_cached();
            let mut fspan = f64::from(span);
            while fspan >= needed {
                batch_l += l * needed;
                batch_r += r * needed;
                self.apu.resampler.emit_weighted_sample(batch_l, batch_r, cps, audio_buffer, audio_offset);
                fspan -= needed;
                needed = cps;
                batch_cyc = 0.0;
                batch_l = 0.0;
                batch_r = 0.0;
            }
            if fspan > 0.0 {
                batch_l += l * fspan;
                batch_r += r * fspan;
                batch_cyc += fspan;
                needed -= fspan;
            }
            self.apu_advance_channels(span);
            remaining -= span;
        }
        if batch_cyc > 0.0 {
            self.apu.resampler.add_partial(batch_cyc, batch_l, batch_r);
        }
    }

    /// Advance active APU channel state across `cycles` without mixing or resampling.
    /// PCM8/PCM16 and PSG square channels advance analytically in O(1); ADPCM and
    /// noise preserve exact loop/LFSR state while bypassing per-byte bus dispatch on Main RAM.
    fn apu_advance_channels_fast(&mut self, cycles: u32) {
        let mut mask = self.apu.active_mask;
        if mask == 0 {
            return;
        }
        let mut min_edge = u32::MAX;
        while mask != 0 {
            let i = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let mut ch = self.apu.channels[i];
            let period = ch.period.max(2);
            let total_acc = u64::from(ch.timer_acc) + u64::from(cycles);
            let steps = total_acc / u64::from(period);
            ch.timer_acc = (total_acc % u64::from(period)) as u32;
            if steps > 0 {
                match ch.format() {
                    fmt @ (0 | 1) => {
                        let stride = if fmt == 0 { 1u64 } else { 2u64 };
                        let total_bytes = u64::from(ch.total_bytes());
                        let pos = u64::from(ch.cursor).saturating_add(steps.saturating_mul(stride));
                        if pos >= total_bytes {
                            match ch.repeat_mode() {
                                1 | 3 => {
                                    let loop_start = u64::from(ch.loop_start_bytes());
                                    let loop_len = total_bytes.saturating_sub(loop_start).max(stride);
                                    let rel = (pos - loop_start) % loop_len;
                                    ch.cursor = (loop_start + rel) as u32;
                                }
                                _ => {
                                    ch.active = false;
                                    ch.cnt &= !(1 << 31);
                                    ch.timer_acc = 0;
                                    if ch.cnt & (1 << 15) != 0 {
                                        ch.held = true;
                                    } else {
                                        ch.sample = 0;
                                    }
                                }
                            }
                        } else {
                            ch.cursor = pos as u32;
                        }
                        if ch.active {
                            let addr = ch.sad.wrapping_add(ch.cursor);
                            ch.sample = if fmt == 0 {
                                (self.read_byte_arm7(addr) as i8 as i16) << 8
                            } else {
                                self.read_halfword_arm7(addr) as i16
                            };
                        }
                    }
                    3 if i < 14 => {
                        if i >= 8 {
                            let phase = (u64::from(ch.psg_phase) + steps) & 7;
                            ch.psg_phase = phase as u8;
                            let duty = ((ch.cnt >> 24) & 7) as u8;
                            ch.sample = if duty == 7 || (phase as u8) < 7 - duty { -0x7FFF } else { 0x7FFF };
                        }
                    }
                    2 => {
                        let bounded = steps.min(4096);
                        let main_ram_ok = (ch.sad >> 24) == 0x02;
                        let total_bytes = ch.total_bytes();
                        let loop_start = ch.loop_start_bytes();
                        let repeat = matches!(ch.repeat_mode(), 1 | 3);
                        for _ in 0..bounded {
                            let addr = ch.sad.wrapping_add(ch.cursor);
                            let b = if main_ram_ok {
                                self.main_ram[(addr as usize) & (MAIN_RAM_BYTES - 1)]
                            } else {
                                self.read_byte_arm7(addr)
                            };
                            let nib = if ch.adpcm_high { ch.cursor += 1; b >> 4 } else { b & 0xF };
                            ch.adpcm_high = !ch.adpcm_high;
                            ch.adpcm_decode(nib);
                            if ch.cursor == loop_start && !ch.adpcm_high {
                                ch.adpcm_loop_val = ch.adpcm_val;
                                ch.adpcm_loop_idx = ch.adpcm_idx;
                            }
                            if ch.cursor >= total_bytes {
                                if repeat {
                                    ch.cursor = loop_start;
                                    ch.adpcm_val = ch.adpcm_loop_val;
                                    ch.adpcm_idx = ch.adpcm_loop_idx;
                                    ch.adpcm_high = false;
                                } else {
                                    ch.active = false;
                                    ch.cnt &= !(1 << 31);
                                    ch.timer_acc = 0;
                                    if ch.cnt & (1 << 15) != 0 {
                                        ch.held = true;
                                    } else {
                                        ch.sample = 0;
                                    }
                                    break;
                                }
                            }
                        }
                    }
                    _ => {
                        let bounded = steps.min(4096);
                        for _ in 0..bounded {
                            ch.psg_step(i);
                        }
                    }
                }
            }
            self.apu.channels[i] = ch;
            self.apu.sync_channel_mix(i);
            if ch.active {
                let rem = period.saturating_sub(ch.timer_acc);
                if rem < min_edge {
                    min_edge = rem;
                }
            }
        }
        self.apu.next_edge = min_edge;
    }

    fn apu_advance_channels(&mut self, cycles: u32) {
        let mut mask = self.apu.active_mask;
        let mut min_edge = u32::MAX;
        while mask != 0 {
            let i = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let (period, new_acc, hit) = {
                let ch = &mut self.apu.channels[i];
                let period = ch.period.max(2);
                let acc = ch.timer_acc.saturating_add(cycles);
                if acc < period {
                    ch.timer_acc = acc;
                    (period, acc, false)
                } else {
                    ch.timer_acc = acc;
                    (period, acc, true)
                }
            };
            if !hit {
                let rem = period - new_acc;
                if rem < min_edge {
                    min_edge = rem;
                }
                continue;
            }
            let mut ch = self.apu.channels[i];
            while ch.timer_acc >= period {
                ch.timer_acc -= period;
                self.apu_step_channel(i, &mut ch);
                if !ch.active {
                    ch.timer_acc = 0;
                    break;
                }
            }
            self.apu.channels[i] = ch;
            self.apu.sync_channel_mix(i);
            if ch.active {
                let rem = period.saturating_sub(ch.timer_acc);
                if rem < min_edge {
                    min_edge = rem;
                }
            }
        }
        self.apu.next_edge = min_edge;
    }

    fn apu_step_channel(&self, i: usize, ch: &mut NdsChannel) {
        match ch.format() {
            0 => {
                ch.sample = (self.read_byte_arm7(ch.sad.wrapping_add(ch.cursor)) as i8 as i16) << 8;
                ch.cursor += 1;
            }
            1 => {
                ch.sample = self.read_halfword_arm7(ch.sad.wrapping_add(ch.cursor)) as i16;
                ch.cursor += 2;
            }
            2 => {
                let b = self.read_byte_arm7(ch.sad.wrapping_add(ch.cursor));
                let nib = if ch.adpcm_high { ch.cursor += 1; b >> 4 } else { b & 0xF };
                ch.adpcm_high = !ch.adpcm_high;
                ch.adpcm_decode(nib);
                if ch.cursor == ch.loop_start_bytes() && !ch.adpcm_high {
                    ch.adpcm_loop_val = ch.adpcm_val;
                    ch.adpcm_loop_idx = ch.adpcm_idx;
                }
            }
            _ => {
                ch.psg_step(i);
                return;
            }
        }
        if ch.cursor >= ch.total_bytes() {
            match ch.repeat_mode() {
                1 | 3 => {
                    ch.cursor = ch.loop_start_bytes();
                    if ch.format() == 2 {
                        ch.adpcm_val = ch.adpcm_loop_val;
                        ch.adpcm_idx = ch.adpcm_loop_idx;
                        ch.adpcm_high = false;
                    }
                }
                _ => {
                    ch.active = false;
                    ch.cnt &= !(1 << 31);
                    if ch.cnt & (1 << 15) != 0 {
                        ch.held = true;
                    } else {
                        ch.sample = 0;
                    }
                }
            }
        }
    }

    // --- DMA Engine (Immediate, VBlank, HBlank, Gamecard, GXFIFO) ---
    #[inline]
    fn resolve_arm9_ram_span(&self, addr: u32, byte_len: u32) -> Option<(u8, usize, usize)> {
        let len = byte_len as usize;
        if self.in_itcm_arm9(addr) {
            let off = (addr.wrapping_sub(self.itcm_win.base) as usize) % ITCM_BYTES;
            return off.checked_add(len).filter(|&e| e <= ITCM_BYTES).map(|e| (0, off, e));
        }
        if self.in_dtcm_arm9(addr) {
            let off = (addr.wrapping_sub(self.dtcm_win.base) as usize) % DTCM_BYTES;
            return off.checked_add(len).filter(|&e| e <= DTCM_BYTES).map(|e| (1, off, e));
        }
        if (addr >> 24) == 0x02 {
            let off = (addr as usize) & (MAIN_RAM_BYTES - 1);
            return off.checked_add(len).filter(|&e| e <= MAIN_RAM_BYTES).map(|e| (2, off, e));
        }
        None
    }

    #[inline]
    fn resolve_arm7_ram_span(&self, addr: u32, byte_len: u32) -> Option<(u8, usize, usize)> {
        let len = byte_len as usize;
        match addr >> 24 {
            0x02 => {
                let off = (addr as usize) & (MAIN_RAM_BYTES - 1);
                off.checked_add(len).filter(|&e| e <= MAIN_RAM_BYTES).map(|e| (2, off, e))
            }
            0x03 if (addr & 0x00FF_FFFF) >= 0x80_0000 => {
                let off = (addr as usize) & (ARM7_WRAM_BYTES - 1);
                off.checked_add(len).filter(|&e| e <= ARM7_WRAM_BYTES).map(|e| (3, off, e))
            }
            _ => None,
        }
    }

    #[inline]
    fn update_dma_mask(&mut self, arm9: bool, ch: usize) {
        let base = 0xB0 + ch * 0x0C;
        let cnt = read_io_u32(if arm9 { &self.arm9_io } else { &self.arm7_io }, base + 8);
        let bit = 1u8 << (if arm9 { ch } else { 4 + ch });
        let enabled = (cnt & 0x8000_0000) != 0;
        let timing = (cnt >> 27) & 7;
        if enabled && timing == 1 {
            self.vblank_dma_mask |= bit;
        } else {
            self.vblank_dma_mask &= !bit;
        }
        if arm9 {
            if enabled && timing == 2 {
                self.hblank_dma_mask |= bit;
            } else {
                self.hblank_dma_mask &= !bit;
            }
        }
    }

    fn rebuild_dma_masks(&mut self) {
        self.hblank_dma_mask = 0;
        self.vblank_dma_mask = 0;
        for ch in 0..4 {
            self.update_dma_mask(true, ch);
            self.update_dma_mask(false, ch);
        }
    }

    fn run_dma_transfer(&mut self, arm9: bool, ch: usize, cnt: u32, timing: u32) {
        let (mask, max) = if arm9 {
            (0x001F_FFFF, 0x0020_0000)
        } else if ch == 3 {
            (0xFFFF, 0x1_0000)
        } else {
            (0x3FFF, 0x4000)
        };
        let word = (cnt & 0x0400_0000) != 0;
        let dst_ctl = (cnt >> 21) & 0x3;
        let src_ctl = (cnt >> 23) & 0x3;
        let mut count = cnt & mask;
        if count == 0 {
            count = max;
        }
        let mut src = if arm9 { self.dma9_internal_src[ch] } else { self.dma7_internal_src[ch] };
        let mut dst = if arm9 { self.dma9_internal_dst[ch] } else { self.dma7_internal_dst[ch] };
        let step = if word { 4u32 } else { 2u32 };
        let byte_len = count.saturating_mul(step);

        // Fast-path 1: ARM9 GXFIFO burst (timing=7 or immediate, 32-bit, src inc, dst fixed).
        let mut did_fast = false;
        if arm9 && word && src_ctl == 0 && dst_ctl == 2 && (0x0400_0400..0x0400_0440).contains(&dst) {
            if let Some((kind, off, end)) = self.resolve_arm9_ram_span(src, byte_len) {
                let NdsMmu { main_ram, dtcm, itcm, gx, vram, gx_raster_enabled, has_3d_activity, .. } = self;
                let slice: &[u8] = match kind {
                    0 => &itcm[off..end],
                    1 => &dtcm[off..end],
                    _ => &main_ram[off..end],
                };
                for chunk in slice.chunks_exact(4) {
                    gx.push_fifo_word(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                    if gx.engine.swap_pending {
                        gx.engine.swap_buffers(vram, *gx_raster_enabled);
                    }
                }
                *has_3d_activity = true;
                self.maybe_raise_gxfifo_irq();
                src = src.wrapping_add(byte_len);
                did_fast = true;
            }
        }

        // Fast-path 2: non-overlapping contiguous RAM -> RAM (zero heap allocation via split-borrow/copy_within).
        if !did_fast && src_ctl == 0 && dst_ctl == 0 {
            let src_end = src.wrapping_add(byte_len);
            let dst_end = dst.wrapping_add(byte_len);
            let overlaps = (src < dst_end && dst < src_end) || (src == dst);
            if !overlaps {
                let src_span = if arm9 {
                    self.resolve_arm9_ram_span(src, byte_len)
                } else {
                    self.resolve_arm7_ram_span(src, byte_len)
                };
                let dst_span = if arm9 {
                    self.resolve_arm9_ram_span(dst, byte_len)
                } else {
                    self.resolve_arm7_ram_span(dst, byte_len)
                };
                if let (Some((sk, so, se)), Some((dk, doff, dend))) = (src_span, dst_span) {
                    let len = se - so;
                    match (sk, dk) {
                        (0, 0) => self.itcm.copy_within(so..se, doff),
                        (1, 1) => self.dtcm.copy_within(so..se, doff),
                        (2, 2) => self.main_ram.copy_within(so..se, doff),
                        (3, 3) => self.arm7_wram.copy_within(so..se, doff),
                        _ => {
                            let NdsMmu { main_ram, itcm, dtcm, arm7_wram, .. } = self;
                            match (sk, dk) {
                                (0, 1) => dtcm[doff..dend].copy_from_slice(&itcm[so..se]),
                                (0, 2) => main_ram[doff..dend].copy_from_slice(&itcm[so..se]),
                                (0, 3) => arm7_wram[doff..dend].copy_from_slice(&itcm[so..se]),
                                (1, 0) => itcm[doff..dend].copy_from_slice(&dtcm[so..se]),
                                (1, 2) => main_ram[doff..dend].copy_from_slice(&dtcm[so..se]),
                                (1, 3) => arm7_wram[doff..dend].copy_from_slice(&dtcm[so..se]),
                                (2, 0) => itcm[doff..dend].copy_from_slice(&main_ram[so..se]),
                                (2, 1) => dtcm[doff..dend].copy_from_slice(&main_ram[so..se]),
                                (2, 3) => arm7_wram[doff..dend].copy_from_slice(&main_ram[so..se]),
                                (3, 0) => itcm[doff..dend].copy_from_slice(&arm7_wram[so..se]),
                                (3, 1) => dtcm[doff..dend].copy_from_slice(&arm7_wram[so..se]),
                                _ => main_ram[doff..dend].copy_from_slice(&arm7_wram[so..se]),
                            }
                        }
                    }
                    match dk {
                        0 => self.dirty_range(CODE_PAGES_MAIN, doff, len),
                        2 => self.dirty_range(0, doff, len),
                        3 => self.dirty_range(CODE_PAGES_MAIN + CODE_PAGES_ITCM, doff, len),
                        _ => {}
                    }
                    src = src.wrapping_add(byte_len);
                    dst = dst.wrapping_add(byte_len);
                    did_fast = true;
                } else if arm9 {
                    // Fast-path 3: ARM9 contiguous RAM -> Palette / single VRAM bank slice / OAM (bumps VRAM version once).
                    if let Some((sk, so, se)) = src_span {
                        let NdsMmu { main_ram, itcm, dtcm, palette_ram, vram, oam, .. } = self;
                        let s: &[u8] = match sk {
                            0 => &itcm[so..se],
                            1 => &dtcm[so..se],
                            _ => &main_ram[so..se],
                        };
                        let copied = match dst >> 24 {
                            0x05 => {
                                let off = (dst as usize) & 0xFFF;
                                if let Some(d) = off.checked_add(s.len()).and_then(|e| palette_ram.get_mut(off..e)) {
                                    d.copy_from_slice(s);
                                    true
                                } else { false }
                            }
                            0x06 => {
                                if let Some(d) = vram.write_slice_mut(dst & 0x00FF_FFFF, s.len()) {
                                    d.copy_from_slice(s);
                                    true
                                } else { false }
                            }
                            0x07 => {
                                let off = (dst as usize) & 0x7FF;
                                if let Some(d) = off.checked_add(s.len()).and_then(|e| oam.get_mut(off..e)) {
                                    d.copy_from_slice(s);
                                    true
                                } else { false }
                            }
                            _ => false,
                        };
                        if copied {
                            src = src.wrapping_add(byte_len);
                            dst = dst.wrapping_add(byte_len);
                            did_fast = true;
                        }
                    }
                }
            }
        }

        if !did_fast {
            for _ in 0..count {
                if word {
                    let v = match (arm9, src) {
                        (true, 0x0410_0000) => self.read_ipc_fifo_rx_arm9(),
                        (false, 0x0410_0000) => self.read_ipc_fifo_rx_arm7(),
                        (_, 0x0410_0010) => self.gamecard_read_data(arm9),
                        (true, _) => self.read_word_arm9(src),
                        (false, _) => self.read_word_arm7(src),
                    };
                    match (arm9, dst) {
                        (true, 0x0400_0188) => self.write_ipc_fifo_tx_arm9(v),
                        (false, 0x0400_0188) => self.write_ipc_fifo_tx_arm7(v),
                        (true, _) => self.write_word_arm9(dst, v),
                        (false, _) => self.write_word_arm7(dst, v),
                    }
                } else if arm9 {
                    let v = self.read_halfword_arm9(src);
                    self.write_halfword_arm9(dst, v);
                } else {
                    let v = self.read_halfword_arm7(src);
                    self.write_halfword_arm7(dst, v);
                }
                src = match src_ctl { 1 => src.wrapping_sub(step), 2 => src, _ => src.wrapping_add(step) };
                dst = match dst_ctl { 1 => dst.wrapping_sub(step), 2 => dst, _ => dst.wrapping_add(step) };
            }
        }

        if arm9 {
            self.dma9_internal_src[ch] = src;
            if dst_ctl == 3 {
                let base = 0xB0 + ch * 0x0C;
                self.dma9_internal_dst[ch] = read_io_u32(&self.arm9_io, base + 4) & 0x0FFF_FFFF;
            } else {
                self.dma9_internal_dst[ch] = dst;
            }
        } else {
            self.dma7_internal_src[ch] = src;
            if dst_ctl == 3 {
                let base = 0xB0 + ch * 0x0C;
                self.dma7_internal_dst[ch] = read_io_u32(&self.arm7_io, base + 4) & 0x0FFF_FFFF;
            } else {
                self.dma7_internal_dst[ch] = dst;
            }
        }

        let repeat = (cnt & (1 << 25)) != 0 && timing != 0;
        if !repeat {
            let base = 0xB0 + ch * 0x0C;
            let io = if arm9 { &mut self.arm9_io } else { &mut self.arm7_io };
            write_io_u32(io, base + 8, cnt & !0x8000_0000);
            self.update_dma_mask(arm9, ch);
        }
        if (cnt & 0x4000_0000) != 0 {
            if arm9 { self.trigger_interrupt_arm9(1 << (8 + ch)); }
            else { self.trigger_interrupt_arm7(1 << (8 + ch)); }
        }
    }

    fn on_dma_enable(&mut self, arm9: bool, ch: usize) {
        let base = 0xB0 + ch * 0x0C;
        let (sad, dad, cnt) = {
            let io = if arm9 { &self.arm9_io } else { &self.arm7_io };
            (read_io_u32(io, base) & 0x0FFF_FFFF, read_io_u32(io, base + 4) & 0x0FFF_FFFF, read_io_u32(io, base + 8))
        };
        if cnt & 0x8000_0000 == 0 {
            self.update_dma_mask(arm9, ch);
            return;
        }
        if arm9 {
            self.dma9_internal_src[ch] = sad;
            self.dma9_internal_dst[ch] = dad;
        } else {
            self.dma7_internal_src[ch] = sad;
            self.dma7_internal_dst[ch] = dad;
        }
        self.update_dma_mask(arm9, ch);
        let timing = (cnt >> 27) & 0x7;
        if timing == 0 || (arm9 && timing == 7) {
            self.run_dma_transfer(arm9, ch, cnt, timing);
        } else if arm9 && timing == 5 {
            self.service_gamecard_dma_arm9();
        }
    }

    pub(crate) fn trigger_vblank_dma(&mut self) {
        let mut mask = self.vblank_dma_mask;
        if mask == 0 {
            return;
        }
        while mask != 0 {
            let bit = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let (arm9, ch) = if bit < 4 { (true, bit) } else { (false, bit - 4) };
            let base = 0xB0 + ch * 0x0C;
            let cnt = read_io_u32(if arm9 { &self.arm9_io } else { &self.arm7_io }, base + 8);
            if cnt & 0x8000_0000 != 0 && ((cnt >> 27) & 7) == 1 {
                self.run_dma_transfer(arm9, ch, cnt, 1);
            }
        }
    }

    pub(crate) fn trigger_hblank_dma(&mut self) {
        let mut mask = self.hblank_dma_mask;
        if mask == 0 {
            return;
        }
        while mask != 0 {
            let ch = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let base = 0xB0 + ch * 0x0C;
            let cnt = read_io_u32(&self.arm9_io, base + 8);
            if cnt & 0x8000_0000 != 0 && ((cnt >> 27) & 7) == 2 {
                self.run_dma_transfer(true, ch, cnt, 2);
            }
        }
    }

    fn service_gamecard_dma_arm9(&mut self) {
        if self.gamecard.bytes_left == 0 || self.gamecard.fill.is_some() {
            return;
        }
        for ch in 0..4usize {
            let base = 0xB0 + ch * 0x0C;
            let cnt = read_io_u32(&self.arm9_io, base + 8);
            if cnt & 0x8000_0000 == 0 || ((cnt >> 27) & 7) != 5 {
                continue;
            }
            if (cnt & 0x0400_0000) == 0 {
                return;
            }
            let sad = read_io_u32(&self.arm9_io, base) & 0x0FFF_FFFF;
            let dst_ctl = (cnt >> 21) & 3;
            let mut dst = self.dma9_internal_dst[ch];
            let mut guard = 0x4000u32;
            while self.gamecard.bytes_left > 0 && guard > 0 {
                guard -= 1;
                let v = if sad == 0x0410_0010 { self.gamecard_read_data(true) } else { self.read_word_arm9(sad) };
                self.write_word_arm9(dst, v);
                dst = match dst_ctl { 1 => dst.wrapping_sub(4), 2 => dst, _ => dst.wrapping_add(4) };
            }
            self.dma9_internal_dst[ch] = dst;
            if cnt & (1 << 25) == 0 {
                write_io_u32(&mut self.arm9_io, base + 8, cnt & !0x8000_0000);
                if cnt & 0x4000_0000 != 0 {
                    self.trigger_interrupt_arm9(1 << (8 + ch));
                }
            }
            return;
        }
    }

    // --- Gamecard ---
    pub(crate) fn gamecard_chip_id_for_len(rom_len: usize) -> u32 {
        let mut id = 0x0000_00C2u32;
        let len = rom_len as u32;
        if (0x0010_0000..=0x0800_0000).contains(&len) {
            id |= (len >> 20).wrapping_sub(1) << 8;
        } else if len > 0x0800_0000 {
            id |= 0x100u32.wrapping_sub(len >> 28) << 8;
        }
        id
    }

    fn start_gamecard_block(&mut self, arm9: bool) {
        let (romctrl, cmd) = {
            let io = if arm9 { &self.arm9_io } else { &self.arm7_io };
            let mut c = [0u8; 8];
            c.copy_from_slice(&io[0x1A8..0x1B0]);
            (read_io_u32(io, 0x1A4), c)
        };
        let block = match (romctrl >> 24) & 7 {
            0 => 0,
            7 => 4,
            n => 0x100u32 << n,
        };
        let (src, fill) = match cmd[0] {
            0x00 => (0, None), // Get header
            0xB7 => (u32::from_be_bytes([cmd[1], cmd[2], cmd[3], cmd[4]]), None),
            0x90 | 0xB8 => (0, Some(Self::gamecard_chip_id_for_len(self.rom.len()))),
            _ => (0, Some(0xFFFF_FFFF)),
        };
        self.gamecard.src = src;
        self.gamecard.bytes_left = block;
        self.gamecard.fill = fill;
        let rc = if block == 0 { romctrl & !((1 << 31) | (1 << 23)) } else { romctrl | (1 << 23) };
        let io = if arm9 { &mut self.arm9_io } else { &mut self.arm7_io };
        write_io_u32(io, 0x1A4, rc);
    }

    pub fn gamecard_read_data(&mut self, arm9: bool) -> u32 {
        if self.gamecard.bytes_left == 0 {
            return 0;
        }
        let word = match self.gamecard.fill {
            Some(w) => w,
            None => {
                let a = self.gamecard.src as usize;
                let b = |o: usize| a.checked_add(o).and_then(|i| self.rom.get(i)).copied().unwrap_or(0xFF);
                u32::from_le_bytes([b(0), b(1), b(2), b(3)])
            }
        };
        self.gamecard.src = self.gamecard.src.wrapping_add(4);
        self.gamecard.bytes_left = self.gamecard.bytes_left.saturating_sub(4);
        if self.gamecard.bytes_left == 0 {
            let io = if arm9 { &mut self.arm9_io } else { &mut self.arm7_io };
            let rc = read_io_u32(io, 0x1A4) & !((1 << 31) | (1 << 23));
            write_io_u32(io, 0x1A4, rc);
            let auxcnt = u16::from_le_bytes([io[0x1A0], io[0x1A1]]);
            if auxcnt & (1 << 14) != 0 {
                if arm9 { self.trigger_interrupt_arm9(1 << 19); }
                else { self.trigger_interrupt_arm7(1 << 19); }
            }
        }
        word
    }

    pub fn set_vcount(&mut self, val: u16) {
        let bytes = val.to_le_bytes();
        self.arm9_io[6..8].copy_from_slice(&bytes);
        self.arm7_io[6..8].copy_from_slice(&bytes);
    }

    // --- IPC (Unified ARM9/ARM7 Helpers) ---
    fn read_ipcsync(&self, arm9: bool) -> u16 {
        let (rx, tx, irq_en) = if arm9 {
            (self.ipc.arm7_to_arm9_sync, self.ipc.arm9_to_arm7_sync, self.ipc.arm9_sync_irq_enable)
        } else {
            (self.ipc.arm9_to_arm7_sync, self.ipc.arm7_to_arm9_sync, self.ipc.arm7_sync_irq_enable)
        };
        u16::from(rx & 0xF) | (u16::from(tx & 0xF) << 8) | if irq_en { 1 << 14 } else { 0 }
    }

    fn write_ipcsync(&mut self, arm9: bool, val: u16) {
        self.ipc_yield = true;
        let data = ((val >> 8) & 0xF) as u8;
        let en = (val & (1 << 14)) != 0;
        let partner_en = if arm9 {
            self.ipc.arm9_to_arm7_sync = data;
            self.ipc.arm9_sync_irq_enable = en;
            self.ipc.arm7_sync_irq_enable
        } else {
            self.ipc.arm7_to_arm9_sync = data;
            self.ipc.arm7_sync_irq_enable = en;
            self.ipc.arm9_sync_irq_enable
        };
        if (val & (1 << 13)) != 0 && partner_en {
            if arm9 { self.trigger_interrupt_arm7(1 << 16); }
            else { self.trigger_interrupt_arm9(1 << 16); }
        }
    }

    fn read_ipc_fifo_cnt(&self, arm9: bool) -> u16 {
        let (ctrl, tx, rx) = if arm9 {
            (self.ipc.fifo_control_arm9, &self.ipc.fifo_9to7, &self.ipc.fifo_7to9)
        } else {
            (self.ipc.fifo_control_arm7, &self.ipc.fifo_7to9, &self.ipc.fifo_9to7)
        };
        let mut cnt = ctrl & 0xC404;
        if tx.is_empty() { cnt |= 1 << 0; }
        if tx.len() >= 16 { cnt |= 1 << 1; }
        if rx.is_empty() { cnt |= 1 << 8; }
        if rx.len() >= 16 { cnt |= 1 << 9; }
        cnt
    }

    fn write_ipc_fifo_cnt(&mut self, arm9: bool, val: u16) {
        let (ctrl, tx) = if arm9 {
            (&mut self.ipc.fifo_control_arm9, &mut self.ipc.fifo_9to7)
        } else {
            (&mut self.ipc.fifo_control_arm7, &mut self.ipc.fifo_7to9)
        };
        *ctrl = (*ctrl & !0x8404) | (val & 0x8404);
        if (val & (1 << 3)) != 0 || (val & (1 << 15)) == 0 {
            tx.clear();
        }
        if (val & (1 << 14)) != 0 || (val & (1 << 15)) == 0 {
            *ctrl &= !(1 << 14);
        }
    }

    fn write_ipc_fifo_tx(&mut self, arm9: bool, val: u32) {
        let (tx_ctrl, rx_ctrl, tx) = if arm9 {
            (&mut self.ipc.fifo_control_arm9, self.ipc.fifo_control_arm7, &mut self.ipc.fifo_9to7)
        } else {
            (&mut self.ipc.fifo_control_arm7, self.ipc.fifo_control_arm9, &mut self.ipc.fifo_7to9)
        };
        if (*tx_ctrl & (1 << 15)) == 0 {
            return;
        }
        if tx.len() >= 16 {
            *tx_ctrl |= 1 << 14;
            return;
        }
        let was_empty = tx.is_empty();
        tx.push(val);
        if was_empty && (rx_ctrl & (1 << 10)) != 0 {
            if arm9 { self.trigger_interrupt_arm7(1 << 18); }
            else { self.trigger_interrupt_arm9(1 << 18); }
        }
    }

    fn read_ipc_fifo_rx(&mut self, arm9: bool) -> u32 {
        let (rx_ctrl, tx_ctrl, rx) = if arm9 {
            (&mut self.ipc.fifo_control_arm9, self.ipc.fifo_control_arm7, &mut self.ipc.fifo_7to9)
        } else {
            (&mut self.ipc.fifo_control_arm7, self.ipc.fifo_control_arm9, &mut self.ipc.fifo_9to7)
        };
        if (*rx_ctrl & (1 << 15)) == 0 {
            return 0;
        }
        let val = match rx.pop() {
            Some(v) => v,
            None => {
                *rx_ctrl |= 1 << 14;
                return 0;
            }
        };
        let now_empty = rx.is_empty();
        if now_empty && (tx_ctrl & (1 << 2)) != 0 {
            if arm9 { self.trigger_interrupt_arm7(1 << 17); }
            else { self.trigger_interrupt_arm9(1 << 17); }
        }
        val
    }

    pub fn read_ipcsync_arm9(&self) -> u16 { self.read_ipcsync(true) }
    pub fn write_ipcsync_arm9(&mut self, val: u16) { self.write_ipcsync(true, val); }
    pub fn read_ipcsync_arm7(&self) -> u16 { self.read_ipcsync(false) }
    pub fn write_ipcsync_arm7(&mut self, val: u16) { self.write_ipcsync(false, val); }
    pub fn read_ipc_fifo_cnt_arm9(&self) -> u16 { self.read_ipc_fifo_cnt(true) }
    pub fn write_ipc_fifo_cnt_arm9(&mut self, val: u16) { self.write_ipc_fifo_cnt(true, val); }
    pub fn read_ipc_fifo_cnt_arm7(&self) -> u16 { self.read_ipc_fifo_cnt(false) }
    pub fn write_ipc_fifo_cnt_arm7(&mut self, val: u16) { self.write_ipc_fifo_cnt(false, val); }
    pub fn write_ipc_fifo_tx_arm9(&mut self, val: u32) { self.write_ipc_fifo_tx(true, val); }
    pub fn read_ipc_fifo_rx_arm9(&mut self) -> u32 { self.read_ipc_fifo_rx(true) }
    pub fn write_ipc_fifo_tx_arm7(&mut self, val: u32) { self.write_ipc_fifo_tx(false, val); }
    pub fn read_ipc_fifo_rx_arm7(&mut self) -> u32 { self.read_ipc_fifo_rx(false) }

    // --- Byte Memory Accessors ---
    pub fn read_byte_arm9(&self, addr: u32) -> u8 {
        if !self.tcm_overlaps_main_cached && (addr >> 24) == 0x02 {
            return self.main_ram[(addr as usize) & (MAIN_RAM_BYTES - 1)];
        }
        if self.in_itcm_arm9(addr) {
            return self.itcm[(addr.wrapping_sub(self.itcm_win.base) as usize) % ITCM_BYTES];
        }
        if self.in_dtcm_arm9(addr) {
            return self.dtcm[(addr.wrapping_sub(self.dtcm_win.base) as usize) % DTCM_BYTES];
        }
        match addr >> 24 {
            0x00 | 0xFF => self.arm9_bios[(addr as usize) & 0x3FFF],
            0x02 => self.main_ram[(addr as usize) & (MAIN_RAM_BYTES - 1)],
            0x03 => self.read_shared_wram_arm9(addr & 0x00FF_FFFF),
            0x04 => self.read_io_byte_arm9(addr & 0x00FF_FFFF),
            0x05 => self.palette_ram[(addr as usize) & 0xFFF],
            0x06 => {
                let off = addr & 0x00FF_FFFF;
                if (0x800000..=0x8A3FFF).contains(&off) { self.vram.read_lcdc(off - 0x800000) }
                else if off < 0x200000 { self.vram.read_bg_a(off) }
                else if off < 0x400000 { self.vram.read_bg_b(off - 0x200000) }
                else if off < 0x600000 { self.vram.read_obj_a(off - 0x400000) }
                else if off < 0x800000 { self.vram.read_obj_b(off - 0x600000) }
                else { 0 }
            }
            0x07 => self.oam[(addr as usize) & 0x7FF],
            _ => 0,
        }
    }

    fn read_io_byte_arm9(&self, offset: u32) -> u8 {
        match offset {
            0x000004 | 0x000005 => self.arm9_io[offset as usize],
            0x000100..=0x00010F => self.timers9.read_byte(offset - 0x100),
            0x000130 | 0x000131 => (self.get_keyinput() >> ((offset & 1) * 8)) as u8,
            0x000180 | 0x000181 => (self.read_ipcsync(true) >> ((offset & 1) * 8)) as u8,
            0x000184 | 0x000185 => (self.read_ipc_fifo_cnt(true) >> ((offset & 1) * 8)) as u8,
            0x0001A0..=0x0001A3 => self.read_auxspi_byte(true, offset),
            0x000208..=0x00020B => (self.arm9_ime >> ((offset & 3) * 8)) as u8,
            0x000210..=0x000213 => (self.arm9_ie >> ((offset & 3) * 8)) as u8,
            0x000214..=0x000217 => (self.arm9_if >> ((offset & 3) * 8)) as u8,
            0x000240..=0x000246 => self.vram.banks[(offset - 0x240) as usize].control,
            0x000247 => self.wram_control,
            0x000248 | 0x000249 => self.vram.banks[(offset - 0x248 + 7) as usize].control,
            0x000280 => self.div_cnt as u8,
            0x000281 => ((self.div_cnt >> 8) as u8 & 0x3F) | if self.div_effective_denom() == 0 { 0x40 } else { 0 },
            0x000290..=0x000297 => (self.div_numer >> ((offset - 0x290) * 8)) as u8,
            0x000298..=0x00029F => (self.div_denom >> ((offset - 0x298) * 8)) as u8,
            0x0002A0..=0x0002A7 => (self.div_results().0 >> ((offset - 0x2A0) * 8)) as u8,
            0x0002A8..=0x0002AF => (self.div_results().1 >> ((offset - 0x2A8) * 8)) as u8,
            0x0002B0 => self.sqrt_cnt as u8,
            0x0002B1 => (self.sqrt_cnt >> 8) as u8 & 0x7F,
            0x0002B4..=0x0002B7 => (self.sqrt_result() >> ((offset - 0x2B4) * 8)) as u8,
            0x0002B8..=0x0002BF => (self.sqrt_param >> ((offset - 0x2B8) * 8)) as u8,
            0x000600 => u8::from(self.gx.engine.box_test_ok) << 1,
            0x000601 | 0x000602 => 0,
            0x000603 => 0x06 | (self.arm9_io[0x603] & 0xC0),
            0x000604..=0x000607 => {
                let (polys, verts) = self.gx.engine.ram_count();
                let w = u32::from(polys) | (u32::from(verts) << 16);
                (w >> ((offset & 3) * 8)) as u8
            }
            0x000620..=0x00062F => {
                let w = self.gx.engine.pos_result[((offset - 0x620) / 4) as usize];
                (w >> ((offset & 3) * 8)) as u8
            }
            0x000630..=0x000635 => {
                let hw = self.gx.engine.vec_result[((offset - 0x630) / 2) as usize];
                (hw >> ((offset & 1) * 8)) as u8
            }
            0x000640..=0x00067F => {
                let w = self.gx.engine.clipmtx_word(((offset - 0x640) / 4) as usize);
                (w >> ((offset & 3) * 8)) as u8
            }
            0x000680..=0x0006A3 => {
                let w = self.gx.engine.vecmtx_word(((offset - 0x680) / 4) as usize);
                (w >> ((offset & 3) * 8)) as u8
            }
            _ => self.arm9_io[(offset as usize) & 0x1FFF],
        }
    }

    pub fn write_byte_arm9(&mut self, addr: u32, val: u8) {
        if !self.tcm_overlaps_main_cached && (addr >> 24) == 0x02 {
            let idx = (addr as usize) & (MAIN_RAM_BYTES - 1);
            self.main_ram[idx] = val;
            self.dirty_range(0, idx, 1);
            return;
        }
        if self.in_itcm_arm9(addr) {
            let idx = (addr.wrapping_sub(self.itcm_win.base) as usize) % ITCM_BYTES;
            self.itcm[idx] = val;
            self.dirty_range(CODE_PAGES_MAIN, idx, 1);
            return;
        }
        if self.in_dtcm_arm9(addr) {
            let idx = (addr.wrapping_sub(self.dtcm_win.base) as usize) % DTCM_BYTES;
            self.dtcm[idx] = val;
            return;
        }
        match addr >> 24 {
            0x02 => {
                let idx = (addr as usize) & (MAIN_RAM_BYTES - 1);
                self.main_ram[idx] = val;
                self.dirty_range(0, idx, 1);
            }
            0x03 => self.write_shared_wram_arm9(addr & 0x00FF_FFFF, val),
            0x04 => self.write_io_byte_arm9(addr & 0x00FF_FFFF, val),
            0x05 => self.palette_ram[(addr as usize) & 0xFFF] = val,
            0x06 => {
                let off = addr & 0x00FF_FFFF;
                if (0x800000..=0x8A3FFF).contains(&off) { self.vram.write_lcdc(off - 0x800000, val); }
                else if off < 0x200000 { self.vram.write_bg_a(off, val); }
                else if off < 0x400000 { self.vram.write_bg_b(off - 0x200000, val); }
                else if off < 0x600000 { self.vram.write_obj_a(off - 0x400000, val); }
                else if off < 0x800000 { self.vram.write_obj_b(off - 0x600000, val); }
            }
            0x07 => {
                self.oam[(addr as usize) & 0x7FF] = val;
                self.oam_version = self.oam_version.wrapping_add(1);
            }
            _ => {}
        }
    }

    fn write_io_byte_arm9(&mut self, offset: u32, val: u8) {
        match offset {
            0x000004 => self.arm9_io[4] = (self.arm9_io[4] & !0xB8) | (val & 0xB8),
            0x000005 => self.arm9_io[5] = val,
            0x0000B0..=0x0000DF => {
                let old = self.arm9_io[offset as usize];
                self.arm9_io[offset as usize] = val;
                if matches!(offset, 0xBB | 0xC7 | 0xD3 | 0xDF) {
                    let ch = ((offset - 0xBB) / 0x0C) as usize;
                    if (val & 0x80) != 0 && (old & 0x80) == 0 {
                        self.on_dma_enable(true, ch);
                    } else {
                        self.update_dma_mask(true, ch);
                    }
                }
            }
            0x000100..=0x00010F => self.timers9.write_byte(offset - 0x100, val),
            0x000180 | 0x000181 => {
                let mut cur = self.read_ipcsync(true);
                set_byte_u16(&mut cur, offset & 1, val);
                self.write_ipcsync(true, cur);
            }
            0x000184 | 0x000185 => {
                let mut cur = self.read_ipc_fifo_cnt(true) & !(1 << 14);
                set_byte_u16(&mut cur, offset & 1, val);
                self.write_ipc_fifo_cnt(true, cur);
            }
            0x0001A0..=0x0001A3 => {
                self.write_auxspi_byte(true, offset, val);
            }
            0x0001A4..=0x0001A7 => {
                self.arm9_io[offset as usize] = val;
                if offset == 0x1A7 && (val & 0x80) != 0 {
                    self.start_gamecard_block(true);
                    self.service_gamecard_dma_arm9();
                }
            }
            0x000208..=0x00020B => set_byte_u32(&mut self.arm9_ime, offset & 3, val),
            0x000210..=0x000213 => set_byte_u32(&mut self.arm9_ie, offset & 3, val),
            0x000214..=0x000217 => {
                self.arm9_if &= !(u32::from(val) << ((offset & 3) * 8));
                if offset == 0x216 {
                    self.maybe_raise_gxfifo_irq();
                }
            }
            0x000240..=0x000246 => {
                let idx = (offset - 0x240) as usize;
                if self.vram.banks[idx].control != val {
                    self.vram.banks[idx].control = val;
                    self.vram.rebuild_luts();
                }
            }
            0x000247 => {
                if self.wram_control != val {
                    self.invalidate_all_code();
                }
                self.wram_control = val;
            }
            0x000248 | 0x000249 => {
                let idx = (offset - 0x248 + 7) as usize;
                if self.vram.banks[idx].control != val {
                    self.vram.banks[idx].control = val;
                    self.vram.rebuild_luts();
                }
            }
            0x000280 | 0x000281 => set_byte_u16(&mut self.div_cnt, offset & 1, val),
            0x000290..=0x000297 => {
                let sh = (offset - 0x290) * 8;
                self.div_numer = (self.div_numer & !(0xFFi64 << sh)) | (i64::from(val) << sh);
            }
            0x000298..=0x00029F => {
                let sh = (offset - 0x298) * 8;
                self.div_denom = (self.div_denom & !(0xFFi64 << sh)) | (i64::from(val) << sh);
            }
            0x0002B0 | 0x0002B1 => set_byte_u16(&mut self.sqrt_cnt, offset & 1, val),
            0x0002B8..=0x0002BF => {
                let sh = (offset - 0x2B8) * 8;
                self.sqrt_param = (self.sqrt_param & !(0xFFu64 << sh)) | (u64::from(val) << sh);
            }
            0x000400..=0x0005CB => {
                self.has_3d_activity = true;
                if let Some(slot) = self.arm9_io.get_mut(offset as usize) { *slot = val; }
                self.maybe_raise_gxfifo_irq();
            }
            0x000600..=0x000602 => {}
            0x000603 => {
                self.arm9_io[0x603] = val & 0xC0;
                self.gxfifo_irq_armed = (val & 0xC0) != 0;
                self.maybe_raise_gxfifo_irq();
            }
            _ => {
                self.arm9_io[(offset as usize) & 0x1FFF] = val;
            }
        }
    }

    pub fn read_byte_arm7(&self, addr: u32) -> u8 {
        match addr >> 24 {
            0x00 => self.arm7_bios[(addr as usize) & 0x3FFF],
            0x02 => self.main_ram[(addr as usize) & (MAIN_RAM_BYTES - 1)],
            0x03 => {
                let off = addr & 0x00FF_FFFF;
                if off < 0x80_0000 { self.read_shared_wram_arm7(off) }
                else { self.arm7_wram[(off as usize) & (ARM7_WRAM_BYTES - 1)] }
            }
            0x04 => self.read_io_byte_arm7(addr & 0x00FF_FFFF),
            0x06 => {
                let off = addr & 0x00FF_FFFF;
                for bank in [&self.vram.banks[2], &self.vram.banks[3]] {
                    if let Some(slot) = bank.arm7_window_slot(off) {
                        return bank.data[slot];
                    }
                }
                0
            }
            _ => 0,
        }
    }

    fn read_io_byte_arm7(&self, offset: u32) -> u8 {
        match offset {
            0x000004 | 0x000005 => self.arm7_io[offset as usize],
            0x000100..=0x00010F => self.timers7.read_byte(offset - 0x100),
            0x000130 | 0x000131 => (self.get_keyinput() >> ((offset & 1) * 8)) as u8,
            0x000136 | 0x000137 => (self.get_extkeyin() >> ((offset & 1) * 8)) as u8,
            0x000138 => self.rtc.read(),
            0x000180 | 0x000181 => (self.read_ipcsync(false) >> ((offset & 1) * 8)) as u8,
            0x000184 | 0x000185 => (self.read_ipc_fifo_cnt(false) >> ((offset & 1) * 8)) as u8,
            0x0001A0..=0x0001A3 => self.read_auxspi_byte(false, offset),
            0x0001C0 | 0x0001C1 => (self.spi.read_spicnt() >> ((offset & 1) * 8)) as u8,
            0x0001C2 | 0x0001C3 => (self.spi.read_spidata() >> ((offset & 1) * 8)) as u8,
            0x000208..=0x00020B => (self.arm7_ime >> ((offset & 3) * 8)) as u8,
            0x000210..=0x000213 => (self.arm7_ie >> ((offset & 3) * 8)) as u8,
            0x000214..=0x000217 => (self.arm7_if >> ((offset & 3) * 8)) as u8,
            0x000241 => self.wram_control,
            0x000400..=0x00051F => self.apu.read_reg(offset),
            _ => self.arm7_io[(offset as usize) & 0x1FFF],
        }
    }

    pub fn write_byte_arm7(&mut self, addr: u32, val: u8) {
        match addr >> 24 {
            0x02 => {
                let idx = (addr as usize) & (MAIN_RAM_BYTES - 1);
                self.main_ram[idx] = val;
                self.dirty_range(0, idx, 1);
            }
            0x03 => {
                let off = addr & 0x00FF_FFFF;
                if off < 0x80_0000 {
                    self.write_shared_wram_arm7(off, val);
                } else {
                    let idx = (off as usize) & (ARM7_WRAM_BYTES - 1);
                    self.arm7_wram[idx] = val;
                    self.dirty_range(CODE_PAGES_MAIN + CODE_PAGES_ITCM, idx, 1);
                }
            }
            0x04 => self.write_io_byte_arm7(addr & 0x00FF_FFFF, val),
            0x06 => {
                let off = addr & 0x00FF_FFFF;
                for i in [2usize, 3] {
                    if let Some(slot) = self.vram.banks[i].arm7_window_slot(off) {
                        self.vram.banks[i].data[slot] = val;
                        self.vram.banks[i].bump_version_at(slot);
                        break;
                    }
                }
            }
            _ => {}
        }
    }

    fn write_io_byte_arm7(&mut self, offset: u32, val: u8) {
        match offset {
            0x000004 => self.arm7_io[4] = (self.arm7_io[4] & !0xB8) | (val & 0xB8),
            0x000005 => self.arm7_io[5] = val,
            0x0000B0..=0x0000DF => {
                let old = self.arm7_io[offset as usize];
                self.arm7_io[offset as usize] = val;
                if matches!(offset, 0xBB | 0xC7 | 0xD3 | 0xDF) {
                    let ch = ((offset - 0xBB) / 0x0C) as usize;
                    if (val & 0x80) != 0 && (old & 0x80) == 0 {
                        self.on_dma_enable(false, ch);
                    } else {
                        self.update_dma_mask(false, ch);
                    }
                }
            }
            0x000100..=0x00010F => self.timers7.write_byte(offset - 0x100, val),
            0x000138 => self.rtc.write(val),
            0x000180 | 0x000181 => {
                let mut cur = self.read_ipcsync(false);
                set_byte_u16(&mut cur, offset & 1, val);
                self.write_ipcsync(false, cur);
            }
            0x000184 | 0x000185 => {
                let mut cur = self.read_ipc_fifo_cnt(false) & !(1 << 14);
                set_byte_u16(&mut cur, offset & 1, val);
                self.write_ipc_fifo_cnt(false, cur);
            }
            0x0001A0..=0x0001A3 => {
                self.write_auxspi_byte(false, offset, val);
            }
            0x0001A4..=0x0001AF => {
                self.arm7_io[offset as usize] = val;
                if offset == 0x1A7 && (val & 0x80) != 0 {
                    self.start_gamecard_block(false);
                }
            }
            0x0001C0 | 0x0001C1 => {
                let mut cur = self.spi.read_spicnt();
                set_byte_u16(&mut cur, offset & 1, val);
                self.spi.write_spicnt(cur);
            }
            0x0001C2 => {
                self.spi.write_spidata(u16::from(val));
                if (self.spi.spicnt & 0xC000) == 0xC000 {
                    self.trigger_interrupt_arm7(IF_ARM7_SPI);
                }
            }
            // High byte of SPIDATA is unused on retail 8-bit SPI transfers: update latch without re-clocking.
            0x0001C3 => {
                self.spi.spidata = (self.spi.spidata & 0x00FF) | (u16::from(val) << 8);
            }
            0x000208..=0x00020B => set_byte_u32(&mut self.arm7_ime, offset & 3, val),
            0x000210..=0x000213 => set_byte_u32(&mut self.arm7_ie, offset & 3, val),
            0x000214..=0x000217 => self.arm7_if &= !(u32::from(val) << ((offset & 3) * 8)),
            0x000400..=0x00051F => self.apu_write_byte(offset, val),
            _ => {
                self.arm7_io[(offset as usize) & 0x1FFF] = val;
            }
        }
    }

    // --- Contiguous Fast Paths (with safe post-bounds-check dirty marking) ---
    #[inline(always)]
    pub(crate) fn contiguous_arm9(&self, addr: u32, n: u32) -> Option<&[u8]> {
        let len = n as usize;
        if !self.tcm_overlaps_main_cached && (addr >> 24) == 0x02 {
            let off = (addr as usize) & (MAIN_RAM_BYTES - 1);
            return self.main_ram.get(off..off.checked_add(len)?);
        }
        if self.in_itcm_arm9(addr) {
            let off = (addr.wrapping_sub(self.itcm_win.base) as usize) % ITCM_BYTES;
            return self.itcm.get(off..off.checked_add(len)?);
        }
        if self.in_dtcm_arm9(addr) {
            let off = (addr.wrapping_sub(self.dtcm_win.base) as usize) % DTCM_BYTES;
            return self.dtcm.get(off..off.checked_add(len)?);
        }
        if (addr >> 24) == 0x02 {
            let off = (addr as usize) & (MAIN_RAM_BYTES - 1);
            return self.main_ram.get(off..off.checked_add(len)?);
        }
        None
    }

    #[inline]
    pub(crate) fn contiguous_arm7(&self, addr: u32, n: u32) -> Option<&[u8]> {
        let len = n as usize;
        match addr >> 24 {
            0x02 => {
                let off = (addr as usize) & (MAIN_RAM_BYTES - 1);
                self.main_ram.get(off..off.checked_add(len)?)
            }
            0x03 if (addr & 0x00FF_FFFF) >= 0x80_0000 => {
                let off = (addr as usize) & (ARM7_WRAM_BYTES - 1);
                self.arm7_wram.get(off..off.checked_add(len)?)
            }
            _ => None,
        }
    }

    #[inline(always)]
    pub(crate) fn contiguous_arm9_mut(&mut self, addr: u32, n: u32) -> Option<&mut [u8]> {
        let len = n as usize;
        if !self.tcm_overlaps_main_cached && (addr >> 24) == 0x02 {
            let off = (addr as usize) & (MAIN_RAM_BYTES - 1);
            let end = off.checked_add(len)?;
            if end > MAIN_RAM_BYTES { return None; }
            self.dirty_range(0, off, len);
            return self.main_ram.get_mut(off..end);
        }
        if self.in_itcm_arm9(addr) {
            let off = (addr.wrapping_sub(self.itcm_win.base) as usize) % ITCM_BYTES;
            let end = off.checked_add(len)?;
            if end > ITCM_BYTES { return None; }
            self.dirty_range(CODE_PAGES_MAIN, off, len);
            return self.itcm.get_mut(off..end);
        }
        if self.in_dtcm_arm9(addr) {
            let off = (addr.wrapping_sub(self.dtcm_win.base) as usize) % DTCM_BYTES;
            let end = off.checked_add(len)?;
            return self.dtcm.get_mut(off..end);
        }
        if (addr >> 24) == 0x02 {
            let off = (addr as usize) & (MAIN_RAM_BYTES - 1);
            let end = off.checked_add(len)?;
            if end > MAIN_RAM_BYTES { return None; }
            self.dirty_range(0, off, len);
            return self.main_ram.get_mut(off..end);
        }
        None
    }

    #[inline]
    pub(crate) fn contiguous_arm7_mut(&mut self, addr: u32, n: u32) -> Option<&mut [u8]> {
        let len = n as usize;
        match addr >> 24 {
            0x02 => {
                let off = (addr as usize) & (MAIN_RAM_BYTES - 1);
                let end = off.checked_add(len)?;
                if end > MAIN_RAM_BYTES { return None; }
                self.dirty_range(0, off, len);
                self.main_ram.get_mut(off..end)
            }
            0x03 if (addr & 0x00FF_FFFF) >= 0x80_0000 => {
                let off = (addr as usize) & (ARM7_WRAM_BYTES - 1);
                let end = off.checked_add(len)?;
                if end > ARM7_WRAM_BYTES { return None; }
                self.dirty_range(CODE_PAGES_MAIN + CODE_PAGES_ITCM, off, len);
                self.arm7_wram.get_mut(off..end)
            }
            _ => None,
        }
    }

    /// Fast-path aligned halfword/word stores to Palette, VRAM, and OAM without byte splitting.
    #[inline]
    fn fast_write_gfx_arm9(&mut self, addr: u32, bytes: &[u8]) -> bool {
        match addr >> 24 {
            0x05 => {
                let off = (addr as usize) & 0xFFF;
                if let Some(dst) = off.checked_add(bytes.len()).and_then(|e| self.palette_ram.get_mut(off..e)) {
                    dst.copy_from_slice(bytes);
                    return true;
                }
            }
            0x06 => {
                if let Some(dst) = self.vram.write_slice_mut(addr & 0x00FF_FFFF, bytes.len()) {
                    dst.copy_from_slice(bytes);
                    return true;
                }
            }
            0x07 => {
                let off = (addr as usize) & 0x7FF;
                if let Some(dst) = off.checked_add(bytes.len()).and_then(|e| self.oam.get_mut(off..e)) {
                    dst.copy_from_slice(bytes);
                    self.oam_version = self.oam_version.wrapping_add(1);
                    return true;
                }
            }
            _ => {}
        }
        false
    }

    // --- Halfword / Word Entry Points ---
    #[inline(always)]
    pub fn read_halfword_arm9(&self, addr: u32) -> u16 {
        if let Some(b) = self.contiguous_arm9(addr, 2) {
            return u16::from_le_bytes([b[0], b[1]]);
        }
        self.read_halfword_arm9_cold(addr)
    }

    #[inline(never)]
    fn read_halfword_arm9_cold(&self, addr: u32) -> u16 {
        u16::from_le_bytes([self.read_byte_arm9(addr), self.read_byte_arm9(addr.wrapping_add(1))])
    }

    pub fn write_halfword_arm9(&mut self, addr: u32, val: u16) {
        let b = val.to_le_bytes();
        if let Some(dst) = self.contiguous_arm9_mut(addr, 2) {
            dst.copy_from_slice(&b);
            return;
        }
        if self.fast_write_gfx_arm9(addr, &b) {
            return;
        }
        self.write_byte_arm9(addr, b[0]);
        self.write_byte_arm9(addr.wrapping_add(1), b[1]);
    }

    #[inline(always)]
    pub fn read_word_arm9(&self, addr: u32) -> u32 {
        if let Some(b) = self.contiguous_arm9(addr, 4) {
            return u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        }
        self.read_word_arm9_cold(addr)
    }

    #[inline(never)]
    fn read_word_arm9_cold(&self, addr: u32) -> u32 {
        u32::from_le_bytes([
            self.read_byte_arm9(addr),
            self.read_byte_arm9(addr.wrapping_add(1)),
            self.read_byte_arm9(addr.wrapping_add(2)),
            self.read_byte_arm9(addr.wrapping_add(3)),
        ])
    }

    fn flush_gx_swap(&mut self) {
        if self.gx.engine.swap_pending {
            let NdsMmu { gx, vram, gx_raster_enabled, .. } = self;
            gx.engine.swap_buffers(vram, *gx_raster_enabled);
        }
    }

    pub fn write_word_arm9(&mut self, addr: u32, val: u32) {
        let b = val.to_le_bytes();
        // Hot path: Main RAM / DTCM / ITCM checked before IO ranges.
        if let Some(dst) = self.contiguous_arm9_mut(addr, 4) {
            dst.copy_from_slice(&b);
            return;
        }
        match addr >> 24 {
            0x03 => {
                if let Some(idx) = self.shared_wram_idx_arm9(addr & 0x00FF_FFFF) {
                    if (idx & 3) == 0 && idx + 4 <= SHARED_WRAM_BYTES {
                        self.shared_wram[idx..idx + 4].copy_from_slice(&b);
                        self.dirty_range(CODE_BASE_SHARED, idx, 4);
                        return;
                    }
                }
            }
            0x04 => {
                if (0x0400_0400..0x0400_0440).contains(&addr) {
                    self.gx.push_fifo_word(val);
                    self.flush_gx_swap();
                    self.has_3d_activity = true;
                    self.maybe_raise_gxfifo_irq();
                    return;
                }
                if (0x0400_0440..=0x0400_05C8).contains(&addr) {
                    self.gx.push_port_word(((addr - 0x0400_0400) >> 2) as u8, val);
                    self.flush_gx_swap();
                    self.has_3d_activity = true;
                    self.maybe_raise_gxfifo_irq();
                    return;
                }
                if addr == 0x0400_0350 {
                    self.gx.engine.set_clear_color(val);
                }
                if self.write_word_auxspicnt(true, addr, val) {
                    return;
                }
            }
            _ => {
                if self.fast_write_gfx_arm9(addr, &b) {
                    return;
                }
            }
        }
        for (i, &byte) in b.iter().enumerate() {
            self.write_byte_arm9(addr.wrapping_add(i as u32), byte);
        }
    }

    #[inline(always)]
    pub fn read_halfword_arm7(&self, addr: u32) -> u16 {
        if let Some(b) = self.contiguous_arm7(addr, 2) {
            return u16::from_le_bytes([b[0], b[1]]);
        }
        self.read_halfword_arm7_cold(addr)
    }

    #[inline(never)]
    fn read_halfword_arm7_cold(&self, addr: u32) -> u16 {
        match addr {
            0x0400_01C0 => self.spi.read_spicnt(),
            0x0400_01C2 => self.spi.read_spidata(),
            _ => u16::from_le_bytes([self.read_byte_arm7(addr), self.read_byte_arm7(addr.wrapping_add(1))]),
        }
    }

    pub fn write_halfword_arm7(&mut self, addr: u32, val: u16) {
        if addr == 0x0400_01C0 {
            self.spi.write_spicnt(val);
            return;
        }
        if addr == 0x0400_01C2 {
            self.spi.write_spidata(val);
            if (self.spi.spicnt & 0xC000) == 0xC000 {
                self.trigger_interrupt_arm7(IF_ARM7_SPI);
            }
            return;
        }
        let b = val.to_le_bytes();
        if let Some(dst) = self.contiguous_arm7_mut(addr, 2) {
            dst.copy_from_slice(&b);
            return;
        }
        self.write_byte_arm7(addr, b[0]);
        self.write_byte_arm7(addr.wrapping_add(1), b[1]);
    }

    #[inline(always)]
    pub fn read_word_arm7(&self, addr: u32) -> u32 {
        if let Some(b) = self.contiguous_arm7(addr, 4) {
            return u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        }
        self.read_word_arm7_cold(addr)
    }

    #[inline(never)]
    fn read_word_arm7_cold(&self, addr: u32) -> u32 {
        u32::from_le_bytes([
            self.read_byte_arm7(addr),
            self.read_byte_arm7(addr.wrapping_add(1)),
            self.read_byte_arm7(addr.wrapping_add(2)),
            self.read_byte_arm7(addr.wrapping_add(3)),
        ])
    }

    pub fn write_word_arm7(&mut self, addr: u32, val: u32) {
        let b = val.to_le_bytes();
        if let Some(dst) = self.contiguous_arm7_mut(addr, 4) {
            dst.copy_from_slice(&b);
            return;
        }
        if (addr >> 24) == 0x03 {
            let off = (addr & 0x00FF_FFFF) as usize;
            let (is_shared, idx) = match self.wram_control & 3 {
                3 => (true, off & 0x7FFF),
                2 => (true, 0x4000 + (off & 0x3FFF)),
                1 => (true, off & 0x3FFF),
                _ => (false, off & 0xFFFF),
            };
            if is_shared && (idx & 3) == 0 && idx + 4 <= SHARED_WRAM_BYTES {
                self.shared_wram[idx..idx + 4].copy_from_slice(&b);
                self.dirty_range(CODE_BASE_SHARED, idx, 4);
                return;
            } else if !is_shared && (idx & 3) == 0 && idx + 4 <= ARM7_WRAM_BYTES {
                self.arm7_wram[idx..idx + 4].copy_from_slice(&b);
                self.dirty_range(CODE_PAGES_MAIN + CODE_PAGES_ITCM, idx, 4);
                return;
            }
        }
        if self.write_word_auxspicnt(false, addr, val) {
            return;
        }
        for (i, &byte) in b.iter().enumerate() {
            self.write_byte_arm7(addr.wrapping_add(i as u32), byte);
        }
    }

    // --- Input ---
    pub fn get_keyinput(&self) -> u16 {
        let mut k = 0xFC00u16;
        if !self.buttons.a { k |= 0x0001; }
        if !self.buttons.b { k |= 0x0002; }
        if !self.buttons.select { k |= 0x0004; }
        if !self.buttons.start { k |= 0x0008; }
        if !self.buttons.right { k |= 0x0010; }
        if !self.buttons.left { k |= 0x0020; }
        if !self.buttons.up { k |= 0x0040; }
        if !self.buttons.down { k |= 0x0080; }
        if !self.buttons.r { k |= 0x0100; }
        if !self.buttons.l { k |= 0x0200; }
        k
    }

    pub fn get_extkeyin(&self) -> u16 {
        let mut e = 0xFF7Fu16; // hinge bit 7 = 0 (lid open)
        if self.buttons.x { e &= !0x0001; }
        if self.buttons.y { e &= !0x0002; }
        if self.buttons.nds_touch_pressed { e &= !0x0040; }
        e
    }
}

// --- Snapshot Implementations ---
impl Snap for VramBank {
    fn snap(&mut self, v: &mut dyn Visitor) {
        let size = self.data.len();
        snap_bytes(v, &mut self.data, size, "vram bank size mismatch");
        self.control.snap(v);
        if v.loading() {
            self.bump_all_chunks();
        }
    }
}

impl Snap for VramManager {
    fn snap(&mut self, v: &mut dyn Visitor) {
        self.banks.snap(v);
        if v.loading() {
            self.rebuild_luts();
        }
    }
}

impl Snap for IpcState {
    fn snap(&mut self, v: &mut dyn Visitor) {
        self.arm9_to_arm7_sync.snap(v);
        self.arm7_to_arm9_sync.snap(v);
        self.arm9_sync_irq_enable.snap(v);
        self.arm7_sync_irq_enable.snap(v);
        self.fifo_9to7.snap(v);
        self.fifo_7to9.snap(v);
        self.fifo_control_arm9.snap(v);
        self.fifo_control_arm7.snap(v);
    }
}

impl Snap for GamecardState {
    fn snap(&mut self, v: &mut dyn Visitor) {
        self.src.snap(v);
        self.bytes_left.snap(v);
        self.fill.snap(v);
    }
}

impl Snap for NdsTimers {
    fn snap(&mut self, v: &mut dyn Visitor) {
        self.reload.snap(v);
        self.counter.snap(v);
        self.control.snap(v);
        self.acc.snap(v);
    }
}

impl Snap for NdsRtc {
    fn snap(&mut self, v: &mut dyn Visitor) {
        self.prev_pins.snap(v);
        self.bit_count.snap(v);
        self.shift.snap(v);
        self.cmd.snap(v);
        self.response.snap(v);
        self.response_len.snap(v);
        self.out_pos.snap(v);
    }
}

impl Snap for NdsMmu {
    fn snap(&mut self, v: &mut dyn Visitor) {
        snap_bytes(v, &mut self.main_ram, MAIN_RAM_BYTES, "main_ram size mismatch");
        snap_bytes(v, &mut self.shared_wram, SHARED_WRAM_BYTES, "shared_wram size mismatch");
        snap_bytes(v, &mut self.arm7_wram, ARM7_WRAM_BYTES, "arm7_wram size mismatch");
        snap_bytes(v, &mut self.itcm, ITCM_BYTES, "itcm size mismatch");
        snap_bytes(v, &mut self.dtcm, DTCM_BYTES, "dtcm size mismatch");
        self.vram.snap(v);
        self.wram_control.snap(v);
        self.ipc.snap(v);
        self.arm9_cp15.snap(v);
        self.set_cp15(self.arm9_cp15);
        self.spi.snap(v);
        self.backup.snap(v);
        self.arm9_ie.snap(v);
        self.arm9_if.snap(v);
        self.arm9_ime.snap(v);
        self.arm7_ie.snap(v);
        self.arm7_if.snap(v);
        self.arm7_ime.snap(v);
        snap_bytes(v, &mut self.arm9_io, IO_BYTES, "arm9_io size mismatch");
        snap_bytes(v, &mut self.arm7_io, IO_BYTES, "arm7_io size mismatch");
        self.gamecard.snap(v);
        self.dma9_internal_src.snap(v);
        self.dma9_internal_dst.snap(v);
        self.dma7_internal_src.snap(v);
        self.dma7_internal_dst.snap(v);
        self.palette_ram.snap(v);
        self.oam.snap(v);
        if v.loading() {
            self.oam_version = self.oam_version.wrapping_add(1);
        }
        self.has_3d_activity.snap(v);
        self.timers9.snap(v);
        self.timers7.snap(v);
        self.rtc.snap(v);
        self.apu.snap(v);
        self.gx.snap(v);
        self.div_cnt.snap(v);
        self.div_numer.snap(v);
        self.div_denom.snap(v);
        self.sqrt_cnt.snap(v);
        self.sqrt_param.snap(v);
        self.aux_txn_core.snap(v);
        if v.loading() {
            self.gxfifo_irq_armed = (self.arm9_io[0x603] & 0xC0) != 0;
            self.rebuild_dma_masks();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nds::backup::BackupKind;
    use crate::nds::cpu::{Arm7Cpu, Arm9Cpu};
    use crate::nds::hle::boot_load_rom;

    #[test]
    fn shared_wram_32kb_gbatek_modes_and_main_ram_mirror() {
        let mut mmu = NdsMmu::new();
        assert_eq!(mmu.shared_wram.len(), 32 * 1024);
        assert_eq!(mmu.arm9_io.len(), IO_BYTES);
        assert_eq!(mmu.arm7_io.len(), IO_BYTES);

        // 0x02400000 is now a plain Main RAM mirror!
        mmu.write_byte_arm9(0x0200_0042, 0xAB);
        assert_eq!(mmu.read_byte_arm9(0x0240_0042), 0xAB);

        // Mode 0: all 32 KB to ARM9 at 0x03xxxxxx; ARM7 0x03000000 mirrors arm7_wram.
        mmu.write_byte_arm9(0x0400_0247, 0);
        mmu.write_byte_arm9(0x0300_0000, 0x11);
        mmu.write_byte_arm9(0x0300_4000, 0x22);
        assert_eq!((mmu.shared_wram[0], mmu.shared_wram[0x4000]), (0x11, 0x22));
        assert_eq!(mmu.read_byte_arm9(0x0300_8000), 0x11); // 32 KB mirror
        mmu.write_byte_arm7(0x0300_0000, 0x99);
        assert_eq!((mmu.shared_wram[0], mmu.arm7_wram[0]), (0x11, 0x99));

        // Mode 1: ARM9 gets 2nd half (0x4000..0x8000), ARM7 gets 1st half (0x0000..0x4000).
        mmu.write_byte_arm9(0x0400_0247, 1);
        mmu.write_byte_arm9(0x0300_0005, 0x33);
        mmu.write_byte_arm7(0x0300_0005, 0x44);
        assert_eq!((mmu.shared_wram[0x4005], mmu.shared_wram[0x0005]), (0x33, 0x44));

        // Mode 2: ARM9 gets 1st half, ARM7 gets 2nd half.
        mmu.write_byte_arm9(0x0400_0247, 2);
        mmu.write_byte_arm9(0x0300_0006, 0x55);
        mmu.write_byte_arm7(0x0300_0006, 0x66);
        assert_eq!((mmu.shared_wram[0x0006], mmu.shared_wram[0x4006]), (0x55, 0x66));

        // Mode 3: ARM9 unmapped, ARM7 gets all 32 KB.
        mmu.write_byte_arm9(0x0400_0247, 3);
        assert_eq!(mmu.read_byte_arm9(0x0300_0006), 0);
        mmu.write_byte_arm7(0x0300_4007, 0x77);
        assert_eq!(mmu.shared_wram[0x4007], 0x77);
    }

    #[test]
    fn dirty_range_does_not_spill_across_mirror_boundary() {
        let mut mmu = NdsMmu::new();
        mmu.code_watch = true;
        // Write straddling 0x023FFFFF on ARM7 must decline fast slice and not dirty ITCM page 0.
        assert!(mmu.contiguous_arm7_mut(0x023F_FFFF, 4).is_none());
        assert_eq!(mmu.code_version(CODE_PAGES_MAIN), 0);
    }

    #[test]
    fn spi_tsc_high_byte_write_does_not_reclock() {
        let mut mmu = NdsMmu::new();
        mmu.spi.tsc.touch_x = 100;
        mmu.spi.tsc.touch_pressed = true;
        mmu.write_halfword_arm7(0x0400_01C0, 0x8A00);
        mmu.write_byte_arm7(0x0400_01C2, 0xD0);
        mmu.write_byte_arm7(0x0400_01C3, 0x00); // must NOT clock TSC
        assert_eq!(mmu.spi.tsc.byte_count, 0);
        mmu.write_byte_arm7(0x0400_01C2, 0);
        let msb = mmu.read_byte_arm7(0x0400_01C2);
        mmu.write_halfword_arm7(0x0400_01C0, 0x8200);
        mmu.write_byte_arm7(0x0400_01C2, 0);
        let lsb = mmu.read_byte_arm7(0x0400_01C2);
        assert_eq!((u16::from(msb) << 5) | (u16::from(lsb) >> 3), 100 * 15 + 128);
    }

    #[test]
    fn hardware_div_32bit_div0_and_sqrt() {
        let mut mmu = NdsMmu::new();
        // Mode 0 (32/32): nonzero upper 32 bits of denom with zero low 32 bits MUST flag div0!
        mmu.write_halfword_arm9(0x0400_0280, 0);
        mmu.write_word_arm9(0x0400_0290, 42);
        mmu.write_word_arm9(0x0400_0298, 0);
        mmu.write_word_arm9(0x0400_029C, 1); // high dword nonzero
        assert_ne!(mmu.read_halfword_arm9(0x0400_0280) & 0x4000, 0);
        assert_eq!(mmu.read_word_arm9(0x0400_02A0) as i32, -1);
        assert_eq!(mmu.read_word_arm9(0x0400_02A8) as i32, 42);

        mmu.write_word_arm9(0x0400_0298, 5);
        assert_eq!(mmu.read_halfword_arm9(0x0400_0280) & 0x4000, 0);
        assert_eq!(mmu.read_word_arm9(0x0400_02A0), 8);
        assert_eq!(mmu.read_word_arm9(0x0400_02A8), 2);

        mmu.write_halfword_arm9(0x0400_02B0, 1);
        mmu.write_word_arm9(0x0400_02B8, 0);
        mmu.write_word_arm9(0x0400_02BC, 1); // 2^32 -> sqrt = 65536
        assert_eq!(mmu.read_word_arm9(0x0400_02B4), 65536);
    }

    #[test]
    fn dma_immediate_vblank_hblank_and_gamecard_commands() {
        let mut mmu = NdsMmu::new();
        for i in 0..8u32 {
            mmu.write_word_arm9(0x0200_0000 + i * 4, 0x1000 + i);
        }
        // Immediate contiguous slice copy.
        mmu.write_word_arm9(0x0400_00B0, 0x0200_0000);
        mmu.write_word_arm9(0x0400_00B4, 0x0200_1000);
        mmu.write_word_arm9(0x0400_00B8, 0x8400_0008);
        assert_eq!(mmu.read_word_arm9(0x0200_101C), 0x1007);
        assert_eq!(mmu.read_word_arm9(0x0400_00B8) & 0x8000_0000, 0);

        // VBlank repeat DMA with dst_ctl == 3 (reload).
        mmu.write_word_arm9(0x0400_00BC, 0x0200_0000);
        mmu.write_word_arm9(0x0400_00C0, 0x0200_2000);
        mmu.write_word_arm9(0x0400_00C4, 0x8E60_0002); // enable, timing=1(VBlank), repeat, 32-bit, dst_ctl=3
        assert_eq!(mmu.read_word_arm9(0x0200_2000), 0);
        mmu.trigger_vblank_dma();
        assert_eq!(mmu.read_word_arm9(0x0200_2000), 0x1000);
        assert_ne!(mmu.read_word_arm9(0x0400_00C4) & 0x8000_0000, 0, "repeat keeps enabled");
        assert_eq!(mmu.dma9_internal_dst[1], 0x0200_2000, "dst_ctl=3 reloads DAD");

        // Gamecard command 0x00 (header read) on ARM7 too.
        mmu.rom = vec![0xAA; 0x1000];
        mmu.rom[0..4].copy_from_slice(&0x1234_5678u32.to_le_bytes());
        mmu.write_byte_arm7(0x0400_01A8, 0x00);
        mmu.write_word_arm7(0x0400_01A4, 0x8700_0000); // 4-byte block
        assert_eq!(mmu.gamecard_read_data(false), 0x1234_5678);
        assert_eq!(mmu.read_word_arm7(0x0400_01A4) & (1 << 31), 0);
    }

    #[test]
    fn vram_views_match_slot_decoders_and_auxspi_preserves_backup() {
        let mut mmu = NdsMmu::new();
        mmu.vram.banks[0].control = 0x81;
        mmu.vram.banks[7].control = 0x81;
        mmu.vram.banks[8].control = 0x82;
        mmu.vram.banks[5].control = 0x82;
        mmu.write_byte_arm9(0x0600_0010, 0x11);
        mmu.write_byte_arm9(0x0620_0010, 0x22);
        mmu.write_byte_arm9(0x0640_0010, 0x33);
        mmu.write_byte_arm9(0x0660_0010, 0x44);
        assert_eq!(mmu.vram.bg_a_view().read(0x10), 0x11);
        assert_eq!(mmu.vram.bg_b_view().read(0x10), 0x22);
        assert_eq!(mmu.vram.obj_a_view().read(0x10), 0x33);
        assert_eq!(mmu.vram.obj_b_view().read(0x10), 0x44);

        // Reset preserves backup chip contents.
        mmu.backup = NdsBackup::new(BackupKind::Flash512K);
        mmu.write_halfword_arm7(0x0400_01A0, 0xA040);
        mmu.write_byte_arm7(0x0400_01A2, 0x06);
        mmu.write_halfword_arm7(0x0400_01A0, 0x0000);
        mmu.write_halfword_arm7(0x0400_01A0, 0xA040);
        for b in [0x0Au8, 0, 0, 0, 0x77] { mmu.write_byte_arm7(0x0400_01A2, b); }
        mmu.reset();
        assert_eq!(mmu.backup.data()[0], 0x77);
    }

    #[test]
    fn timers_ipc_rtc_apu_and_boot_integration() {
        let mut mmu = NdsMmu::new();
        // Timers cascade + IRQ.
        mmu.write_halfword_arm9(0x0400_0100, 0xFFFE);
        mmu.write_byte_arm9(0x0400_0102, 0xC0);
        mmu.write_byte_arm9(0x0400_0106, 0x84);
        mmu.tick_nds_timers(4);
        assert_eq!(mmu.timers9.counter[1], 2);
        assert_ne!(mmu.arm9_if & (1 << 3), 0);

        // APU output independence of chunking.
        mmu.write_halfword_arm7(0x0400_0500, 0x807F);
        mmu.write_word_arm7(0x0200_0000, 0x7F7F_8181);
        mmu.write_word_arm7(0x0400_0404, 0x0200_0000);
        mmu.write_halfword_arm7(0x0400_0408, 0xFE00);
        mmu.write_word_arm7(0x0400_040C, 1);
        mmu.write_word_arm7(0x0400_0400, 0x8800_007F);
        let mut buf = vec![0i16; 8192];
        mmu.tick_apu(2048, &mut buf, 0, 1.0);
        mmu.flush_apu(&mut buf, 0, 1.0);
        assert!(mmu.apu.resampler.sample_count > 0);

        // Boot sets chip ID + header CRC + WRAMCNT=3.
        let mut rom = vec![0u8; 0x1000];
        rom[0x20..0x24].copy_from_slice(&0x200u32.to_le_bytes());
        rom[0x24..0x28].copy_from_slice(&0x0200_0000u32.to_le_bytes());
        rom[0x28..0x2C].copy_from_slice(&0x0200_0000u32.to_le_bytes());
        rom[0x2C..0x30].copy_from_slice(&4u32.to_le_bytes());
        rom[0x30..0x34].copy_from_slice(&0x300u32.to_le_bytes());
        rom[0x34..0x38].copy_from_slice(&0x0380_0000u32.to_le_bytes());
        rom[0x38..0x3C].copy_from_slice(&0x0380_0000u32.to_le_bytes());
        rom[0x3C..0x40].copy_from_slice(&4u32.to_le_bytes());
        let mut arm9 = Arm9Cpu::new();
        let mut arm7 = Arm7Cpu::new();
        boot_load_rom(&mut mmu, &mut arm9, &mut arm7, &rom).unwrap();
        assert_eq!(mmu.wram_control, 3);
        assert_eq!(mmu.read_word_arm9(0x027F_F800), NdsMmu::gamecard_chip_id_for_len(rom.len()));
        assert_eq!(mmu.read_halfword_arm9(0x027F_FC40), 1);

        // GXSTAT reflects BOX_TEST and word writes feed CLEAR_COLOR.
        mmu.write_word_arm9(0x0400_0350, (16 << 16) | 0x03E0);
        assert_eq!(mmu.gx.engine.clear_px, 0x83E0);
        assert_eq!(mmu.read_byte_arm9(0x0400_0600), 0x02);
        mmu.write_word_arm9(0x0400_0400 + 0x70 * 4, 0x0000_A000);
        mmu.write_word_arm9(0x0400_0400 + 0x70 * 4, 0x1000_0000);
        mmu.write_word_arm9(0x0400_0400 + 0x70 * 4, 0x1000_1000);
        assert_eq!(mmu.read_byte_arm9(0x0400_0600), 0x00);

        // Word read/write parity on main RAM and VRAM.
        mmu.write_word_arm9(0x0200_0800, 0xCAFE_BABE);
        assert_eq!(mmu.read_word_arm9(0x0200_0800), 0xCAFE_BABE);
        mmu.write_word_arm7(0x0200_0804, 0xDEAD_BEEF);
        assert_eq!(mmu.read_word_arm7(0x0200_0804), 0xDEAD_BEEF);
    }

    #[test]
    fn reset_preserves_apu_output_rate_and_vram_version_tracks_writes() {
        let mut mmu = NdsMmu::new();
        mmu.apu.resampler.set_output_rate(48_000);
        mmu.reset();
        assert_eq!(mmu.apu.resampler.output_hz(), 48_000.0);

        mmu.write_byte_arm9(0x0400_0240, 0x80); // Bank A LCDC
        let v0 = mmu.vram.banks[0].version;
        mmu.write_byte_arm9(0x0680_0000, 0x42);
        assert_ne!(mmu.vram.banks[0].version, v0);
        let v1 = mmu.vram.banks[0].version;
        mmu.write_word_arm9(0x0680_0004, 0x1234_5678);
        assert_ne!(mmu.vram.banks[0].version, v1);
    }

    #[test]
    fn apu_skip_mix_advances_channels_without_emitting_samples() {
        let mut mmu = NdsMmu::new();
        mmu.write_halfword_arm7(0x0400_0500, 0x807F);
        mmu.write_word_arm7(0x0200_0000, 0x4030_2010);
        // Channel 0: PCM8 loop, period = 2 * (0x10000 - 0xFF00) = 512 cycles.
        mmu.write_word_arm7(0x0400_0404, 0x0200_0000);
        mmu.write_halfword_arm7(0x0400_0408, 0xFF00);
        mmu.write_word_arm7(0x0400_040C, 1); // 4 bytes
        mmu.write_word_arm7(0x0400_0400, 0x8800_007F);

        let mut buf = vec![0i16; 8192];
        mmu.apu_skip_mix = true;
        mmu.tick_apu(512 * 3, &mut buf, 0, 1.0);
        mmu.flush_apu(&mut buf, 0, 1.0);
        assert_eq!(mmu.apu.resampler.sample_count, 0);
        assert_eq!(mmu.apu.channels[0].cursor, 3);
        assert_eq!(mmu.apu.channels[0].sample, 0x40 << 8);

        // One more step wraps cleanly to cursor 0 (loop).
        mmu.tick_apu(512, &mut buf, 0, 1.0);
        mmu.flush_apu(&mut buf, 0, 1.0);
        assert_eq!(mmu.apu.channels[0].cursor, 0);
        assert_eq!(mmu.apu.channels[0].sample, 0x10 << 8);
    }

    #[test]
    fn apu_skip_mix_flushes_pending_before_mid_frame_register_write() {
        let mut mmu = NdsMmu::new();
        mmu.write_halfword_arm7(0x0400_0500, 0x807F);
        mmu.write_word_arm7(0x0200_0000, 0x4030_2010);
        mmu.write_word_arm7(0x0400_0404, 0x0200_0000);
        mmu.write_halfword_arm7(0x0400_0408, 0xFF00); // period = 512
        mmu.write_word_arm7(0x0400_040C, 1);
        mmu.write_word_arm7(0x0400_0400, 0x8800_007F);

        let mut buf = vec![0i16; 8192];
        mmu.apu_skip_mix = true;
        mmu.tick_apu(512 * 2, &mut buf, 0, 1.0);
        // Mid-frame volume write must flush the 2 pending steps BEFORE overwriting cnt.
        mmu.write_byte_arm7(0x0400_0400, 0x20);
        assert_eq!(mmu.apu_pending, 0);
        assert_eq!(mmu.apu.channels[0].cursor, 2);
        assert_eq!(mmu.apu.channels[0].cnt & 0x7F, 0x20);
        // Cached stereo mix must match direct `apu.mix()`.
        let (cl, cr) = mmu.apu.mix_cached();
        let (dl, dr) = mmu.apu.mix();
        assert!((cl - dl).abs() < 1e-5 && (cr - dr).abs() < 1e-5);
    }

    #[test]
    fn dma_gxfifo_burst_vram_burst_and_masks() {
        let mut mmu = NdsMmu::new();
        // Seed GXFIFO list: BEGIN_VTXS(0), VTX_16 x3, END_VTXS, SWAP_BUFFERS(0).
        let list: [u32; 11] = [
            0x0000_0040, 0,
            0x0023_2323,
            0x0000_0000, 0,
            0x0000_1000, 0,
            0x1000_0000, 0,
            0x0000_5041, 0,
        ];
        for (i, &w) in list.iter().enumerate() {
            mmu.write_word_arm9(0x0201_0000 + (i as u32) * 4, w);
        }
        // Enable GXFIFO IRQ (bit 6/7 of 0x603) and check it fires after burst.
        mmu.write_byte_arm9(0x0400_0603, 0x40);
        mmu.write_word_arm9(0x0400_00D4, 0x0201_0000);
        mmu.write_word_arm9(0x0400_00D8, 0x0400_0400);
        mmu.write_word_arm9(0x0400_00DC, 0xBC40_0000 | (list.len() as u32));
        assert_eq!(mmu.gx.engine.swap_count, 1);
        assert_ne!(mmu.arm9_if & (1 << 21), 0);

        // VRAM burst bumps bank version once for a multi-word DMA transfer.
        mmu.write_byte_arm9(0x0400_0240, 0x80); // Bank A LCDC
        let v_before = mmu.vram.banks[0].version;
        for i in 0..16u32 {
            mmu.write_word_arm9(0x0202_0000 + i * 4, 0xA500_0000 + i);
        }
        mmu.write_word_arm9(0x0400_00D4, 0x0202_0000);
        mmu.write_word_arm9(0x0400_00D8, 0x0680_0000);
        mmu.write_word_arm9(0x0400_00DC, 0x8400_0010);
        assert_eq!(mmu.vram.banks[0].version, v_before.wrapping_add(1));
        assert_eq!(mmu.read_word_arm9(0x0680_003C), 0xA500_000F);

        // HBlank DMA mask tracks arm/disarm cleanly.
        assert_eq!(mmu.hblank_dma_mask, 0);
        mmu.write_word_arm9(0x0400_00BC, 0x0202_0000);
        mmu.write_word_arm9(0x0400_00C0, 0x0203_0000);
        mmu.write_word_arm9(0x0400_00C4, 0x9600_0002); // enable, timing=2(HBlank), repeat, 32-bit
        assert_eq!(mmu.hblank_dma_mask, 1 << 1);
        mmu.trigger_hblank_dma();
        assert_eq!(mmu.read_word_arm9(0x0203_0000), 0xA500_0000);
        mmu.write_word_arm9(0x0400_00C4, 0);
        assert_eq!(mmu.hblank_dma_mask, 0);
    }

    #[test]
    fn ipc_fifo_ring_buffer_wraparound_and_snap_roundtrip() {
        let mut fifo = IpcFifo::new();
        for i in 0..10u32 {
            fifo.push(i);
        }
        for i in 0..7u32 {
            assert_eq!(fifo.pop(), Some(i));
        }
        for i in 10..23u32 {
            fifo.push(i);
        }
        assert_eq!(fifo.len(), 16);
        let expected: Vec<u32> = (7..23).collect();
        assert_eq!(fifo.to_vec(), expected);

        let mut w = crate::snapshot::Writer::default();
        fifo.snap(&mut w);
        let mut loaded = IpcFifo::new();
        let mut r = crate::snapshot::Reader::new(&w.out);
        loaded.snap(&mut r);
        r.finish().unwrap();
        assert_eq!(loaded.to_vec(), expected);
    }

    #[test]
    fn timers_shift_mask_overflow_and_next_overflow() {
        let mut t = NdsTimers::default();
        assert!(!t.has_active());
        assert_eq!(t.next_overflow(), u32::MAX);
        // Prescale=64 (sel=1), reload=0xFFFE -> 2 ticks = 128 cycles to overflow.
        t.write_byte(0, 0xFE);
        t.write_byte(1, 0xFF);
        t.write_byte(2, 0xC1);
        assert!(t.has_active());
        assert_eq!(t.next_overflow(), 128);
        let mut iff = 0u32;
        t.tick(127, &mut iff);
        assert_eq!(iff, 0);
        assert_eq!(t.next_overflow(), 1);
        t.tick(1, &mut iff);
        assert_eq!(iff, 1 << 3);
        assert_eq!(t.counter[0], 0xFFFE);
        assert_eq!(t.acc[0], 0);
    }
}
