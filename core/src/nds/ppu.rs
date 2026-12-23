// core/src/nds/ppu.rs
//
// Dual-engine NDS 2D PPU with direct per-scanline bank-to-slot VRAM tables,
// pre-decoded palette LUTs, compact OAM scanline bucketing keyed by `oam_version`,
// packed priority coverage early-outs, specialized 4bpp/8bpp/bitmap regular and
// affine sprite loops, span-clipped affine/extended BGs, lean top-to-bottom
// early-out composition with decoupled packed RGB555 BLDCNT/MASTER_BRIGHT,
// 3D BG0 alpha compositing, bitset windows, and zero-copy output.

use crate::nds::mmu::{NdsMmu, VramManager};
use crate::snapshot::{Snap, Visitor};

const OBJ_SIZES: [(u8, u8); 12] = [
    (8, 8), (16, 16), (32, 32), (64, 64),
    (16, 8), (32, 8), (32, 16), (64, 32),
    (8, 16), (8, 32), (16, 32), (32, 64),
];

const OBJ_FLAG_ACTIVE: u8 = 1 << 0;
const OBJ_FLAG_ROTSCALE: u8 = 1 << 1;
const OBJ_FLAG_COLOR256: u8 = 1 << 2;
const OBJ_FLAG_HFLIP: u8 = 1 << 3;
const OBJ_FLAG_VFLIP: u8 = 1 << 4;

const SLOT_SIZE: usize = 0x4000;
const BG_TABLE_SLOTS: usize = 32;
const OBJ_TABLE_SLOTS: usize = 17; // max addressable OBJ VRAM offset is 0x41EFF (slot 16)

const ST_OPEN: u8 = 0xFF;
const ST_DONE: u8 = 0xFE;
const ST_SEMI_OBJ: u8 = 0x84;

/// Packed `[p0, p1, p2, p3]` open-pixel counters (16 bits per priority, initially 256 each).
const OPEN_PRIO_INIT: u64 = 256 | (256 << 16) | (256 << 32) | (256 << 48);

/// Precomputed per-lane decrement masks for `open_prio` indexed by `[old_p.min(4)][new_p]`.
const OPEN_PRIO_DEC: [[u64; 4]; 5] = {
    let mut t = [[0u64; 4]; 5];
    let mut old = 0usize;
    while old <= 4 {
        let mut new = 0usize;
        while new < 4 {
            let mut acc = 0u64;
            let mut p = new;
            while p < old {
                acc |= 1u64 << (p * 16);
                p += 1;
            }
            t[old][new] = acc;
            new += 1;
        }
        old += 1;
    }
    t
};

/// Shared zero-filled 16 KB slot used for unmapped VRAM slots so inner loops
/// can index `&[u8; 0x4000]` without `Option` branches or bounds checks.
static EMPTY_SLOT: [u8; SLOT_SIZE] = [0u8; SLOT_SIZE];

/// Flat array of non-null 16 KB slot pointers populated directly from `VramManager` banks.
struct SlotTable<'a, const N: usize> {
    slots: [&'a [u8; SLOT_SIZE]; N],
    any_mapped: bool,
}

impl<'a, const N: usize> SlotTable<'a, N> {
    #[inline]
    fn fill_bank(&mut self, start_slot: usize, data: &'a [u8]) {
        for (i, chunk) in data.chunks_exact(SLOT_SIZE).enumerate() {
            if let (Some(dst), Ok(arr)) = (
                self.slots.get_mut(start_slot + i),
                <&[u8; SLOT_SIZE]>::try_from(chunk),
            ) {
                *dst = arr;
                self.any_mapped = true;
            }
        }
    }

    #[inline]
    fn from_bg(vram: &'a VramManager, engine_b: bool) -> Self {
        let mut tbl = Self {
            slots: [&EMPTY_SLOT; N],
            any_mapped: false,
        };
        if engine_b {
            if vram.banks[8].control & 0x87 == 0x81 {
                tbl.fill_bank(2, &vram.banks[8].data);
            }
            if vram.banks[7].control & 0x87 == 0x81 {
                tbl.fill_bank(0, &vram.banks[7].data);
            }
            if vram.banks[2].control & 0x87 == 0x84 {
                tbl.fill_bank(0, &vram.banks[2].data);
            }
        } else {
            // Reverse bank order so lower-numbered banks win overlaps, matching `VramManager`.
            for i in (5..7).rev() {
                let b = &vram.banks[i];
                if b.control & 0x87 == 0x81 {
                    let ofs = usize::from((b.control >> 3) & 3);
                    tbl.fill_bank((ofs & 1) + (ofs >> 1) * 4, &b.data);
                }
            }
            if vram.banks[4].control & 0x87 == 0x81 {
                tbl.fill_bank(0, &vram.banks[4].data);
            }
            for i in (0..4).rev() {
                let b = &vram.banks[i];
                if b.control & 0x87 == 0x81 {
                    let base_slot = usize::from((b.control >> 3) & 3) * 8;
                    tbl.fill_bank(base_slot, &b.data);
                }
            }
        }
        tbl
    }

    #[inline(always)]
    fn slot_u8(&self, offset: usize) -> u8 {
        self.slots[(offset >> 14) & (N - 1)][offset & 0x3FFF]
    }

    #[inline(always)]
    fn slot_u8_checked(&self, offset: usize) -> u8 {
        self.slots.get(offset >> 14).map_or(0, |s| s[offset & 0x3FFF])
    }

    #[inline(always)]
    fn slot_u16_even(&self, offset: usize) -> u16 {
        let s = self.slots[(offset >> 14) & (N - 1)];
        let b = offset & 0x3FFE;
        u16::from_le_bytes(s[b..b + 2].try_into().expect("u16 slot slice"))
    }

    #[inline(always)]
    fn slot_u16_checked(&self, offset: usize) -> u16 {
        let Some(s) = self.slots.get(offset >> 14) else {
            return 0;
        };
        let b = offset & 0x3FFE;
        u16::from_le_bytes(s[b..b + 2].try_into().expect("u16 slot slice"))
    }

    #[inline(always)]
    fn slot_u32_checked(&self, offset: usize) -> u32 {
        let Some(s) = self.slots.get(offset >> 14) else {
            return 0;
        };
        let b = offset & 0x3FFC;
        u32::from_le_bytes(s[b..b + 4].try_into().expect("u32 slot slice"))
    }

    #[inline(always)]
    fn slot_row8_checked(&self, offset: usize) -> Option<&'a [u8; 8]> {
        let s = self.slots.get(offset >> 14)?;
        let b = offset & 0x3FF8;
        s[b..b + 8].try_into().ok()
    }

    #[inline(always)]
    fn tile_64(&self, offset: usize) -> &'a [u8; 64] {
        let s = self.slots[(offset >> 14) & (N - 1)];
        let b = offset & 0x3FC0;
        s[b..b + 64].try_into().expect("64B aligned tile slice")
    }

    #[inline(always)]
    fn row_8(&self, offset: usize) -> &'a [u8; 8] {
        let s = self.slots[(offset >> 14) & (N - 1)];
        let b = offset & 0x3FF8;
        s[b..b + 8].try_into().expect("8B aligned row slice")
    }

    #[inline(always)]
    fn bmp_u16_even(&self, base_slot: usize, rel_off: usize, in_bounds: bool) -> u16 {
        let slot_idx = base_slot + (rel_off >> 14);
        let s = if in_bounds {
            self.slots[slot_idx & (N - 1)]
        } else {
            self.slots.get(slot_idx).copied().unwrap_or(&EMPTY_SLOT)
        };
        let b = rel_off & 0x3FFE;
        u16::from_le_bytes(s[b..b + 2].try_into().expect("bmp u16 slice"))
    }

    #[inline(always)]
    fn bmp_u8(&self, base_slot: usize, rel_off: usize, in_bounds: bool) -> u8 {
        let slot_idx = base_slot + (rel_off >> 14);
        let s = if in_bounds {
            self.slots[slot_idx & (N - 1)]
        } else {
            self.slots.get(slot_idx).copied().unwrap_or(&EMPTY_SLOT)
        };
        s[rel_off & 0x3FFF]
    }
}

/// Non-power-of-two slot table sized specifically for OBJ VRAM (`0..17` slots).
struct ObjSlotTable<'a> {
    slots: [&'a [u8; SLOT_SIZE]; OBJ_TABLE_SLOTS],
    any_mapped: bool,
}

impl<'a> ObjSlotTable<'a> {
    #[inline]
    fn fill_bank(&mut self, start_slot: usize, data: &'a [u8]) {
        for (i, chunk) in data.chunks_exact(SLOT_SIZE).enumerate() {
            if let (Some(dst), Ok(arr)) = (
                self.slots.get_mut(start_slot + i),
                <&[u8; SLOT_SIZE]>::try_from(chunk),
            ) {
                *dst = arr;
                self.any_mapped = true;
            }
        }
    }

    #[inline]
    fn from_obj(vram: &'a VramManager, engine_b: bool) -> Self {
        let mut tbl = Self {
            slots: [&EMPTY_SLOT; OBJ_TABLE_SLOTS],
            any_mapped: false,
        };
        if engine_b {
            if vram.banks[8].control & 0x87 == 0x82 {
                tbl.fill_bank(0, &vram.banks[8].data);
            }
            if vram.banks[3].control & 0x87 == 0x84 {
                tbl.fill_bank(0, &vram.banks[3].data);
            }
        } else {
            for i in (5..7).rev() {
                let b = &vram.banks[i];
                if b.control & 0x87 == 0x82 {
                    let ofs = usize::from((b.control >> 3) & 3);
                    tbl.fill_bank((ofs & 1) + (ofs >> 1) * 4, &b.data);
                }
            }
            if vram.banks[4].control & 0x87 == 0x82 {
                tbl.fill_bank(0, &vram.banks[4].data);
            }
            for i in (0..2).rev() {
                let b = &vram.banks[i];
                if b.control & 0x87 == 0x82 {
                    let base_slot = usize::from((b.control >> 3) & 3) * 8;
                    tbl.fill_bank(base_slot, &b.data);
                }
            }
        }
        tbl
    }

    #[inline(always)]
    fn slot(&self, idx: usize) -> &'a [u8; SLOT_SIZE] {
        self.slots.get(idx).copied().unwrap_or(&EMPTY_SLOT)
    }

    /// Borrow a 64-byte slice at any 32-byte-aligned offset within one 16 KB slot.
    /// Returns `None` if an unaligned 1D `boundary=0` tile straddles a 16 KB slot edge.
    #[inline(always)]
    fn tile_64_opt(&self, offset: usize) -> Option<&'a [u8; 64]> {
        let s = self.slot(offset >> 14);
        let b = offset & 0x3FFF;
        s.get(b..b + 64).and_then(|sl| sl.try_into().ok())
    }

    #[inline(always)]
    fn read_u8(&self, offset: usize) -> u8 {
        self.slot(offset >> 14)[offset & 0x3FFF]
    }

    #[inline(always)]
    fn tile_32(&self, offset: usize) -> &'a [u8; 32] {
        let s = self.slot(offset >> 14);
        let b = offset & 0x3FE0;
        s[b..b + 32].try_into().expect("32B aligned obj tile")
    }

    #[inline(always)]
    fn row_8(&self, offset: usize) -> &'a [u8; 8] {
        let s = self.slot(offset >> 14);
        let b = offset & 0x3FF8;
        s[b..b + 8].try_into().expect("8B aligned obj row")
    }

    #[inline(always)]
    fn row_u32(&self, offset: usize) -> u32 {
        let s = self.slot(offset >> 14);
        let b = offset & 0x3FFC;
        u32::from_le_bytes(s[b..b + 4].try_into().expect("u32 obj row"))
    }

    #[inline(always)]
    fn read_u16_even(&self, offset: usize) -> u16 {
        let s = self.slot(offset >> 14);
        let b = offset & 0x3FFE;
        u16::from_le_bytes(s[b..b + 2].try_into().expect("u16 obj bmp"))
    }
}

#[inline]
fn load_pal256(palette_ram: &[u8], base: usize) -> [u16; 256] {
    let mut out = [0u16; 256];
    let src = &palette_ram[base..base + 512];
    for (dst, pair) in out.iter_mut().zip(src.chunks_exact(2)) {
        *dst = u16::from_le_bytes([pair[0], pair[1]]) & 0x7FFF;
    }
    out
}

#[inline(always)]
fn vcount_setting(dispstat: u16) -> u16 {
    ((dispstat >> 8) & 0xFF) | (((dispstat >> 7) & 1) << 8)
}

#[inline(always)]
fn rd16(buf: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([buf[off], buf[off + 1]])
}

#[inline(always)]
fn sign_ext_28(v: u32) -> i32 {
    ((v & 0x0FFF_FFFF) as i32) << 4 >> 4
}

/// Unpack affine matrix + reference point in a single slice bounds check.
#[inline(always)]
fn read_affine_regs(arm9_io: &[u8], reg: usize, ly: u16) -> (i32, i32, i32, i32, i32, i32) {
    let r: &[u8; 16] = arm9_io[reg..reg + 16].try_into().expect("affine regs");
    let pa = i16::from_le_bytes([r[0], r[1]]) as i32;
    let pb = i16::from_le_bytes([r[2], r[3]]) as i32;
    let pc = i16::from_le_bytes([r[4], r[5]]) as i32;
    let pd = i16::from_le_bytes([r[6], r[7]]) as i32;
    let ref_x = sign_ext_28(u32::from_le_bytes([r[8], r[9], r[10], r[11]]));
    let ref_y = sign_ext_28(u32::from_le_bytes([r[12], r[13], r[14], r[15]]));
    let ly_i = i32::from(ly);
    (
        pa,
        pb,
        pc,
        pd,
        ref_x.wrapping_add(pb * ly_i),
        ref_y.wrapping_add(pd * ly_i),
    )
}

/// Analytically clip integer span `[lo, hi)` so `0 <= (r0 + dx * (x - lo)) >> 8 < limit`.
#[inline(always)]
fn clip_affine_axis(lo: i32, hi: i32, rx0: i32, dx: i32, limit: i32) -> Option<(i32, i32)> {
    if lo >= hi {
        return None;
    }
    let max_fp = (limit as i64) * 256 - 1;
    let r0 = rx0 as i64;
    let step = dx as i64;
    let span = (hi - lo - 1) as i64;
    let r_end = r0 + step * span;
    if r0 >= 0 && r0 <= max_fp && r_end >= 0 && r_end <= max_fp {
        return Some((lo, hi));
    }
    if step == 0 {
        return None;
    }
    let (t_min, t_max) = if step > 0 {
        let t0 = if r0 < 0 { (-r0 + step - 1) / step } else { 0 };
        let t1 = if r0 > max_fp {
            return None;
        } else {
            (max_fp - r0) / step
        };
        (t0, t1)
    } else {
        let p = -step;
        let t0 = if r0 > max_fp { (r0 - max_fp + p - 1) / p } else { 0 };
        let t1 = if r0 < 0 {
            return None;
        } else {
            r0 / p
        };
        (t0, t1)
    };
    let t_min = t_min.max(0);
    let t_max = t_max.min(span);
    if t_min > t_max {
        return None;
    }
    Some((lo + t_min as i32, lo + t_max as i32 + 1))
}

#[inline(always)]
fn clip_affine_2d(
    lo: i32,
    hi: i32,
    rx0: i32,
    ry0: i32,
    pa: i32,
    pc: i32,
    w: i32,
    h: i32,
) -> Option<(i32, i32)> {
    let (x0, x1) = clip_affine_axis(lo, hi, rx0, pa, w)?;
    let (y0, y1) = clip_affine_axis(lo, hi, ry0, pc, h)?;
    let a = x0.max(y0);
    let b = x1.min(y1);
    (a < b).then_some((a, b))
}

/// Compact pre-decoded OAM entry (24 bytes; 128 entries = 3 KB, fits inside L1 cache).
#[derive(Clone, Copy, Default)]
struct OamEntry {
    tile: u16,
    x0: i16,
    pa: i16,
    pb: i16,
    pc: i16,
    pd: i16,
    y0: u8,
    w: u8,
    h: u8,
    aw: u8,
    ah: u8,
    sx_start: u8,
    sx_end: u8,
    tpr_shift: u8,
    mode: u8,
    flags: u8,
    oprio: u8,
    pal16_base: u8,
}

impl OamEntry {
    #[inline(always)]
    fn active(&self) -> bool { self.flags & OBJ_FLAG_ACTIVE != 0 }
    #[inline(always)]
    fn rotscale(&self) -> bool { self.flags & OBJ_FLAG_ROTSCALE != 0 }
    #[inline(always)]
    fn color256(&self) -> bool { self.flags & OBJ_FLAG_COLOR256 != 0 }
    #[inline(always)]
    fn hflip(&self) -> bool { self.flags & OBJ_FLAG_HFLIP != 0 }
    #[inline(always)]
    fn vflip(&self) -> bool { self.flags & OBJ_FLAG_VFLIP != 0 }

    #[inline]
    fn decode(oam: &[u8], oam_base: usize, idx: usize) -> Self {
        let at = oam_base + idx * 8;
        let a0 = rd16(oam, at);
        let rotscale = a0 & 0x100 != 0;
        if !rotscale && a0 & 0x200 != 0 {
            return Self::default();
        }
        let a1 = rd16(oam, at + 2);
        let shape = ((a0 >> 14) & 3) as usize;
        if shape == 3 {
            return Self::default();
        }
        let (w, h) = OBJ_SIZES[shape * 4 + ((a1 >> 14) & 3) as usize];
        let (aw, ah) = if rotscale && a0 & 0x200 != 0 { (w * 2, h * 2) } else { (w, h) };
        let x0 = {
            let x = (a1 & 0x1FF) as i32;
            if x >= 256 { x - 512 } else { x }
        };
        if x0 >= 256 || x0 + i32::from(aw) <= 0 {
            return Self::default();
        }
        let (pa, pb, pc, pd) = if rotscale {
            let g = oam_base + (((a1 >> 9) & 0x1F) as usize) * 32;
            let p = |o: usize| i16::from_le_bytes([oam[g + o], oam[g + o + 1]]);
            (p(6), p(14), p(22), p(30))
        } else {
            (0x100, 0, 0, 0x100)
        };
        let a2 = rd16(oam, at + 4);
        let mut flags = OBJ_FLAG_ACTIVE;
        if rotscale { flags |= OBJ_FLAG_ROTSCALE; }
        if a0 & 0x2000 != 0 { flags |= OBJ_FLAG_COLOR256; }
        if !rotscale && a1 & 0x1000 != 0 { flags |= OBJ_FLAG_HFLIP; }
        if !rotscale && a1 & 0x2000 != 0 { flags |= OBJ_FLAG_VFLIP; }
        let sx_start = if x0 < 0 { (-x0) as u8 } else { 0 };
        let sx_end = u32::from(aw).min((256 - x0) as u32) as u8;
        Self {
            tile: a2 & 0x3FF,
            x0: x0 as i16,
            pa,
            pb,
            pc,
            pd,
            y0: (a0 & 0xFF) as u8,
            w,
            h,
            aw,
            ah,
            sx_start,
            sx_end,
            tpr_shift: (w >> 3).trailing_zeros() as u8,
            mode: ((a0 >> 10) & 3) as u8,
            flags,
            oprio: ((a2 >> 10) & 3) as u8,
            pal16_base: (((a2 >> 12) & 0xF) as u8) << 4,
        }
    }
}

/// Compute the 1 or 2 contiguous visible scanline intervals in `0..192` covered by `[y0, y0 + ah) mod 256`.
#[inline(always)]
fn obj_y_ranges(y0: u8, ah: u8) -> (usize, usize, usize, usize) {
    let start = usize::from(y0);
    let end = start + usize::from(ah);
    if end <= 256 {
        (start.min(192), end.min(192), 0, 0)
    } else {
        (0, (end - 256).min(192), start.min(192), 192)
    }
}

/// Non-serialized per-engine scanline bucket table rebuilt whenever `oam_version` changes.
struct OamEngineCache {
    oam_version: u32,
    entries: [OamEntry; 128],
    starts: [u16; 192],
    counts: [u8; 192],
    buckets: Vec<u8>,
}

impl Default for OamEngineCache {
    fn default() -> Self {
        Self {
            oam_version: 0,
            entries: [OamEntry::default(); 128],
            starts: [0; 192],
            counts: [0; 192],
            buckets: Vec::new(),
        }
    }
}

impl OamEngineCache {
    fn invalidate(&mut self) {
        self.oam_version = 0;
    }

    fn ensure_fresh(&mut self, engine_b: bool, oam: &[u8], version: u32) {
        if self.oam_version == version {
            return;
        }
        self.oam_version = version;
        let oam_base = if engine_b { 0x400usize } else { 0 };
        let mut line_counts = [0u8; 192];

        for (i, slot) in self.entries.iter_mut().enumerate() {
            let e = OamEntry::decode(oam, oam_base, i);
            *slot = e;
            if !e.active() {
                continue;
            }
            let (a0, a1, b0, b1) = obj_y_ranges(e.y0, e.ah);
            for cnt in &mut line_counts[a0..a1] {
                *cnt += 1;
            }
            for cnt in &mut line_counts[b0..b1] {
                *cnt += 1;
            }
        }

        let mut total = 0usize;
        for y in 0..192usize {
            self.starts[y] = total as u16;
            self.counts[y] = line_counts[y];
            total += line_counts[y] as usize;
        }
        self.buckets.resize(total, 0);
        let mut cursors = self.starts;
        for (i, e) in self.entries.iter().enumerate() {
            if !e.active() {
                continue;
            }
            let idx = i as u8;
            let (a0, a1, b0, b1) = obj_y_ranges(e.y0, e.ah);
            for cur in &mut cursors[a0..a1] {
                self.buckets[*cur as usize] = idx;
                *cur += 1;
            }
            for cur in &mut cursors[b0..b1] {
                self.buckets[*cur as usize] = idx;
                *cur += 1;
            }
        }
    }
}

/// Compact per-scanline OBJ composition buffer.
/// Bit 15 of `color[x]` stores the semi-transparent flag, `objwin` is a 256-bit mask,
/// and `open_prio` packs four 16-bit open-pixel counts (one per priority `0..=3`).
struct ObjLine {
    color: [u16; 256],
    prio: [u8; 256],
    objwin: [u64; 4],
    open_prio: u64,
    min_x: [u16; 4],
    max_x: [u16; 4],
    has_semi: bool,
    has_objwin: bool,
}

impl ObjLine {
    #[inline]
    fn empty() -> Self {
        Self {
            color: [0; 256],
            prio: [0xFF; 256],
            objwin: [0; 4],
            open_prio: OPEN_PRIO_INIT,
            min_x: [256; 4],
            max_x: [0; 4],
            has_semi: false,
            has_objwin: false,
        }
    }

    #[inline(always)]
    fn is_prio_full(&self, oprio: u8) -> bool {
        ((self.open_prio >> (u32::from(oprio) << 4)) & 0xFFFF) == 0
    }

    #[inline(always)]
    fn is_prio0_full(&self) -> bool {
        (self.open_prio & 0xFFFF) == 0
    }

    #[inline(always)]
    fn record_px(&mut self, x: usize, color_and_semi: u16, oprio: u8) {
        let old_p = self.prio[x];
        self.color[x] = color_and_semi;
        self.prio[x] = oprio;
        self.open_prio -= OPEN_PRIO_DEC[usize::from(old_p.min(4))][usize::from(oprio)];
    }

    #[inline(always)]
    fn note_span(&mut self, oprio: u8, lo: u16, hi_inclusive: u16) {
        let p_idx = usize::from(oprio);
        if lo < self.min_x[p_idx] {
            self.min_x[p_idx] = lo;
        }
        if hi_inclusive > self.max_x[p_idx] {
            self.max_x[p_idx] = hi_inclusive;
        }
    }

    #[inline(always)]
    fn set_objwin(&mut self, x: usize) {
        self.objwin[x >> 6] |= 1u64 << (x & 63);
        self.has_objwin = true;
    }

    #[inline(always)]
    fn is_objwin_set(&self, x: usize) -> bool {
        (self.objwin[x >> 6] & (1u64 << (x & 63))) != 0
    }
}

/// Optional decoupled under-layer capture buffers used only when `needs_blend` is true.
/// Keeps ALL blend math out of BG/OBJ inner loops for minimal I-cache footprint and zero spills.
struct BlendPairBufs {
    top_state: [u8; 256],   // `ST_DONE` = no blend needed; else `0..=4`, `ST_SEMI_OBJ`, or `0x40|a`
    under_col: [u16; 256],
    under_layer: [u8; 256],
}

impl BlendPairBufs {
    #[inline]
    fn new() -> Self {
        Self {
            top_state: [ST_DONE; 256],
            under_col: [0; 256],
            under_layer: [5; 256],
        }
    }
}

/// Tiny per-pixel emit descriptor shared across all BG kernels (zero blend math inside BG loops!).
#[derive(Clone, Copy)]
struct LayerTarget {
    /// State tag stored on first opaque write when blending applies:
    /// `ST_DONE` = finalized, `0..=4` = alpha top awaiting under, `0x20 | bg` = bright/dark top.
    open_tag: u8,
    /// Whether `top_state` recording is active on this scanline.
    capture_pair: bool,
    /// Whether `wmask` window checks are active.
    has_win: bool,
}

#[inline(always)]
fn emit_top_down_px(
    x: usize,
    col: u16,
    bg_u8: u8,
    st: u8,
    wm: u8,
    tgt: LayerTarget,
    line: &mut [u16; 256],
    state: &mut [u8; 256],
    pair: Option<&mut BlendPairBufs>,
) {
    if st == ST_OPEN {
        line[x] = col;
        let tag = tgt.open_tag;
        if tag == ST_DONE || (tgt.has_win && wm & 0x20 == 0) {
            state[x] = ST_DONE;
        } else if (tag & 0x20) != 0 {
            if let Some(p) = pair {
                p.top_state[x] = tag;
            }
            state[x] = ST_DONE;
        } else {
            state[x] = tag;
        }
    } else if tgt.capture_pair {
        if let Some(p) = pair {
            p.top_state[x] = st;
            p.under_col[x] = col;
            p.under_layer[x] = bg_u8;
        }
        state[x] = ST_DONE;
    }
}

#[inline(always)]
fn all_pixels_done(state: &[u8; 256]) -> bool {
    state.chunks_exact(16).all(|c| {
        u128::from_le_bytes(c.try_into().expect("16B state"))
            == 0xFEFE_FEFE_FEFE_FEFE_FEFE_FEFE_FEFE_FEFE
    })
}

pub struct NdsPpu {
    pub cycle_accumulator: u32,
    pub frame_completed: bool,
    pub frame_count: u32,
    pub prof_render_ns: u64,
    oam_cache: [OamEngineCache; 2],
}

impl Default for NdsPpu {
    fn default() -> Self {
        Self::new()
    }
}

impl NdsPpu {
    pub fn new() -> Self {
        Self {
            cycle_accumulator: 0,
            frame_completed: false,
            frame_count: 0,
            prof_render_ns: 0,
            oam_cache: [OamEngineCache::default(), OamEngineCache::default()],
        }
    }

    pub fn reset(&mut self) {
        self.cycle_accumulator = 0;
        self.frame_completed = false;
        self.frame_count = 0;
        self.oam_cache[0].invalidate();
        self.oam_cache[1].invalidate();
    }

    /// Advance both 2D engines by `cycles` 33.513982 MHz bus cycles.
    pub fn tick(
        &mut self,
        cycles: u32,
        mmu: &mut NdsMmu,
        video_buffer: &mut [u16],
        render_pixels: bool,
    ) {
        let mut vcount = rd16(&mmu.arm9_io, 6);
        self.cycle_accumulator += cycles;

        loop {
            let dispstat_val = rd16(&mmu.arm9_io, 4);
            let hblank_set = (dispstat_val & (1 << 1)) != 0;

            if !hblank_set && self.cycle_accumulator >= 1536 {
                let d9 = rd16(&mmu.arm9_io, 4) | (1 << 1);
                let d7 = rd16(&mmu.arm7_io, 4) | (1 << 1);
                if (d9 & (1 << 4)) != 0 { mmu.trigger_interrupt_arm9(1 << 1); }
                if (d7 & (1 << 4)) != 0 { mmu.trigger_interrupt_arm7(1 << 1); }
                mmu.arm9_io[4..6].copy_from_slice(&d9.to_le_bytes());
                mmu.arm7_io[4..6].copy_from_slice(&d7.to_le_bytes());
                if vcount < 192 {
                    mmu.trigger_hblank_dma();
                }
                continue;
            }

            if self.cycle_accumulator >= 2130 {
                self.cycle_accumulator -= 2130;
                vcount = (vcount + 1) % 263;
                mmu.set_vcount(vcount);

                let mut d9 = rd16(&mmu.arm9_io, 4) & !(1 << 1);
                let mut d7 = rd16(&mmu.arm7_io, 4) & !(1 << 1);

                if vcount == 192 {
                    self.frame_completed = true;
                    self.frame_count = self.frame_count.wrapping_add(1);
                    d9 |= 1;
                    d7 |= 1;
                    if (d9 & (1 << 3)) != 0 { mmu.trigger_interrupt_arm9(1 << 0); }
                    if (d7 & (1 << 3)) != 0 { mmu.trigger_interrupt_arm7(1 << 0); }
                    mmu.has_3d_activity = false;
                    mmu.gx.engine.present();
                    mmu.trigger_vblank_dma();
                } else if vcount == 0 {
                    d9 &= !1;
                    d7 &= !1;
                }

                for (d, is_arm9) in [(&mut d9, true), (&mut d7, false)] {
                    if vcount == vcount_setting(*d) {
                        *d |= 1 << 2;
                        if (*d & (1 << 5)) != 0 {
                            if is_arm9 { mmu.trigger_interrupt_arm9(1 << 2); }
                            else { mmu.trigger_interrupt_arm7(1 << 2); }
                        }
                    } else {
                        *d &= !(1 << 2);
                    }
                }

                mmu.arm9_io[4..6].copy_from_slice(&d9.to_le_bytes());
                mmu.arm7_io[4..6].copy_from_slice(&d7.to_le_bytes());

                if render_pixels && vcount < 192 {
                    mmu.gx.engine.prepare_front();
                    let prof_t0 = mmu.prof_cpu_on.then(std::time::Instant::now);
                    self.render_scanline_cached(vcount, mmu, video_buffer);
                    if let Some(t0) = prof_t0 {
                        self.prof_render_ns =
                            self.prof_render_ns.wrapping_add(t0.elapsed().as_nanos() as u64);
                    }
                }
                continue;
            }
            break;
        }
    }

    /// Render a single scanline without mutating the internal OAM bucket cache.
    pub fn render_scanline(&self, ly: u16, mmu: &NdsMmu, video_buffer: &mut [u16]) {
        Self::render_scanline_inner(ly, mmu, video_buffer, None);
    }

    /// Render a single scanline using the `oam_version`-keyed per-scanline bucket cache.
    pub fn render_scanline_cached(&mut self, ly: u16, mmu: &NdsMmu, video_buffer: &mut [u16]) {
        Self::render_scanline_inner(ly, mmu, video_buffer, Some(&mut self.oam_cache));
    }

    fn render_scanline_inner(
        ly: u16,
        mmu: &NdsMmu,
        video_buffer: &mut [u16],
        oam_cache: Option<&mut [OamEngineCache; 2]>,
    ) {
        if ly >= 192 || video_buffer.len() < 256 * 384 {
            return;
        }
        let a_on_top = (mmu.arm9_io[0x305] & 0x80) != 0;
        let line_off = ly as usize * 256;
        let (top_half, bottom_half) = video_buffer.split_at_mut(192 * 256);
        let top_slice: &mut [u16; 256] = (&mut top_half[line_off..line_off + 256])
            .try_into()
            .expect("top scanline width");
        let bot_slice: &mut [u16; 256] = (&mut bottom_half[line_off..line_off + 256])
            .try_into()
            .expect("bottom scanline width");

        let (cache_a, cache_b) = match oam_cache {
            Some([a, b]) => (Some(a), Some(b)),
            None => (None, None),
        };
        if a_on_top {
            Self::render_engine_line(false, ly, mmu, cache_a, top_slice);
            Self::render_engine_line(true, ly, mmu, cache_b, bot_slice);
        } else {
            Self::render_engine_line(true, ly, mmu, cache_b, top_slice);
            Self::render_engine_line(false, ly, mmu, cache_a, bot_slice);
        }

        if mmu.buttons.nds_touch_pressed {
            let tx = mmu.buttons.nds_touch_x as usize;
            let ty = mmu.buttons.nds_touch_y as usize;
            if (ly as usize == ty || ly as usize == ty + 1) && ty < 192 && tx < 256 {
                bot_slice[tx] = 0x03FF;
                if tx + 1 < 256 {
                    bot_slice[tx + 1] = 0x03FF;
                }
            }
        }
    }

    fn render_engine_line(
        engine_b: bool,
        ly: u16,
        mmu: &NdsMmu,
        oam_cache: Option<&mut OamEngineCache>,
        line: &mut [u16; 256],
    ) {
        let io = if engine_b { 0x1000usize } else { 0 };
        let dispcnt = u32::from_le_bytes(mmu.arm9_io[io..io + 4].try_into().expect("dispcnt"));
        let pal_base = if engine_b { 0x400usize } else { 0 };
        let backdrop = rd16(&mmu.palette_ram, pal_base) & 0x7FFF;

        match (dispcnt >> 16) & 3 {
            0 => line.fill(0x7FFF),
            1 => {
                let objs = if dispcnt & 0x1000 != 0 {
                    Self::draw_objs(engine_b, ly, dispcnt, mmu, oam_cache)
                } else {
                    None
                };

                let has_win = (dispcnt >> 13) & 7 != 0;
                let (wmask, win_union, win_and) = if has_win {
                    Self::build_window_mask(io, ly, dispcnt, mmu, objs.as_ref())
                } else {
                    ([0x3F; 256], 0x3F, 0x3F)
                };
                let obj_has_win = has_win && (win_and & 0x10) == 0;
                let bld_has_win = has_win && (win_and & 0x20) == 0;

                let bldcnt = rd16(&mmu.arm9_io, io + 0x50);
                let raw_effect = (bldcnt >> 6) & 3;
                let has_semi = objs.as_ref().is_some_and(|o| o.has_semi);
                let has_3d_enabled = !engine_b && (dispcnt & 0x8) != 0;
                let effect = if !has_win || win_union & 0x20 != 0 { raw_effect } else { 0 };
                let first = u32::from(bldcnt) & 0x3F;
                let second = (u32::from(bldcnt) >> 8) & 0x3F;
                let needs_pair = effect != 0 || has_semi || has_3d_enabled;

                let mut state = [ST_OPEN; 256];
                let mut pair = needs_pair.then(BlendPairBufs::new);
                let mut all_open = true;
                let mut all_done = false;
                if !needs_pair {
                    line.fill(backdrop);
                }

                let bg_enable_bits = (dispcnt >> 8) & 0xF;
                let disp_mode = (dispcnt & 7) as usize;
                let any_2d_bg =
                    bg_enable_bits & if !engine_b && (dispcnt & 0x8) != 0 { 0xE } else { 0xF } != 0;
                let bg_slots = any_2d_bg.then(|| SlotTable::<BG_TABLE_SLOTS>::from_bg(&mmu.vram, engine_b));
                let mut bg_pal_cache: Option<[u16; 256]> = None;

                let mosaic = rd16(&mmu.arm9_io, io + 0x4C);
                let bg_mos_h = (mosaic as usize & 0xF) + 1;
                let bg_mos_v = ((mosaic >> 4) as usize & 0xF) + 1;

                // BG kind table: 0=text, 1=affine(8bpp), 2=extended, 3=large bitmap
                const BG_KIND: [[u8; 4]; 8] = [
                    [0, 0, 0, 0], // mode 0
                    [0, 0, 0, 1], // mode 1
                    [0, 0, 1, 1], // mode 2
                    [0, 0, 0, 2], // mode 3
                    [0, 0, 1, 2], // mode 4
                    [0, 0, 2, 2], // mode 5
                    [0, 0, 3, 0], // mode 6 (BG2 large bitmap; BG0=3D)
                    [0, 0, 0, 0], // mode 7
                ];

                // Top-to-bottom priority order: OBJ beats BG0 beats BG1 beats BG2 beats BG3.
                // Blend/brighten math is completely decoupled into `apply_bldcnt_post`!
                for prio in 0..4u32 {
                    if all_done {
                        break;
                    }
                    if let Some(o) = &objs {
                        let p_idx = prio as usize;
                        let lo = o.min_x[p_idx] as usize;
                        let hi = o.max_x[p_idx] as usize;
                        if lo <= hi && (!obj_has_win || win_union & 0x10 != 0) {
                            let prio_u8 = prio as u8;
                            let mut touched = false;
                            if !needs_pair {
                                if obj_has_win {
                                    for x in lo..=hi {
                                        if state[x] == ST_OPEN && o.prio[x] == prio_u8 && wmask[x] & 0x10 != 0 {
                                            line[x] = o.color[x] & 0x7FFF;
                                            state[x] = ST_DONE;
                                            touched = true;
                                        }
                                    }
                                } else {
                                    for x in lo..=hi {
                                        if state[x] == ST_OPEN && o.prio[x] == prio_u8 {
                                            line[x] = o.color[x] & 0x7FFF;
                                            state[x] = ST_DONE;
                                            touched = true;
                                        }
                                    }
                                }
                            } else {
                                let obj_skip = effect == 0 || (first >> 4) & 1 == 0;
                                let obj_tag = if effect == 1 {
                                    4u8
                                } else if effect == 2 || effect == 3 {
                                    // Record winner for brighten/darken post-pass (no under needed).
                                    4u8 | 0x20
                                } else {
                                    ST_DONE
                                };
                                for x in lo..=hi {
                                    let st = state[x];
                                    if st == ST_DONE || o.prio[x] != prio_u8 {
                                        continue;
                                    }
                                    let wm = if obj_has_win || bld_has_win { wmask[x] } else { 0x3F };
                                    if obj_has_win && wm & 0x10 == 0 {
                                        continue;
                                    }
                                    let raw = o.color[x];
                                    let col = raw & 0x7FFF;
                                    touched = true;
                                    if st == ST_OPEN {
                                        line[x] = col;
                                        if raw & 0x8000 != 0 {
                                            state[x] = ST_SEMI_OBJ;
                                        } else if obj_skip || (bld_has_win && wm & 0x20 == 0) {
                                            state[x] = ST_DONE;
                                        } else if effect == 1 {
                                            state[x] = 4;
                                        } else {
                                            if let Some(p) = pair.as_mut() {
                                                p.top_state[x] = obj_tag;
                                            }
                                            state[x] = ST_DONE;
                                        }
                                    } else {
                                        if let Some(p) = pair.as_mut() {
                                            p.top_state[x] = st;
                                            p.under_col[x] = col;
                                            p.under_layer[x] = 4;
                                        }
                                        state[x] = ST_DONE;
                                    }
                                }
                            }
                            if touched {
                                all_open = false;
                                all_done = all_pixels_done(&state);
                            }
                        }
                    }

                    if bg_enable_bits == 0 || all_done {
                        continue;
                    }
                    for bg in 0..4usize {
                        if all_done {
                            break;
                        }
                        if (bg_enable_bits >> bg) & 1 == 0 {
                            continue;
                        }
                        if has_win && (win_union & (1u8 << bg)) == 0 {
                            continue;
                        }
                        if disp_mode == 6 && bg != 0 && bg != 2 {
                            continue;
                        }
                        let is_3d = !engine_b && bg == 0 && (dispcnt & 0x8) != 0;
                        let bgcnt = rd16(&mmu.arm9_io, io + 8 + bg * 2);
                        if (bgcnt & 3) as u32 != prio {
                            continue;
                        }
                        if is_3d {
                            let base = ly as usize * 256;
                            let fb_row = &mmu.gx.engine.fb[base..base + 256];
                            let fa_row = &mmu.gx.engine.fb_alpha[base..base + 256];
                            let bld_0 = effect != 0 && (first & 1) != 0;
                            let mut touched = false;
                            for x in 0..256usize {
                                let st = state[x];
                                if st == ST_DONE {
                                    continue;
                                }
                                let wm = if has_win { wmask[x] } else { 0x3F };
                                if has_win && wm & 1 == 0 {
                                    continue;
                                }
                                let px = fb_row[x];
                                if px & 0x8000 == 0 {
                                    continue;
                                }
                                let col = px & 0x7FFF;
                                let alpha = fa_row[x];
                                touched = true;
                                if st == ST_OPEN {
                                    line[x] = col;
                                    let win_bld = !has_win || wm & 0x20 != 0;
                                    if alpha < 31 && win_bld {
                                        state[x] = 0x40 | alpha;
                                    } else if bld_0 && win_bld {
                                        if effect == 1 {
                                            state[x] = 0;
                                        } else {
                                            if let Some(p) = pair.as_mut() {
                                                p.top_state[x] = 0x20;
                                            }
                                            state[x] = ST_DONE;
                                        }
                                    } else {
                                        state[x] = ST_DONE;
                                    }
                                } else {
                                    if let Some(p) = pair.as_mut() {
                                        p.top_state[x] = st;
                                        p.under_col[x] = col;
                                        p.under_layer[x] = 0;
                                    }
                                    state[x] = ST_DONE;
                                }
                            }
                            if touched {
                                all_open = false;
                                all_done = all_pixels_done(&state);
                            }
                            continue;
                        }
                        let Some(slots) = bg_slots.as_ref().filter(|s| s.any_mapped) else {
                            continue;
                        };
                        let use_ly = if bgcnt & 0x40 != 0 && bg_mos_v > 1 {
                            (ly as usize / bg_mos_v * bg_mos_v) as u16
                        } else {
                            ly
                        };
                        let bg_has_win = has_win && (win_and & (1u8 << bg)) == 0;
                        let bld_bg = effect != 0 && (first >> bg) & 1 != 0;
                        let open_tag = if !needs_pair || !bld_bg {
                            ST_DONE
                        } else if effect == 1 {
                            bg as u8
                        } else {
                            0x20 | bg as u8
                        };
                        let tgt = LayerTarget {
                            open_tag,
                            capture_pair: needs_pair,
                            has_win: bg_has_win || (bld_has_win && open_tag != ST_DONE),
                        };
                        match BG_KIND[disp_mode.min(7)][bg] {
                            0 => {
                                let pal = bg_pal_cache
                                    .get_or_insert_with(|| load_pal256(&mmu.palette_ram, pal_base));
                                Self::draw_text_bg(
                                    engine_b, bg, dispcnt, bgcnt, use_ly, mmu, slots, pal,
                                    tgt, &wmask, bg_mos_h, line, &mut state, pair.as_mut(), &mut all_open,
                                );
                            }
                            1 => {
                                let pal = bg_pal_cache
                                    .get_or_insert_with(|| load_pal256(&mmu.palette_ram, pal_base));
                                Self::draw_affine_bg(
                                    io, bg, bgcnt, use_ly, mmu, slots, pal,
                                    tgt, &wmask, line, &mut state, pair.as_mut(), &mut all_open,
                                );
                            }
                            2 => {
                                if (bgcnt & 0x84) == 0x84 {
                                    Self::draw_ext_direct_bitmap(
                                        io, bg, bgcnt, use_ly, mmu, slots,
                                        tgt, &wmask, line, &mut state, pair.as_mut(), &mut all_open,
                                    );
                                } else {
                                    let pal = bg_pal_cache
                                        .get_or_insert_with(|| load_pal256(&mmu.palette_ram, pal_base));
                                    Self::draw_ext_paletted_bg(
                                        io, bg, bgcnt, use_ly, mmu, slots, pal,
                                        tgt, &wmask, line, &mut state, pair.as_mut(), &mut all_open,
                                    );
                                }
                            }
                            3 => {
                                let pal = bg_pal_cache
                                    .get_or_insert_with(|| load_pal256(&mmu.palette_ram, pal_base));
                                Self::draw_large_bitmap(
                                    bgcnt, use_ly, mmu, slots, pal,
                                    tgt, &wmask, line, &mut state, pair.as_mut(), &mut all_open,
                                );
                            }
                            _ => {}
                        }
                        if !all_open {
                            all_done = all_pixels_done(&state);
                        }
                    }
                }

                if let Some(p) = pair.as_ref() {
                    Self::apply_bldcnt_post(
                        io, effect, first, second, mmu, backdrop, bld_has_win, &wmask,
                        &state, p, line,
                    );
                }
            }
            2 => {
                let bank = (dispcnt >> 18) & 3;
                let base = (bank * 0x20000 + u32::from(ly) * 512) as usize;
                let view = mmu.vram.lcdc_view();
                if let Some(src) = view.row_slice(base, 512) {
                    for (px, b) in line.iter_mut().zip(src.chunks_exact(2)) {
                        *px = u16::from_le_bytes([b[0], b[1]]) & 0x7FFF;
                    }
                } else {
                    for (x, px) in line.iter_mut().enumerate() {
                        *px = view.read_u16(base + x * 2) & 0x7FFF;
                    }
                }
            }
            _ => line.fill(backdrop),
        }

        let bright = rd16(&mmu.arm9_io, io + 0x6C);
        let f = (bright as u32 & 0x1F).min(16);
        if f > 0 {
            match (bright >> 14) & 3 {
                1 if f == 16 => line.fill(0x7FFF),
                1 => {
                    for p in line.iter_mut() {
                        *p = Self::brighten(*p, f);
                    }
                }
                2 if f == 16 => line.fill(0),
                2 => {
                    for p in line.iter_mut() {
                        *p = Self::darken(*p, f);
                    }
                }
                _ => {}
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn apply_bldcnt_post(
        io: usize,
        effect: u16,
        first: u32,
        second: u32,
        mmu: &NdsMmu,
        backdrop: u16,
        has_win: bool,
        wmask: &[u8; 256],
        state: &[u8; 256],
        p: &BlendPairBufs,
        line: &mut [u16; 256],
    ) {
        let bldalpha = rd16(&mmu.arm9_io, io + 0x52);
        let eva = (u32::from(bldalpha) & 0x1F).min(16);
        let evb = ((u32::from(bldalpha) >> 8) & 0x1F).min(16);
        let evy = (u32::from(mmu.arm9_io[io + 0x54]) & 0x1F).min(16);
        let no_clamp = eva + evb <= 16;
        let bd_effect = effect != 0 && (first >> 5) & 1 != 0;
        let bd_alpha = effect == 1 && bd_effect && (second >> 5) & 1 != 0;

        // Fast specialized pass for the dominant alpha-blend case (also covers semi-OBJ identically).
        if effect == 1 && no_clamp {
            let bd_out = if bd_alpha {
                Self::alpha_blend_noclamp(backdrop, backdrop, eva, evb)
            } else {
                backdrop
            };
            for x in 0..256usize {
                let st = state[x];
                let (top_st, under_col, under_layer) = if st != ST_DONE {
                    (st, backdrop, 5u8)
                } else {
                    let ts = p.top_state[x];
                    if ts == ST_DONE {
                        continue;
                    }
                    (ts, p.under_col[x], p.under_layer[x])
                };
                if top_st == ST_OPEN {
                    line[x] = if !has_win || (wmask[x] & 0x20) != 0 {
                        bd_out
                    } else {
                        backdrop
                    };
                } else if (top_st & 0x40) != 0 {
                    let a = u32::from(top_st & 0x1F);
                    line[x] = Self::alpha_blend_31_unit(line[x], under_col, a, 31 - a);
                } else if (second >> under_layer) & 1 != 0 {
                    line[x] = Self::alpha_blend_noclamp(line[x], under_col, eva, evb);
                }
            }
            return;
        }

        for x in 0..256usize {
            let st = state[x];
            let (top_st, under_col, under_layer) = if st != ST_DONE {
                (st, backdrop, 5u8)
            } else {
                let ts = p.top_state[x];
                if ts == ST_DONE {
                    continue;
                }
                (ts, p.under_col[x], p.under_layer[x])
            };

            if top_st == ST_OPEN {
                let win_bld = !has_win || (wmask[x] & 0x20) != 0;
                line[x] = if win_bld && bd_effect {
                    match effect {
                        1 if bd_alpha => {
                            if no_clamp { Self::alpha_blend_noclamp(backdrop, backdrop, eva, evb) }
                            else { Self::alpha_blend(backdrop, backdrop, eva, evb) }
                        }
                        2 => Self::brighten(backdrop, evy),
                        3 => Self::darken(backdrop, evy),
                        _ => backdrop,
                    }
                } else {
                    backdrop
                };
            } else if (top_st & 0x20) != 0 && (top_st & 0xC0) == 0 {
                // Brighten/darken top pixel recorded directly during top-down pass.
                if !has_win || (wmask[x] & 0x20) != 0 {
                    line[x] = if effect == 2 {
                        Self::brighten(line[x], evy)
                    } else {
                        Self::darken(line[x], evy)
                    };
                }
            } else if (top_st & 0x40) != 0 {
                let a = u32::from(top_st & 0x1F);
                line[x] = Self::alpha_blend_31_unit(line[x], under_col, a, 31 - a);
            } else if top_st == ST_SEMI_OBJ {
                if (second >> under_layer) & 1 != 0 {
                    line[x] = if no_clamp {
                        Self::alpha_blend_noclamp(line[x], under_col, eva, evb)
                    } else {
                        Self::alpha_blend(line[x], under_col, eva, evb)
                    };
                } else if effect != 0 && (!has_win || (wmask[x] & 0x20) != 0) && (first >> 4) & 1 != 0 {
                    line[x] = match effect {
                        2 => Self::brighten(line[x], evy),
                        3 => Self::darken(line[x], evy),
                        _ => line[x],
                    };
                }
            } else if (second >> under_layer) & 1 != 0 {
                line[x] = if no_clamp {
                    Self::alpha_blend_noclamp(line[x], under_col, eva, evb)
                } else {
                    Self::alpha_blend(line[x], under_col, eva, evb)
                };
            }
        }
    }

    /// Build the per-pixel window control mask plus conservative `(union, and)` bitmasks across the scanline.
    fn build_window_mask(
        io: usize,
        ly: u16,
        dispcnt: u32,
        mmu: &NdsMmu,
        objs: Option<&ObjLine>,
    ) -> ([u8; 256], u8, u8) {
        let win_enable = (dispcnt >> 13) & 7;
        if win_enable == 0 {
            return ([0x3F; 256], 0x3F, 0x3F);
        }
        let winin = rd16(&mmu.arm9_io, io + 0x48);
        let winout = rd16(&mmu.arm9_io, io + 0x4A);
        let out_bits = (winout & 0x3F) as u8;
        let mut m = [out_bits; 256];
        let mut union = out_bits;
        let mut and_mask = out_bits;

        if (win_enable & 4) != 0 {
            if let Some(o) = objs {
                if o.has_objwin {
                    let objw = ((winout >> 8) & 0x3F) as u8;
                    union |= objw;
                    and_mask &= objw;
                    for (wi, &word) in o.objwin.iter().enumerate() {
                        let mut bits = word;
                        let base = wi << 6;
                        while bits != 0 {
                            let bit = bits.trailing_zeros() as usize;
                            m[base + bit] = objw;
                            bits &= bits - 1;
                        }
                    }
                }
            }
        }
        for w in [1usize, 0] {
            if (win_enable >> w) & 1 == 0 {
                continue;
            }
            let h = rd16(&mmu.arm9_io, io + 0x40 + w * 2);
            let v = rd16(&mmu.arm9_io, io + 0x44 + w * 2);
            let (y1, y2) = (v >> 8, v & 0xFF);
            let in_y = if y1 <= y2 { ly >= y1 && ly < y2 } else { ly >= y1 || ly < y2 };
            if !in_y {
                continue;
            }
            let bits = (if w == 0 { winin } else { winin >> 8 }) as u8 & 0x3F;
            let (x1, x2) = ((h >> 8) as usize, (h & 0xFF) as usize);
            if x1 <= x2 {
                let end = x2.min(256);
                if x1 < end {
                    m[x1..end].fill(bits);
                    union |= bits;
                    and_mask &= bits;
                }
            } else {
                let s = x1.min(256);
                if s < 256 {
                    m[s..].fill(bits);
                    union |= bits;
                    and_mask &= bits;
                }
                let e = x2.min(256);
                if e > 0 {
                    m[..e].fill(bits);
                    union |= bits;
                    and_mask &= bits;
                }
            }
        }
        (m, union, and_mask)
    }

    /// Exact packed RGB555 brighten matching `v + (31 - v) * f / 16` for all `f` in `0..=16`.
    #[inline(always)]
    fn brighten(c: u16, f: u32) -> u16 {
        let cu = u32::from(c);
        let rb = cu & 0x7C1F;
        let g = cu & 0x03E0;
        let rb_out = (rb + (((0x7C1F - rb) * f) >> 4)) & 0x7C1F;
        let g_out = (g + (((0x03E0 - g) * f) >> 4)) & 0x03E0;
        (rb_out | g_out) as u16
    }

    /// Exact packed RGB555 darken matching `v - v * f / 16` for all `f` in `0..=16`.
    #[inline(always)]
    fn darken(c: u16, f: u32) -> u16 {
        let cu = u32::from(c);
        let rb = cu & 0x7C1F;
        let g = cu & 0x03E0;
        let rb_out = rb - (((rb * f) >> 4) & 0x7C1F);
        let g_out = g - (((g * f) >> 4) & 0x03E0);
        (rb_out | g_out) as u16
    }

    /// Exact packed RGB555 alpha blend when `eva + evb <= 16` (no per-channel saturation needed).
    #[inline(always)]
    fn alpha_blend_noclamp(top: u16, under: u16, eva: u32, evb: u32) -> u16 {
        let t = u32::from(top);
        let u = u32::from(under);
        let rb = (((t & 0x7C1F) * eva + (u & 0x7C1F) * evb) >> 4) & 0x7C1F;
        let g = (((t & 0x03E0) * eva + (u & 0x03E0) * evb) >> 4) & 0x03E0;
        (rb | g) as u16
    }

    /// Exact RGB555 alpha blend matching `((t * eva + u * evb) / 16).min(31)` for all `eva, evb` in `0..=16`.
    #[inline(always)]
    fn alpha_blend(top: u16, under: u16, eva: u32, evb: u32) -> u16 {
        if eva + evb <= 16 {
            return Self::alpha_blend_noclamp(top, under, eva, evb);
        }
        let ch = |t: u32, u: u32| ((t * eva + u * evb) >> 4).min(31);
        let t = u32::from(top);
        let u = u32::from(under);
        (ch(t & 31, u & 31)
            | (ch((t >> 5) & 31, (u >> 5) & 31) << 5)
            | (ch((t >> 10) & 31, (u >> 10) & 31) << 10)) as u16
    }

    /// Exact packed RGB555 alpha blend for unit-sum 3D alpha (`a + b == 31`).
    /// Uses `(x + 1 + (x >> 5)) >> 5`, which equals `x / 31` for all `x` in `0..=961`.
    #[inline(always)]
    fn alpha_blend_31_unit(top: u16, under: u16, a: u32, b: u32) -> u16 {
        let t = u32::from(top);
        let u = u32::from(under);
        let rb = (t & 0x7C1F) * a + (u & 0x7C1F) * b;
        let g = ((t >> 5) & 31) * a + ((u >> 5) & 31) * b;
        let rb_out = ((rb + 0x0401 + ((rb >> 5) & 0x7C1F)) >> 5) & 0x7C1F;
        let g_out = ((g + 1 + (g >> 5)) >> 5) << 5;
        (rb_out | g_out) as u16
    }

    fn draw_objs(
        engine_b: bool,
        ly: u16,
        dispcnt: u32,
        mmu: &NdsMmu,
        oam_cache: Option<&mut OamEngineCache>,
    ) -> Option<ObjLine> {
        let oam_base = if engine_b { 0x400usize } else { 0 };
        let map_1d = dispcnt & 0x10 != 0;
        let boundary = (dispcnt >> 20) & 3;
        let bmp_1d = dispcnt & 0x40 != 0;
        let bmp_bound = (dispcnt >> 22) & 1;
        let winobj_en = (dispcnt >> 13) & 4 != 0;
        let pal_base = if engine_b { 0x600usize } else { 0x200 };
        let ly_u32 = u32::from(ly);

        if let Some(cache) = oam_cache {
            cache.ensure_fresh(engine_b, &mmu.oam, mmu.oam_version);
            let count = cache.counts[ly as usize] as usize;
            if count == 0 {
                return None;
            }
            let slots = ObjSlotTable::from_obj(&mmu.vram, engine_b);
            if !slots.any_mapped {
                return None;
            }
            let obj_pal = load_pal256(&mmu.palette_ram, pal_base);
            let start = cache.starts[ly as usize] as usize;
            let mut out = ObjLine::empty();
            for &idx in &cache.buckets[start..start + count] {
                let e = &cache.entries[idx as usize];
                if e.mode == 2 {
                    if !winobj_en {
                        continue;
                    }
                } else if out.is_prio_full(e.oprio) {
                    continue;
                }
                let row = ly_u32.wrapping_sub(u32::from(e.y0)) & 0xFF;
                Self::draw_single_obj(
                    e, row, map_1d, boundary, bmp_1d, bmp_bound, &obj_pal, &slots, &mut out,
                );
                if !winobj_en && out.is_prio0_full() {
                    break;
                }
            }
            return Some(out);
        }

        let slots = ObjSlotTable::from_obj(&mmu.vram, engine_b);
        if !slots.any_mapped {
            return None;
        }
        let mut obj_pal_cache: Option<[u16; 256]> = None;
        let mut out: Option<ObjLine> = None;
        for i in 0..128usize {
            let e = OamEntry::decode(&mmu.oam, oam_base, i);
            if !e.active() {
                continue;
            }
            let row = ly_u32.wrapping_sub(u32::from(e.y0)) & 0xFF;
            if row >= u32::from(e.ah) {
                continue;
            }
            if e.mode == 2 && !winobj_en {
                continue;
            }
            let dst = out.get_or_insert_with(ObjLine::empty);
            if e.mode != 2 && dst.is_prio_full(e.oprio) {
                continue;
            }
            let obj_pal = obj_pal_cache.get_or_insert_with(|| load_pal256(&mmu.palette_ram, pal_base));
            Self::draw_single_obj(
                &e, row, map_1d, boundary, bmp_1d, bmp_bound, obj_pal, &slots, dst,
            );
            if !winobj_en && dst.is_prio0_full() {
                break;
            }
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_single_obj(
        e: &OamEntry,
        row: u32,
        map_1d: bool,
        boundary: u32,
        bmp_1d: bool,
        bmp_bound: u32,
        obj_pal: &[u16; 256],
        slots: &ObjSlotTable<'_>,
        out: &mut ObjLine,
    ) {
        let w = u32::from(e.w);
        let h = u32::from(e.h);
        let sx_start = u32::from(e.sx_start);
        let sx_end = u32::from(e.sx_end);
        let x0 = i32::from(e.x0);
        let oprio = e.oprio;
        let is_objwin = e.mode == 2;
        let old_open = out.open_prio;

        if e.mode == 3 {
            Self::draw_bitmap_obj(e, row, w, h, sx_start, sx_end, x0, oprio, bmp_1d, bmp_bound, slots, out);
            if out.open_prio != old_open {
                out.note_span(oprio, (x0 + sx_start as i32) as u16, (x0 + sx_end as i32 - 1) as u16);
            }
            return;
        }

        let is_semi = e.mode == 1;
        let semi_bit = if is_semi { 0x8000u16 } else { 0u16 };
        let base_1d = usize::from(e.tile) * (32usize << boundary);
        let tpr_shift = usize::from(e.tpr_shift);

        if e.rotscale() {
            Self::draw_affine_obj(
                e, row, w, h, sx_start, sx_end, x0, oprio, semi_bit, is_objwin,
                map_1d, base_1d, tpr_shift, obj_pal, slots, out,
            );
        } else {
            let py = if e.vflip() { h - 1 - row } else { row } as usize;
            let ty = py >> 3;
            let ipy = py & 7;
            let hflip = e.hflip();
            if e.color256() {
                let row_base = if map_1d {
                    base_1d + ((ty << tpr_shift) << 6) + (ipy << 3)
                } else {
                    (usize::from(e.tile) + (ty << 5)) * 32 + (ipy << 3)
                };
                Self::draw_reg_obj_8bpp(
                    w as usize, sx_start as usize, sx_end as usize, x0, oprio, semi_bit,
                    is_objwin, hflip, row_base, obj_pal, slots, out,
                );
            } else {
                let row_base = if map_1d {
                    base_1d + ((ty << tpr_shift) << 5) + (ipy << 2)
                } else {
                    (usize::from(e.tile) + (ty << 5)) * 32 + (ipy << 2)
                };
                let pbase = usize::from(e.pal16_base);
                let sub_pal: &[u16; 16] = obj_pal[pbase..pbase + 16]
                    .try_into()
                    .expect("16-color obj sub-palette");
                Self::draw_reg_obj_4bpp(
                    w as usize, sx_start as usize, sx_end as usize, x0, oprio, semi_bit,
                    is_objwin, hflip, row_base, sub_pal, slots, out,
                );
            }
        }
        if !is_objwin && out.open_prio != old_open {
            if is_semi {
                out.has_semi = true;
            }
            out.note_span(oprio, (x0 + sx_start as i32) as u16, (x0 + sx_end as i32 - 1) as u16);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_bitmap_obj(
        e: &OamEntry,
        row: u32,
        w: u32,
        h: u32,
        sx_start: u32,
        sx_end: u32,
        x0: i32,
        oprio: u8,
        bmp_1d: bool,
        bmp_bound: u32,
        slots: &ObjSlotTable<'_>,
        out: &mut ObjLine,
    ) {
        let stride = if bmp_1d { w } else if bmp_bound != 0 { 256 } else { 128 };
        let base = if bmp_1d {
            u32::from(e.tile) * (128 << bmp_bound)
        } else {
            let mask_x = if bmp_bound != 0 { 0x1Fu32 } else { 0x0Fu32 };
            let t = u32::from(e.tile);
            ((t & mask_x) * 16) + ((t & !mask_x) * 128)
        } as usize;

        if e.rotscale() {
            let pa = i32::from(e.pa);
            let pb = i32::from(e.pb);
            let pc = i32::from(e.pc);
            let pd = i32::from(e.pd);
            let orig_lo = sx_start as i32;
            let orig_hi = sx_end as i32;
            let dx0 = orig_lo - i32::from(e.aw / 2);
            let dy = row as i32 - i32::from(e.ah / 2);
            let rx0 = pa * dx0 + pb * dy + ((w as i32 / 2) << 8);
            let ry0 = pc * dx0 + pd * dy + ((h as i32 / 2) << 8);
            let Some((lo, hi)) = clip_affine_2d(orig_lo, orig_hi, rx0, ry0, pa, pc, w as i32, h as i32) else {
                return;
            };
            let shift = lo - orig_lo;
            let mut rx = rx0.wrapping_add(pa.wrapping_mul(shift));
            let mut ry = ry0.wrapping_add(pc.wrapping_mul(shift));
            let stride_us = stride as usize;
            let mut x = (x0 + lo) as usize;
            for _ in lo..hi {
                let cur_rx = rx;
                let cur_ry = ry;
                rx = rx.wrapping_add(pa);
                ry = ry.wrapping_add(pc);
                if oprio < out.prio[x] {
                    let tx = (cur_rx >> 8) as usize;
                    let ty = (cur_ry >> 8) as usize;
                    let col = slots.read_u16_even(base + (ty * stride_us + tx) * 2);
                    if col & 0x8000 != 0 {
                        out.record_px(x, col & 0x7FFF, oprio);
                    }
                }
                x += 1;
            }
            return;
        }

        let py = if e.vflip() { h - 1 - row } else { row };
        let row_off = base + (py * stride * 2) as usize;
        let x_start = (x0 + sx_start as i32) as usize;
        let count = (sx_end - sx_start) as usize;
        if e.hflip() {
            let mut px = (w - 1 - sx_start) as usize;
            for k in 0..count {
                let x = x_start + k;
                if oprio < out.prio[x] {
                    let col = slots.read_u16_even(row_off + px * 2);
                    if col & 0x8000 != 0 {
                        out.record_px(x, col & 0x7FFF, oprio);
                    }
                }
                px = px.wrapping_sub(1);
            }
        } else {
            let mut px = sx_start as usize;
            for k in 0..count {
                let x = x_start + k;
                if oprio < out.prio[x] {
                    let col = slots.read_u16_even(row_off + px * 2);
                    if col & 0x8000 != 0 {
                        out.record_px(x, col & 0x7FFF, oprio);
                    }
                }
                px += 1;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_affine_obj(
        e: &OamEntry,
        row: u32,
        w: u32,
        h: u32,
        sx_start: u32,
        sx_end: u32,
        x0: i32,
        oprio: u8,
        semi_bit: u16,
        is_objwin: bool,
        map_1d: bool,
        base_1d: usize,
        tpr_shift: usize,
        obj_pal: &[u16; 256],
        slots: &ObjSlotTable<'_>,
        out: &mut ObjLine,
    ) {
        let pa = i32::from(e.pa);
        let pb = i32::from(e.pb);
        let pc = i32::from(e.pc);
        let pd = i32::from(e.pd);
        let orig_lo = sx_start as i32;
        let orig_hi = sx_end as i32;
        let dx0 = orig_lo - i32::from(e.aw / 2);
        let dy = row as i32 - i32::from(e.ah / 2);
        let rx0 = pa * dx0 + pb * dy + ((w as i32 / 2) << 8);
        let ry0 = pc * dx0 + pd * dy + ((h as i32 / 2) << 8);
        let Some((lo, hi)) = clip_affine_2d(orig_lo, orig_hi, rx0, ry0, pa, pc, w as i32, h as i32) else {
            return;
        };
        let shift = lo - orig_lo;
        let mut rx = rx0.wrapping_add(pa.wrapping_mul(shift));
        let mut ry = ry0.wrapping_add(pc.wrapping_mul(shift));
        let mut x = (x0 + lo) as usize;
        let tile_base_2d = usize::from(e.tile);

        if e.color256() {
            let mut cached_key = usize::MAX;
            let mut tile_data: Option<&[u8; 64]> = None;
            let mut tile_off_base = 0usize;
            if is_objwin {
                for _ in lo..hi {
                    let cur_rx = rx;
                    let cur_ry = ry;
                    rx = rx.wrapping_add(pa);
                    ry = ry.wrapping_add(pc);
                    if out.is_objwin_set(x) {
                        x += 1;
                        continue;
                    }
                    let px = (cur_rx >> 8) as usize;
                    let py = (cur_ry >> 8) as usize;
                    let tx = px >> 3;
                    let ty = py >> 3;
                    let key = (ty << 3) | tx;
                    if key != cached_key {
                        cached_key = key;
                        let t = if map_1d {
                            base_1d + (((ty << tpr_shift) + tx) << 6)
                        } else {
                            (tile_base_2d + (ty << 5) + (tx << 1)) << 5
                        };
                        tile_off_base = t;
                        tile_data = slots.tile_64_opt(t);
                    }
                    let rel = ((py & 7) << 3) | (px & 7);
                    let ci = match tile_data {
                        Some(td) => td[rel],
                        None => slots.read_u8(tile_off_base + rel),
                    };
                    if ci != 0 {
                        out.set_objwin(x);
                    }
                    x += 1;
                }
            } else {
                for _ in lo..hi {
                    let cur_rx = rx;
                    let cur_ry = ry;
                    rx = rx.wrapping_add(pa);
                    ry = ry.wrapping_add(pc);
                    if oprio >= out.prio[x] {
                        x += 1;
                        continue;
                    }
                    let px = (cur_rx >> 8) as usize;
                    let py = (cur_ry >> 8) as usize;
                    let tx = px >> 3;
                    let ty = py >> 3;
                    let key = (ty << 3) | tx;
                    if key != cached_key {
                        cached_key = key;
                        let t = if map_1d {
                            base_1d + (((ty << tpr_shift) + tx) << 6)
                        } else {
                            (tile_base_2d + (ty << 5) + (tx << 1)) << 5
                        };
                        tile_off_base = t;
                        tile_data = slots.tile_64_opt(t);
                    }
                    let rel = ((py & 7) << 3) | (px & 7);
                    let ci = match tile_data {
                        Some(td) => td[rel],
                        None => slots.read_u8(tile_off_base + rel),
                    } as usize;
                    if ci != 0 {
                        out.record_px(x, obj_pal[ci] | semi_bit, oprio);
                    }
                    x += 1;
                }
            }
        } else {
            let pbase = usize::from(e.pal16_base);
            let sub_pal: &[u16; 16] = obj_pal[pbase..pbase + 16]
                .try_into()
                .expect("16-color obj sub-palette");
            let mut cached_key = usize::MAX;
            let mut tile_data: &[u8; 32] = &[0; 32];
            if is_objwin {
                for _ in lo..hi {
                    let cur_rx = rx;
                    let cur_ry = ry;
                    rx = rx.wrapping_add(pa);
                    ry = ry.wrapping_add(pc);
                    if out.is_objwin_set(x) {
                        x += 1;
                        continue;
                    }
                    let px = (cur_rx >> 8) as usize;
                    let py = (cur_ry >> 8) as usize;
                    let tx = px >> 3;
                    let ty = py >> 3;
                    let key = (ty << 3) | tx;
                    if key != cached_key {
                        cached_key = key;
                        let t = if map_1d {
                            base_1d + (((ty << tpr_shift) + tx) << 5)
                        } else {
                            (tile_base_2d + (ty << 5) + tx) << 5
                        };
                        tile_data = slots.tile_32(t);
                    }
                    let raw = tile_data[((py & 7) << 2) | ((px & 7) >> 1)];
                    if ((raw >> ((px & 1) << 2)) & 0xF) != 0 {
                        out.set_objwin(x);
                    }
                    x += 1;
                }
            } else {
                for _ in lo..hi {
                    let cur_rx = rx;
                    let cur_ry = ry;
                    rx = rx.wrapping_add(pa);
                    ry = ry.wrapping_add(pc);
                    if oprio >= out.prio[x] {
                        x += 1;
                        continue;
                    }
                    let px = (cur_rx >> 8) as usize;
                    let py = (cur_ry >> 8) as usize;
                    let tx = px >> 3;
                    let ty = py >> 3;
                    let key = (ty << 3) | tx;
                    if key != cached_key {
                        cached_key = key;
                        let t = if map_1d {
                            base_1d + (((ty << tpr_shift) + tx) << 5)
                        } else {
                            (tile_base_2d + (ty << 5) + tx) << 5
                        };
                        tile_data = slots.tile_32(t);
                    }
                    let raw = tile_data[((py & 7) << 2) | ((px & 7) >> 1)];
                    let ci = ((raw >> ((px & 1) << 2)) & 0xF) as usize;
                    if ci != 0 {
                        out.record_px(x, sub_pal[ci] | semi_bit, oprio);
                    }
                    x += 1;
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn draw_reg_obj_8bpp(
        w: usize,
        sx_start: usize,
        sx_end: usize,
        x0: i32,
        oprio: u8,
        semi_bit: u16,
        is_objwin: bool,
        hflip: bool,
        row_base: usize,
        obj_pal: &[u16; 256],
        slots: &ObjSlotTable<'_>,
        out: &mut ObjLine,
    ) {
        let mut sx = sx_start;
        while sx < sx_end {
            let rem = sx_end - sx;
            let px0 = if hflip { w - 1 - sx } else { sx };
            let tx = px0 >> 3;
            let sub_x = px0 & 7;
            let span = if hflip { sub_x + 1 } else { 8 - sub_x }.min(rem);
            let row8 = slots.row_8(row_base + (tx << 6));
            if u64::from_le_bytes(*row8) != 0 {
                let x_base = (x0 + sx as i32) as usize;
                if is_objwin {
                    for k in 0..span {
                        let px = if hflip { sub_x - k } else { sub_x + k };
                        if row8[px] != 0 {
                            out.set_objwin(x_base + k);
                        }
                    }
                } else if hflip {
                    for k in 0..span {
                        let x = x_base + k;
                        if oprio < out.prio[x] {
                            let ci = row8[sub_x - k] as usize;
                            if ci != 0 {
                                out.record_px(x, obj_pal[ci] | semi_bit, oprio);
                            }
                        }
                    }
                } else {
                    for k in 0..span {
                        let x = x_base + k;
                        if oprio < out.prio[x] {
                            let ci = row8[sub_x + k] as usize;
                            if ci != 0 {
                                out.record_px(x, obj_pal[ci] | semi_bit, oprio);
                            }
                        }
                    }
                }
            }
            sx += span;
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn draw_reg_obj_4bpp(
        w: usize,
        sx_start: usize,
        sx_end: usize,
        x0: i32,
        oprio: u8,
        semi_bit: u16,
        is_objwin: bool,
        hflip: bool,
        row_base: usize,
        sub_pal: &[u16; 16],
        slots: &ObjSlotTable<'_>,
        out: &mut ObjLine,
    ) {
        let mut sx = sx_start;
        while sx < sx_end {
            let rem = sx_end - sx;
            let px0 = if hflip { w - 1 - sx } else { sx };
            let tx = px0 >> 3;
            let sub_x = px0 & 7;
            let span = if hflip { sub_x + 1 } else { 8 - sub_x }.min(rem);
            let row_u32 = slots.row_u32(row_base + (tx << 5));
            if row_u32 != 0 {
                let x_base = (x0 + sx as i32) as usize;
                if is_objwin {
                    for k in 0..span {
                        let px = if hflip { sub_x - k } else { sub_x + k };
                        if ((row_u32 >> (px << 2)) & 0xF) != 0 {
                            out.set_objwin(x_base + k);
                        }
                    }
                } else if hflip {
                    for k in 0..span {
                        let x = x_base + k;
                        if oprio < out.prio[x] {
                            let ci = ((row_u32 >> ((sub_x - k) << 2)) & 0xF) as usize;
                            if ci != 0 {
                                out.record_px(x, sub_pal[ci] | semi_bit, oprio);
                            }
                        }
                    }
                } else {
                    let mut bits = row_u32 >> (sub_x << 2);
                    for k in 0..span {
                        let x = x_base + k;
                        let ci = (bits & 0xF) as usize;
                        bits >>= 4;
                        if ci != 0 && oprio < out.prio[x] {
                            out.record_px(x, sub_pal[ci] | semi_bit, oprio);
                        }
                    }
                }
            }
            sx += span;
        }
    }

    /// Text BG using aligned 8-pixel tile spans, direct `SlotTable`, and lean top-down writes.
    #[allow(clippy::too_many_arguments)]
    fn draw_text_bg(
        engine_b: bool,
        bg: usize,
        dispcnt: u32,
        bgcnt: u16,
        ly: u16,
        mmu: &NdsMmu,
        slots: &SlotTable<'_, BG_TABLE_SLOTS>,
        pal: &[u16; 256],
        tgt: LayerTarget,
        wmask: &[u8; 256],
        mos_h: usize,
        line: &mut [u16; 256],
        state: &mut [u8; 256],
        mut pair: Option<&mut BlendPairBufs>,
        all_open: &mut bool,
    ) {
        let io = if engine_b { 0x1000usize } else { 0 };
        let (gchar, gscreen) = if engine_b {
            (0usize, 0usize)
        } else {
            (
                (((dispcnt >> 24) & 7) * 0x1_0000) as usize,
                (((dispcnt >> 27) & 7) * 0x1_0000) as usize,
            )
        };
        let char_base = gchar + ((bgcnt as usize >> 2) & 0xF) * 0x4000;
        let screen_base = gscreen + ((bgcnt as usize >> 8) & 0x1F) * 0x800;
        let color256 = (bgcnt & 0x80) != 0;
        let size = (bgcnt >> 14) & 3;
        let (w_mask, h_mask) = match size {
            0 => (255u32, 255u32),
            1 => (511, 255),
            2 => (255, 511),
            _ => (511, 511),
        };
        let hofs = u32::from(rd16(&mmu.arm9_io, io + 0x10 + bg * 4) & 0x1FF);
        let vofs = u32::from(rd16(&mmu.arm9_io, io + 0x12 + bg * 4) & 0x1FF);
        let use_mos = (bgcnt & 0x40 != 0) && mos_h > 1;
        let y = (u32::from(ly) + vofs) & h_mask;
        let tile_y = (y >> 3) & 31;
        let sbb_y = match size {
            2 => y >> 8,
            3 => (y >> 8) << 1,
            _ => 0,
        };
        let has_win = tgt.has_win;
        let win_bit = 1u8 << bg;
        let bg_u8 = bg as u8;
        let mut touched = false;

        if !use_mos {
            let mut xi = 0usize;
            while xi < 256 {
                let xx0 = (xi as u32 + hofs) & w_mask;
                let sub_x = (xx0 & 7) as usize;
                let span_len = (8 - sub_x).min(256 - xi);
                let sbb = match size {
                    1 => xx0 >> 8,
                    3 => (xx0 >> 8) | sbb_y,
                    _ => sbb_y,
                };
                let map_off = screen_base + (sbb * 0x800 + (tile_y * 32 + ((xx0 >> 3) & 31)) * 2) as usize;
                let entry = slots.slot_u16_checked(map_off);
                let tile = (entry & 0x3FF) as usize;
                let py = if entry & 0x800 != 0 { 7 - (y & 7) } else { y & 7 } as usize;
                let hflip = entry & 0x400 != 0;

                if color256 {
                    if let Some(r) = slots.slot_row8_checked(char_base + tile * 64 + py * 8) {
                        if u64::from_le_bytes(*r) != 0 {
                            if hflip {
                                for k in 0..span_len {
                                    let x = xi + k;
                                    let st = state[x];
                                    if st == ST_DONE { continue; }
                                    let wm = if has_win { wmask[x] } else { 0x3F };
                                    if has_win && wm & win_bit == 0 { continue; }
                                    let ci = r[7 - (sub_x + k)] as usize;
                                    if ci != 0 {
                                        emit_top_down_px(x, pal[ci], bg_u8, st, wm, tgt, line, state, pair.as_deref_mut());
                                        touched = true;
                                    }
                                }
                            } else {
                                for k in 0..span_len {
                                    let x = xi + k;
                                    let st = state[x];
                                    if st == ST_DONE { continue; }
                                    let wm = if has_win { wmask[x] } else { 0x3F };
                                    if has_win && wm & win_bit == 0 { continue; }
                                    let ci = r[sub_x + k] as usize;
                                    if ci != 0 {
                                        emit_top_down_px(x, pal[ci], bg_u8, st, wm, tgt, line, state, pair.as_deref_mut());
                                        touched = true;
                                    }
                                }
                            }
                        }
                    }
                } else {
                    let row_u32 = slots.slot_u32_checked(char_base + tile * 32 + py * 4);
                    if row_u32 != 0 {
                        let pbase = ((entry >> 12) & 0xF) as usize * 16;
                        let sub_pal: &[u16; 16] = pal[pbase..pbase + 16]
                            .try_into()
                            .expect("16-color bg sub-palette");
                        if hflip {
                            for k in 0..span_len {
                                let x = xi + k;
                                let st = state[x];
                                if st == ST_DONE { continue; }
                                let wm = if has_win { wmask[x] } else { 0x3F };
                                if has_win && wm & win_bit == 0 { continue; }
                                let px = 7 - (sub_x + k);
                                let ci = ((row_u32 >> (px << 2)) & 0xF) as usize;
                                if ci != 0 {
                                    emit_top_down_px(x, sub_pal[ci], bg_u8, st, wm, tgt, line, state, pair.as_deref_mut());
                                    touched = true;
                                }
                            }
                        } else {
                            let mut bits = row_u32 >> (sub_x << 2);
                            for k in 0..span_len {
                                let x = xi + k;
                                let ci = (bits & 0xF) as usize;
                                bits >>= 4;
                                if ci != 0 {
                                    let st = state[x];
                                    if st != ST_DONE {
                                        let wm = if has_win { wmask[x] } else { 0x3F };
                                        if !has_win || wm & win_bit != 0 {
                                            emit_top_down_px(x, sub_pal[ci], bg_u8, st, wm, tgt, line, state, pair.as_deref_mut());
                                            touched = true;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                xi += span_len;
            }
            if touched { *all_open = false; }
            return;
        }

        // Mosaic horizontal path.
        let mut cached_map_off = usize::MAX;
        let mut row_base = 0usize;
        let mut hflip = false;
        let mut pal_bank = 0usize;
        for xi in 0..256usize {
            let sx = (xi / mos_h * mos_h) as u32;
            let xx = (sx + hofs) & w_mask;
            let sbb = match size {
                1 => xx >> 8,
                3 => (xx >> 8) | sbb_y,
                _ => sbb_y,
            };
            let map_off = screen_base + (sbb * 0x800 + (tile_y * 32 + ((xx >> 3) & 31)) * 2) as usize;
            if map_off != cached_map_off {
                cached_map_off = map_off;
                let entry = slots.slot_u16_checked(map_off);
                let tile = (entry & 0x3FF) as usize;
                let py = if entry & 0x800 != 0 { 7 - (y & 7) } else { y & 7 } as usize;
                hflip = entry & 0x400 != 0;
                row_base = if color256 {
                    char_base + tile * 64 + py * 8
                } else {
                    char_base + tile * 32 + py * 4
                };
                pal_bank = ((entry >> 12) & 0xF) as usize * 16;
            }
            let st = state[xi];
            if st == ST_DONE { continue; }
            let wm = if has_win { wmask[xi] } else { 0x3F };
            if has_win && wm & win_bit == 0 { continue; }
            let px = if hflip { 7 - (xx & 7) } else { xx & 7 } as usize;
            let color_idx = if color256 {
                slots.slot_u8_checked(row_base + px) as usize
            } else {
                let b = slots.slot_u8_checked(row_base + (px >> 1));
                (if px & 1 != 0 { b >> 4 } else { b & 0xF }) as usize
            };
            if color_idx == 0 { continue; }
            let pal_idx = if color256 { color_idx } else { pal_bank + color_idx };
            emit_top_down_px(xi, pal[pal_idx], bg_u8, st, wm, tgt, line, state, pair.as_deref_mut());
            touched = true;
        }
        if touched { *all_open = false; }
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_affine_bg(
        io: usize,
        bg: usize,
        bgcnt: u16,
        ly: u16,
        mmu: &NdsMmu,
        slots: &SlotTable<'_, BG_TABLE_SLOTS>,
        pal: &[u16; 256],
        tgt: LayerTarget,
        wmask: &[u8; 256],
        line: &mut [u16; 256],
        state: &mut [u8; 256],
        mut pair: Option<&mut BlendPairBufs>,
        all_open: &mut bool,
    ) {
        let reg = io + if bg == 2 { 0x20usize } else { 0x30usize };
        let (pa, pb, pc, _pd, rx0, ry0) = read_affine_regs(&mmu.arm9_io, reg, ly);
        let size_idx = ((bgcnt >> 14) & 3) as usize;
        let size_px = 128i32 << size_idx;
        let size_mask = size_px - 1;
        let tpr_shift = 4 + size_idx;
        let wrap = (bgcnt & (1 << 13)) != 0;
        let char_base = ((bgcnt as usize >> 2) & 0xF) * 0x4000;
        let screen_base = ((bgcnt as usize >> 8) & 0x1F) * 0x800;
        let has_win = tgt.has_win;
        let win_bit = 1u8 << bg;
        let bg_u8 = bg as u8;

        if pb == 0 && pc == 0 && pa == 0x100 {
            let mut ty = ry0 >> 8;
            if wrap {
                ty &= size_mask;
            } else if ty < 0 || ty >= size_px {
                return;
            }
            let (lo, hi) = if wrap {
                (0usize, 256usize)
            } else {
                let Some((a, b)) = clip_affine_axis(0, 256, rx0, pa, size_px) else { return; };
                (a as usize, b as usize)
            };
            let row_map = screen_base + (((ty as usize) >> 3) << tpr_shift);
            let py_off = (ty as usize & 7) << 3;
            let mut tx_cur = (rx0 >> 8).wrapping_add(lo as i32);
            let mut xi = lo;
            let mut touched = false;
            while xi < hi {
                let tx = if wrap { tx_cur & size_mask } else { tx_cur } as usize;
                let sub_x = tx & 7;
                let span = (8 - sub_x).min(hi - xi);
                let tile = slots.slot_u8(row_map + (tx >> 3)) as usize;
                let row8 = slots.row_8(char_base + (tile << 6) + py_off);
                if u64::from_le_bytes(*row8) != 0 {
                    for k in 0..span {
                        let x = xi + k;
                        let st = state[x];
                        if st == ST_DONE { continue; }
                        let wm = if has_win { wmask[x] } else { 0x3F };
                        if has_win && wm & win_bit == 0 { continue; }
                        let ci = row8[sub_x + k] as usize;
                        if ci != 0 {
                            emit_top_down_px(x, pal[ci], bg_u8, st, wm, tgt, line, state, pair.as_deref_mut());
                            touched = true;
                        }
                    }
                }
                tx_cur = tx_cur.wrapping_add(span as i32);
                xi += span;
            }
            if touched { *all_open = false; }
            return;
        }

        let (lo, hi, rx, ry) = if wrap {
            (0usize, 256usize, rx0, ry0)
        } else {
            let Some((a, b)) = clip_affine_2d(0, 256, rx0, ry0, pa, pc, size_px, size_px) else { return; };
            (a as usize, b as usize, rx0.wrapping_add(pa.wrapping_mul(a)), ry0.wrapping_add(pc.wrapping_mul(a)))
        };

        let touched = match (wrap, has_win) {
            (true, false) => Self::affine_tile8_kernel::<true, false>(
                lo, hi, rx, ry, pa, pc, size_mask, tpr_shift, char_base, screen_base,
                win_bit, bg_u8, slots, pal, tgt, wmask, line, state, pair,
            ),
            (true, true) => Self::affine_tile8_kernel::<true, true>(
                lo, hi, rx, ry, pa, pc, size_mask, tpr_shift, char_base, screen_base,
                win_bit, bg_u8, slots, pal, tgt, wmask, line, state, pair,
            ),
            (false, false) => Self::affine_tile8_kernel::<false, false>(
                lo, hi, rx, ry, pa, pc, size_mask, tpr_shift, char_base, screen_base,
                win_bit, bg_u8, slots, pal, tgt, wmask, line, state, pair,
            ),
            (false, true) => Self::affine_tile8_kernel::<false, true>(
                lo, hi, rx, ry, pa, pc, size_mask, tpr_shift, char_base, screen_base,
                win_bit, bg_u8, slots, pal, tgt, wmask, line, state, pair,
            ),
        };
        if touched { *all_open = false; }
    }

    #[allow(clippy::too_many_arguments)]
    fn affine_tile8_kernel<const WRAP: bool, const HAS_WIN: bool>(
        lo: usize,
        hi: usize,
        mut rx: i32,
        mut ry: i32,
        pa: i32,
        pc: i32,
        size_mask: i32,
        tpr_shift: usize,
        char_base: usize,
        screen_base: usize,
        win_bit: u8,
        bg_u8: u8,
        slots: &SlotTable<'_, BG_TABLE_SLOTS>,
        pal: &[u16; 256],
        tgt: LayerTarget,
        wmask: &[u8; 256],
        line: &mut [u16; 256],
        state: &mut [u8; 256],
        mut pair: Option<&mut BlendPairBufs>,
    ) -> bool {
        let mut cached_key = usize::MAX;
        let mut tile_data: &[u8; 64] = &[0; 64];
        let mut touched = false;
        let hi = hi.min(256);
        let lo = lo.min(hi);
        for x in lo..hi {
            let (tx, ty) = if WRAP {
                (((rx >> 8) & size_mask) as usize, ((ry >> 8) & size_mask) as usize)
            } else {
                ((rx >> 8) as usize, (ry >> 8) as usize)
            };
            rx = rx.wrapping_add(pa);
            ry = ry.wrapping_add(pc);
            let st = state[x];
            if st == ST_DONE { continue; }
            let wm = if HAS_WIN { wmask[x] } else { 0x3F };
            if HAS_WIN && wm & win_bit == 0 { continue; }
            let key = ((ty >> 3) << tpr_shift) | (tx >> 3);
            if key != cached_key {
                cached_key = key;
                let tile = slots.slot_u8(screen_base + key) as usize;
                tile_data = slots.tile_64(char_base + (tile << 6));
            }
            let ci = tile_data[((ty & 7) << 3) | (tx & 7)] as usize;
            if ci != 0 {
                emit_top_down_px(x, pal[ci], bg_u8, st, wm, tgt, line, state, pair.as_deref_mut());
                touched = true;
            }
        }
        touched
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_ext_direct_bitmap(
        io: usize,
        bg: usize,
        bgcnt: u16,
        ly: u16,
        mmu: &NdsMmu,
        slots: &SlotTable<'_, BG_TABLE_SLOTS>,
        tgt: LayerTarget,
        wmask: &[u8; 256],
        line: &mut [u16; 256],
        state: &mut [u8; 256],
        mut pair: Option<&mut BlendPairBufs>,
        all_open: &mut bool,
    ) {
        const DIMS: [(i32, i32, usize); 4] = [
            (128, 128, 7),
            (256, 256, 8),
            (512, 256, 9),
            (512, 512, 9),
        ];
        let reg = io + if bg == 2 { 0x20usize } else { 0x30usize };
        let (pa, pb, pc, _pd, rx0, ry0) = read_affine_regs(&mmu.arm9_io, reg, ly);
        let wrap = (bgcnt & (1 << 13)) != 0;
        let size_idx = ((bgcnt >> 14) & 3) as usize;
        let (w, h, w_shift) = DIMS[size_idx];
        let (w_mask, h_mask) = (w - 1, h - 1);
        let base_slot = (bgcnt as usize >> 8) & 0x1F;
        let n_slots = ((w as usize * h as usize) << 1) >> 14;
        let in_bounds = base_slot + n_slots <= BG_TABLE_SLOTS;
        let has_win = tgt.has_win;
        let win_bit = 1u8 << bg;
        let bg_u8 = bg as u8;

        if pb == 0 && pc == 0 && pa == 0x100 {
            let mut ty = ry0 >> 8;
            if wrap {
                ty &= h_mask;
            } else if ty < 0 || ty >= h {
                return;
            }
            let (lo, hi) = if wrap {
                (0usize, 256usize)
            } else {
                let Some((a, b)) = clip_affine_axis(0, 256, rx0, pa, w) else { return; };
                (a as usize, b as usize)
            };
            let row_off = ((ty as usize) << w_shift) << 1;
            let mut tx_cur = (rx0 >> 8).wrapping_add(lo as i32);
            let mut touched = false;
            for x in lo..hi {
                let tx = if wrap { tx_cur & w_mask } else { tx_cur } as usize;
                tx_cur = tx_cur.wrapping_add(1);
                let st = state[x];
                if st == ST_DONE { continue; }
                let wm = if has_win { wmask[x] } else { 0x3F };
                if has_win && wm & win_bit == 0 { continue; }
                let c = slots.bmp_u16_even(base_slot, row_off + (tx << 1), in_bounds);
                if c & 0x8000 != 0 {
                    emit_top_down_px(x, c & 0x7FFF, bg_u8, st, wm, tgt, line, state, pair.as_deref_mut());
                    touched = true;
                }
            }
            if touched { *all_open = false; }
            return;
        }

        let (lo, hi, rx, ry) = if wrap {
            (0usize, 256usize, rx0, ry0)
        } else {
            let Some((a, b)) = clip_affine_2d(0, 256, rx0, ry0, pa, pc, w, h) else { return; };
            (a as usize, b as usize, rx0.wrapping_add(pa.wrapping_mul(a)), ry0.wrapping_add(pc.wrapping_mul(a)))
        };

        let touched = match (wrap, has_win, in_bounds) {
            (true, false, true) => Self::ext_direct_kernel::<true, false, true>(
                lo, hi, rx, ry, pa, pc, w_mask, h_mask, w_shift, base_slot,
                win_bit, bg_u8, slots, tgt, wmask, line, state, pair,
            ),
            (true, true, true) => Self::ext_direct_kernel::<true, true, true>(
                lo, hi, rx, ry, pa, pc, w_mask, h_mask, w_shift, base_slot,
                win_bit, bg_u8, slots, tgt, wmask, line, state, pair,
            ),
            (false, false, true) => Self::ext_direct_kernel::<false, false, true>(
                lo, hi, rx, ry, pa, pc, w_mask, h_mask, w_shift, base_slot,
                win_bit, bg_u8, slots, tgt, wmask, line, state, pair,
            ),
            (false, true, true) => Self::ext_direct_kernel::<false, true, true>(
                lo, hi, rx, ry, pa, pc, w_mask, h_mask, w_shift, base_slot,
                win_bit, bg_u8, slots, tgt, wmask, line, state, pair,
            ),
            (true, false, false) => Self::ext_direct_kernel::<true, false, false>(
                lo, hi, rx, ry, pa, pc, w_mask, h_mask, w_shift, base_slot,
                win_bit, bg_u8, slots, tgt, wmask, line, state, pair,
            ),
            (true, true, false) => Self::ext_direct_kernel::<true, true, false>(
                lo, hi, rx, ry, pa, pc, w_mask, h_mask, w_shift, base_slot,
                win_bit, bg_u8, slots, tgt, wmask, line, state, pair,
            ),
            (false, false, false) => Self::ext_direct_kernel::<false, false, false>(
                lo, hi, rx, ry, pa, pc, w_mask, h_mask, w_shift, base_slot,
                win_bit, bg_u8, slots, tgt, wmask, line, state, pair,
            ),
            (false, true, false) => Self::ext_direct_kernel::<false, true, false>(
                lo, hi, rx, ry, pa, pc, w_mask, h_mask, w_shift, base_slot,
                win_bit, bg_u8, slots, tgt, wmask, line, state, pair,
            ),
        };
        if touched { *all_open = false; }
    }

    #[allow(clippy::too_many_arguments)]
    fn ext_direct_kernel<const WRAP: bool, const HAS_WIN: bool, const IN_BOUNDS: bool>(
        lo: usize,
        hi: usize,
        mut rx: i32,
        mut ry: i32,
        pa: i32,
        pc: i32,
        w_mask: i32,
        h_mask: i32,
        w_shift: usize,
        base_slot: usize,
        win_bit: u8,
        bg_u8: u8,
        slots: &SlotTable<'_, BG_TABLE_SLOTS>,
        tgt: LayerTarget,
        wmask: &[u8; 256],
        line: &mut [u16; 256],
        state: &mut [u8; 256],
        mut pair: Option<&mut BlendPairBufs>,
    ) -> bool {
        let mut touched = false;
        let hi = hi.min(256);
        let lo = lo.min(hi);
        for x in lo..hi {
            let (tx, ty) = if WRAP {
                (((rx >> 8) & w_mask) as usize, ((ry >> 8) & h_mask) as usize)
            } else {
                ((rx >> 8) as usize, (ry >> 8) as usize)
            };
            rx = rx.wrapping_add(pa);
            ry = ry.wrapping_add(pc);
            let st = state[x];
            if st == ST_DONE { continue; }
            let wm = if HAS_WIN { wmask[x] } else { 0x3F };
            if HAS_WIN && wm & win_bit == 0 { continue; }
            let c = slots.bmp_u16_even(base_slot, ((ty << w_shift) | tx) << 1, IN_BOUNDS);
            if c & 0x8000 != 0 {
                emit_top_down_px(x, c & 0x7FFF, bg_u8, st, wm, tgt, line, state, pair.as_deref_mut());
                touched = true;
            }
        }
        touched
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_ext_paletted_bg(
        io: usize,
        bg: usize,
        bgcnt: u16,
        ly: u16,
        mmu: &NdsMmu,
        slots: &SlotTable<'_, BG_TABLE_SLOTS>,
        pal: &[u16; 256],
        tgt: LayerTarget,
        wmask: &[u8; 256],
        line: &mut [u16; 256],
        state: &mut [u8; 256],
        mut pair: Option<&mut BlendPairBufs>,
        all_open: &mut bool,
    ) {
        let reg = io + if bg == 2 { 0x20usize } else { 0x30usize };
        let (pa, pb, pc, _pd, rx0, ry0) = read_affine_regs(&mmu.arm9_io, reg, ly);
        let wrap = (bgcnt & (1 << 13)) != 0;
        let size_idx = ((bgcnt >> 14) & 3) as usize;
        let has_win = tgt.has_win;
        let win_bit = 1u8 << bg;
        let bg_u8 = bg as u8;

        if (bgcnt & 0x80) != 0 {
            const DIMS: [(i32, i32, usize); 4] = [
                (128, 128, 7),
                (256, 256, 8),
                (512, 256, 9),
                (512, 512, 9),
            ];
            let (w, h, w_shift) = DIMS[size_idx];
            let (w_mask, h_mask) = (w - 1, h - 1);
            let base_slot = (bgcnt as usize >> 8) & 0x1F;
            let n_slots = (w as usize * h as usize) >> 14;
            let in_bounds = base_slot + n_slots <= BG_TABLE_SLOTS;
            let (lo, hi, rx, ry) = if wrap {
                (0usize, 256usize, rx0, ry0)
            } else {
                let Some((a, b)) = clip_affine_2d(0, 256, rx0, ry0, pa, pc, w, h) else { return; };
                (a as usize, b as usize, rx0.wrapping_add(pa.wrapping_mul(a)), ry0.wrapping_add(pc.wrapping_mul(a)))
            };
            let touched = match (wrap, has_win, in_bounds) {
                (true, false, true) => Self::pal_bitmap_kernel::<true, false, true>(
                    lo, hi, rx, ry, pa, pc, w_mask, h_mask, w_shift, base_slot,
                    win_bit, bg_u8, slots, pal, tgt, wmask, line, state, pair,
                ),
                (true, true, true) => Self::pal_bitmap_kernel::<true, true, true>(
                    lo, hi, rx, ry, pa, pc, w_mask, h_mask, w_shift, base_slot,
                    win_bit, bg_u8, slots, pal, tgt, wmask, line, state, pair,
                ),
                (false, false, true) => Self::pal_bitmap_kernel::<false, false, true>(
                    lo, hi, rx, ry, pa, pc, w_mask, h_mask, w_shift, base_slot,
                    win_bit, bg_u8, slots, pal, tgt, wmask, line, state, pair,
                ),
                (false, true, true) => Self::pal_bitmap_kernel::<false, true, true>(
                    lo, hi, rx, ry, pa, pc, w_mask, h_mask, w_shift, base_slot,
                    win_bit, bg_u8, slots, pal, tgt, wmask, line, state, pair,
                ),
                (true, false, false) => Self::pal_bitmap_kernel::<true, false, false>(
                    lo, hi, rx, ry, pa, pc, w_mask, h_mask, w_shift, base_slot,
                    win_bit, bg_u8, slots, pal, tgt, wmask, line, state, pair,
                ),
                (true, true, false) => Self::pal_bitmap_kernel::<true, true, false>(
                    lo, hi, rx, ry, pa, pc, w_mask, h_mask, w_shift, base_slot,
                    win_bit, bg_u8, slots, pal, tgt, wmask, line, state, pair,
                ),
                (false, false, false) => Self::pal_bitmap_kernel::<false, false, false>(
                    lo, hi, rx, ry, pa, pc, w_mask, h_mask, w_shift, base_slot,
                    win_bit, bg_u8, slots, pal, tgt, wmask, line, state, pair,
                ),
                (false, true, false) => Self::pal_bitmap_kernel::<false, true, false>(
                    lo, hi, rx, ry, pa, pc, w_mask, h_mask, w_shift, base_slot,
                    win_bit, bg_u8, slots, pal, tgt, wmask, line, state, pair,
                ),
            };
            if touched { *all_open = false; }
            return;
        }

        let size_px = 128i32 << size_idx;
        let size_mask = size_px - 1;
        let tpr_shift = 4 + size_idx;
        let char_base = ((bgcnt as usize >> 2) & 0xF) * 0x4000;
        let screen_base = ((bgcnt as usize >> 8) & 0x1F) * 0x800;

        if pb == 0 && pc == 0 && pa == 0x100 {
            let mut ty = ry0 >> 8;
            if wrap {
                ty &= size_mask;
            } else if ty < 0 || ty >= size_px {
                return;
            }
            let (lo, hi) = if wrap {
                (0usize, 256usize)
            } else {
                let Some((a, b)) = clip_affine_axis(0, 256, rx0, pa, size_px) else { return; };
                (a as usize, b as usize)
            };
            let row_map = screen_base + ((((ty as usize) >> 3) << tpr_shift) << 1);
            let ty7 = ty as usize & 7;
            let mut tx_cur = (rx0 >> 8).wrapping_add(lo as i32);
            let mut xi = lo;
            let mut touched = false;
            while xi < hi {
                let tx = if wrap { tx_cur & size_mask } else { tx_cur } as usize;
                let sub_x = tx & 7;
                let span = (8 - sub_x).min(hi - xi);
                let entry = slots.slot_u16_even(row_map + ((tx >> 3) << 1));
                let tile = (entry & 0x3FF) as usize;
                let py = if entry & 0x800 != 0 { 7 - ty7 } else { ty7 };
                let row8 = slots.row_8(char_base + (tile << 6) + (py << 3));
                if u64::from_le_bytes(*row8) != 0 {
                    if entry & 0x400 != 0 {
                        for k in 0..span {
                            let x = xi + k;
                            let st = state[x];
                            if st == ST_DONE { continue; }
                            let wm = if has_win { wmask[x] } else { 0x3F };
                            if has_win && wm & win_bit == 0 { continue; }
                            let ci = row8[7 - (sub_x + k)] as usize;
                            if ci != 0 {
                                emit_top_down_px(x, pal[ci], bg_u8, st, wm, tgt, line, state, pair.as_deref_mut());
                                touched = true;
                            }
                        }
                    } else {
                        for k in 0..span {
                            let x = xi + k;
                            let st = state[x];
                            if st == ST_DONE { continue; }
                            let wm = if has_win { wmask[x] } else { 0x3F };
                            if has_win && wm & win_bit == 0 { continue; }
                            let ci = row8[sub_x + k] as usize;
                            if ci != 0 {
                                emit_top_down_px(x, pal[ci], bg_u8, st, wm, tgt, line, state, pair.as_deref_mut());
                                touched = true;
                            }
                        }
                    }
                }
                tx_cur = tx_cur.wrapping_add(span as i32);
                xi += span;
            }
            if touched { *all_open = false; }
            return;
        }

        let (lo, hi, rx, ry) = if wrap {
            (0usize, 256usize, rx0, ry0)
        } else {
            let Some((a, b)) = clip_affine_2d(0, 256, rx0, ry0, pa, pc, size_px, size_px) else { return; };
            (a as usize, b as usize, rx0.wrapping_add(pa.wrapping_mul(a)), ry0.wrapping_add(pc.wrapping_mul(a)))
        };

        let touched = match (wrap, has_win) {
            (true, false) => Self::ext_tile16_kernel::<true, false>(
                lo, hi, rx, ry, pa, pc, size_mask, tpr_shift, char_base, screen_base,
                win_bit, bg_u8, slots, pal, tgt, wmask, line, state, pair,
            ),
            (true, true) => Self::ext_tile16_kernel::<true, true>(
                lo, hi, rx, ry, pa, pc, size_mask, tpr_shift, char_base, screen_base,
                win_bit, bg_u8, slots, pal, tgt, wmask, line, state, pair,
            ),
            (false, false) => Self::ext_tile16_kernel::<false, false>(
                lo, hi, rx, ry, pa, pc, size_mask, tpr_shift, char_base, screen_base,
                win_bit, bg_u8, slots, pal, tgt, wmask, line, state, pair,
            ),
            (false, true) => Self::ext_tile16_kernel::<false, true>(
                lo, hi, rx, ry, pa, pc, size_mask, tpr_shift, char_base, screen_base,
                win_bit, bg_u8, slots, pal, tgt, wmask, line, state, pair,
            ),
        };
        if touched { *all_open = false; }
    }

    #[allow(clippy::too_many_arguments)]
    fn ext_tile16_kernel<const WRAP: bool, const HAS_WIN: bool>(
        lo: usize,
        hi: usize,
        mut rx: i32,
        mut ry: i32,
        pa: i32,
        pc: i32,
        size_mask: i32,
        tpr_shift: usize,
        char_base: usize,
        screen_base: usize,
        win_bit: u8,
        bg_u8: u8,
        slots: &SlotTable<'_, BG_TABLE_SLOTS>,
        pal: &[u16; 256],
        tgt: LayerTarget,
        wmask: &[u8; 256],
        line: &mut [u16; 256],
        state: &mut [u8; 256],
        mut pair: Option<&mut BlendPairBufs>,
    ) -> bool {
        let mut cached_key = usize::MAX;
        let mut tile_data: &[u8; 64] = &[0; 64];
        let mut fx = 0usize;
        let mut fy = 0usize;
        let mut touched = false;
        let hi = hi.min(256);
        let lo = lo.min(hi);
        for x in lo..hi {
            let (tx, ty) = if WRAP {
                (((rx >> 8) & size_mask) as usize, ((ry >> 8) & size_mask) as usize)
            } else {
                ((rx >> 8) as usize, (ry >> 8) as usize)
            };
            rx = rx.wrapping_add(pa);
            ry = ry.wrapping_add(pc);
            let st = state[x];
            if st == ST_DONE { continue; }
            let wm = if HAS_WIN { wmask[x] } else { 0x3F };
            if HAS_WIN && wm & win_bit == 0 { continue; }
            let key = ((ty >> 3) << tpr_shift) | (tx >> 3);
            if key != cached_key {
                cached_key = key;
                let entry = slots.slot_u16_even(screen_base + (key << 1));
                tile_data = slots.tile_64(char_base + ((entry & 0x3FF) as usize) * 64);
                fx = if entry & 0x400 != 0 { 7 } else { 0 };
                fy = if entry & 0x800 != 0 { 7 } else { 0 };
            }
            let ci = tile_data[(((ty & 7) ^ fy) << 3) | ((tx & 7) ^ fx)] as usize;
            if ci != 0 {
                emit_top_down_px(x, pal[ci], bg_u8, st, wm, tgt, line, state, pair.as_deref_mut());
                touched = true;
            }
        }
        touched
    }

    #[allow(clippy::too_many_arguments)]
    fn pal_bitmap_kernel<const WRAP: bool, const HAS_WIN: bool, const IN_BOUNDS: bool>(
        lo: usize,
        hi: usize,
        mut rx: i32,
        mut ry: i32,
        pa: i32,
        pc: i32,
        w_mask: i32,
        h_mask: i32,
        w_shift: usize,
        base_slot: usize,
        win_bit: u8,
        bg_u8: u8,
        slots: &SlotTable<'_, BG_TABLE_SLOTS>,
        pal: &[u16; 256],
        tgt: LayerTarget,
        wmask: &[u8; 256],
        line: &mut [u16; 256],
        state: &mut [u8; 256],
        mut pair: Option<&mut BlendPairBufs>,
    ) -> bool {
        let mut touched = false;
        let hi = hi.min(256);
        let lo = lo.min(hi);
        for x in lo..hi {
            let (tx, ty) = if WRAP {
                (((rx >> 8) & w_mask) as usize, ((ry >> 8) & h_mask) as usize)
            } else {
                ((rx >> 8) as usize, (ry >> 8) as usize)
            };
            rx = rx.wrapping_add(pa);
            ry = ry.wrapping_add(pc);
            let st = state[x];
            if st == ST_DONE { continue; }
            let wm = if HAS_WIN { wmask[x] } else { 0x3F };
            if HAS_WIN && wm & win_bit == 0 { continue; }
            let ci = slots.bmp_u8(base_slot, (ty << w_shift) | tx, IN_BOUNDS) as usize;
            if ci != 0 {
                emit_top_down_px(x, pal[ci], bg_u8, st, wm, tgt, line, state, pair.as_deref_mut());
                touched = true;
            }
        }
        touched
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_large_bitmap(
        bgcnt: u16,
        ly: u16,
        mmu: &NdsMmu,
        slots: &SlotTable<'_, BG_TABLE_SLOTS>,
        pal: &[u16; 256],
        tgt: LayerTarget,
        wmask: &[u8; 256],
        line: &mut [u16; 256],
        state: &mut [u8; 256],
        pair: Option<&mut BlendPairBufs>,
        all_open: &mut bool,
    ) {
        let (pa, _pb, pc, _pd, rx0, ry0) = read_affine_regs(&mmu.arm9_io, 0x20, ly);
        let (w, h, w_shift) = if (bgcnt >> 14) & 1 != 0 {
            (1024i32, 512i32, 10usize)
        } else {
            (512i32, 1024i32, 9usize)
        };
        let (w_mask, h_mask) = (w - 1, h - 1);
        let wrap = (bgcnt & (1 << 13)) != 0;
        let (lo, hi, rx, ry) = if wrap {
            (0usize, 256usize, rx0, ry0)
        } else {
            let Some((a, b)) = clip_affine_2d(0, 256, rx0, ry0, pa, pc, w, h) else { return; };
            (a as usize, b as usize, rx0.wrapping_add(pa.wrapping_mul(a)), ry0.wrapping_add(pc.wrapping_mul(a)))
        };
        let touched = match (wrap, tgt.has_win) {
            (true, false) => Self::pal_bitmap_kernel::<true, false, true>(
                lo, hi, rx, ry, pa, pc, w_mask, h_mask, w_shift, 0,
                4, 2, slots, pal, tgt, wmask, line, state, pair,
            ),
            (true, true) => Self::pal_bitmap_kernel::<true, true, true>(
                lo, hi, rx, ry, pa, pc, w_mask, h_mask, w_shift, 0,
                4, 2, slots, pal, tgt, wmask, line, state, pair,
            ),
            (false, false) => Self::pal_bitmap_kernel::<false, false, true>(
                lo, hi, rx, ry, pa, pc, w_mask, h_mask, w_shift, 0,
                4, 2, slots, pal, tgt, wmask, line, state, pair,
            ),
            (false, true) => Self::pal_bitmap_kernel::<false, true, true>(
                lo, hi, rx, ry, pa, pc, w_mask, h_mask, w_shift, 0,
                4, 2, slots, pal, tgt, wmask, line, state, pair,
            ),
        };
        if touched { *all_open = false; }
    }
}

impl Snap for NdsPpu {
    fn snap(&mut self, v: &mut dyn Visitor) {
        self.cycle_accumulator.snap(v);
        self.frame_completed.snap(v);
        self.frame_count.snap(v);
        if v.loading() {
            self.oam_cache[0].invalidate();
            self.oam_cache[1].invalidate();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deferred_gx_resolves_only_when_a_visible_scanline_is_composed() {
        let mut mmu = NdsMmu::new();
        let mut ppu = NdsPpu::new();
        let mut video = vec![0; 256 * 384];
        mmu.gx.engine.clear_px = 0x9234;
        mmu.gx.engine.swap_buffers(&mmu.vram, false);
        ppu.tick(2130 * 192, &mut mmu, &mut video, false);
        assert_eq!(mmu.gx.engine.fb[0], 0);
        mmu.gx.engine.clear_px = 0xFFFF;
        ppu.tick(2130 * 71, &mut mmu, &mut video, true);
        assert_eq!(mmu.gx.engine.fb[0], 0x9234);
    }

    #[test]
    fn dispstat_vcount_setting_decodes_the_split_field() {
        assert_eq!(vcount_setting(0x6400), 100);
        assert_eq!(vcount_setting(0xC800), 200);
        assert_eq!(vcount_setting(0x0080), 256);
        assert_eq!(vcount_setting(0x0680), 262);
        assert_eq!(vcount_setting(0x643F), 100);
    }

    #[test]
    fn obj_sprite_flips_clips_affine_and_priority() {
        let mut mmu = NdsMmu::new();
        mmu.arm9_io[0] = 0x10;
        mmu.arm9_io[1] = 0x11;
        mmu.arm9_io[2] = 0x01;
        mmu.arm9_io[0x305] = 0x80;
        mmu.vram.banks[5].control = 0x82;
        let f = &mut mmu.vram.banks[5].data;
        f[32] = 0x01;
        f[35] = 0x20;
        f[36..64].fill(0x33);
        for (idx, col) in [(1usize, 0x001Fu16), (2, 0x03E0), (3, 0x7C00)] {
            mmu.palette_ram[0x200 + idx * 2..0x200 + idx * 2 + 2].copy_from_slice(&col.to_le_bytes());
        }
        let x = (-4i32 & 0x1FF) as u16;
        mmu.oam[0..2].copy_from_slice(&20u16.to_le_bytes());
        mmu.oam[2..4].copy_from_slice(&x.to_le_bytes());
        mmu.oam[4..6].copy_from_slice(&1u16.to_le_bytes());
        let ppu = NdsPpu::new();
        let mut fb = vec![0u16; 256 * 384];
        ppu.render_scanline(20, &mmu, &mut fb);
        assert_eq!((fb[20 * 256 + 3], fb[20 * 256]), (0x03E0, 0));
        mmu.oam[2..4].copy_from_slice(&(x | 0x1000).to_le_bytes());
        ppu.render_scanline(20, &mmu, &mut fb);
        assert_eq!(fb[20 * 256 + 3], 0x001F);

        // Affine + double-size.
        mmu.oam[0..2].copy_from_slice(&(20u16 | 0x300).to_le_bytes());
        mmu.oam[2..4].copy_from_slice(&100u16.to_le_bytes());
        mmu.oam[6..8].copy_from_slice(&0x0100u16.to_le_bytes());
        mmu.oam[30..32].copy_from_slice(&0x0100u16.to_le_bytes());
        ppu.render_scanline(29, &mmu, &mut fb);
        assert_eq!((fb[29 * 256 + 104], fb[29 * 256 + 102]), (0x7C00, 0));
    }

    #[test]
    fn obj_overlap_win0_blend_master_bright_and_bg0_3d() {
        let mut mmu = NdsMmu::new();
        mmu.arm9_io[0] = 0x10;
        mmu.arm9_io[1] = 0x31;
        mmu.arm9_io[2] = 0x01;
        mmu.arm9_io[0x305] = 0x80;
        mmu.vram.banks[5].control = 0x82;
        mmu.vram.banks[5].data[32..64].fill(0x11);
        mmu.vram.banks[5].data[64..96].fill(0x22);
        mmu.palette_ram[0x202..0x204].copy_from_slice(&0x001Fu16.to_le_bytes());
        mmu.palette_ram[0x204..0x206].copy_from_slice(&0x03E0u16.to_le_bytes());
        mmu.oam[0..6].copy_from_slice(&[20, 0, 50, 0, 1, 0x04]); // prio 1
        mmu.oam[8..14].copy_from_slice(&[20, 0, 50, 0, 2, 0x00]); // prio 0
        mmu.arm9_io[0x40] = 54;
        mmu.arm9_io[0x41] = 50;
        mmu.arm9_io[0x44] = 192;
        mmu.arm9_io[0x48] = 0x10;
        let ppu = NdsPpu::new();
        let mut fb = vec![0u16; 256 * 384];
        ppu.render_scanline(20, &mmu, &mut fb);
        assert_eq!((fb[20 * 256 + 49], fb[20 * 256 + 50]), (0, 0x03E0));

        // Semi-transparent OBJ blend + MASTER_BRIGHT math.
        assert_eq!(NdsPpu::alpha_blend(0x7FFF, 0, 0, 16), 0);
        assert_eq!(NdsPpu::alpha_blend(0x7FFF, 0, 8, 8), 15 | (15 << 5) | (15 << 10));
        assert_eq!(NdsPpu::alpha_blend(0x7FFF, 0x7FFF, 16, 16), 0x7FFF);

        // BG0 3D output.
        mmu.arm9_io[0] = 0x08;
        mmu.arm9_io[1] = 0x01;
        mmu.gx.engine.fb[7 * 256 + 5] = 0x8000 | 0x001F;
        ppu.render_scanline(7, &mmu, &mut fb);
        assert_eq!((fb[7 * 256 + 5], fb[7 * 256 + 6]), (0x001F, 0));

        // MASTER_BRIGHT fade-down.
        mmu.arm9_io[2] = 0;
        mmu.arm9_io[0x6C] = 0x08;
        mmu.arm9_io[0x6D] = 0x80;
        ppu.render_scanline(0, &mmu, &mut fb);
        assert_eq!(fb[0], 16 | (16 << 5) | (16 << 10));
    }

    #[test]
    fn oam_bucketing_matches_direct_scan_and_rebuilds_on_midframe_write() {
        let mut mmu = NdsMmu::new();
        mmu.arm9_io[0] = 0x10;
        mmu.arm9_io[1] = 0x31; // OBJ + WIN0
        mmu.arm9_io[2] = 0x01;
        mmu.arm9_io[0x305] = 0x80;
        mmu.arm9_io[0x40] = 200;
        mmu.arm9_io[0x41] = 0;
        mmu.arm9_io[0x44] = 192;
        mmu.arm9_io[0x48] = 0x3F;
        mmu.arm9_io[0x4A] = 0x3F;
        mmu.vram.banks[5].control = 0x82;
        mmu.vram.banks[5].data[32..64].fill(0x21);
        mmu.vram.banks[5].data[64..96].fill(0x33);
        mmu.palette_ram[0x202..0x204].copy_from_slice(&0x001Fu16.to_le_bytes());
        mmu.palette_ram[0x204..0x206].copy_from_slice(&0x03E0u16.to_le_bytes());
        mmu.palette_ram[0x206..0x208].copy_from_slice(&0x7C00u16.to_le_bytes());

        // Sprite 0: regular flipped at y=10, x=12, prio=1
        mmu.write_halfword_arm9(0x0700_0000, 10);
        mmu.write_halfword_arm9(0x0700_0002, 12 | 0x3000);
        mmu.write_halfword_arm9(0x0700_0004, 1 | (1 << 10));
        // Sprite 1: semi-transparent at y=10, x=14, prio=0
        mmu.write_halfword_arm9(0x0700_0008, 10 | 0x400);
        mmu.write_halfword_arm9(0x0700_000A, 14);
        mmu.write_halfword_arm9(0x0700_000C, 2);

        let mut ppu = NdsPpu::new();
        let mut fb_cached = vec![0u16; 256 * 384];
        let mut fb_direct = vec![0u16; 256 * 384];
        for ly in 0..32u16 {
            ppu.render_scanline_cached(ly, &mmu, &mut fb_cached);
            ppu.render_scanline(ly, &mmu, &mut fb_direct);
        }
        assert_eq!(fb_cached, fb_direct);
        assert_eq!(fb_cached[10 * 256 + 15], 0x7C00);

        // Mid-frame HBlank OAM mutation moves sprite 1 to x=40.
        mmu.write_halfword_arm9(0x0700_000A, 40);
        ppu.render_scanline_cached(10, &mmu, &mut fb_cached);
        ppu.render_scanline(10, &mmu, &mut fb_direct);
        assert_eq!(fb_cached[10 * 256..11 * 256], fb_direct[10 * 256..11 * 256]);
        assert_eq!(fb_cached[10 * 256 + 40], 0x7C00);
    }

    #[test]
    fn text_bg_tile_spans_match_4bpp_8bpp_flip_scroll_and_mosaic() {
        let mut mmu = NdsMmu::new();
        mmu.arm9_io[2] = 0x01; // Engine A normal display
        mmu.arm9_io[1] = 0x01; // BG0 enabled
        mmu.arm9_io[0x305] = 0x80; // A on top
        mmu.vram.banks[0].control = 0x81; // BG-A slot 0
        // Tile 0: empty (zero-skip path). Tile 1: 4bpp row 0 = [1,2,3,4,0,0,0,0].
        mmu.vram.banks[0].data[32..36].copy_from_slice(&[0x21, 0x43, 0x00, 0x00]);
        // Screen map at 0x4000 (sbb 8): tile 1 normal, tile 1 hflip.
        mmu.vram.banks[0].data[0x4000..0x4002].copy_from_slice(&1u16.to_le_bytes());
        mmu.vram.banks[0].data[0x4002..0x4004].copy_from_slice(&(1u16 | 0x400).to_le_bytes());
        for (i, c) in [(1usize, 0x001Fu16), (2, 0x03E0), (3, 0x7C00), (4, 0x7FFF)] {
            mmu.palette_ram[i * 2..i * 2 + 2].copy_from_slice(&c.to_le_bytes());
        }
        // BG0CNT: screen base 8, char base 0, 4bpp.
        mmu.arm9_io[8..10].copy_from_slice(&((8u16 << 8)).to_le_bytes());
        mmu.arm9_io[0x10..0x12].copy_from_slice(&2u16.to_le_bytes()); // hofs = 2 (partial first span!)
        let ppu = NdsPpu::new();
        let mut fb = vec![0u16; 256 * 384];
        ppu.render_scanline(0, &mmu, &mut fb);
        assert_eq!(fb[0], 0x7C00); // xx=2 -> idx 3
        assert_eq!(fb[1], 0x7FFF); // xx=3 -> idx 4
        assert_eq!(fb[2], 0x0000); // xx=4 -> transparent
        assert_eq!(fb[13], 0x001F); // tile 1 hflip right edge (xx=15 -> px=0)

        // 8bpp tile 1 with hflip + empty tile 0 skip.
        mmu.vram.banks[0].data[64..72].copy_from_slice(&[1, 2, 0, 0, 0, 0, 0, 4]);
        mmu.arm9_io[8..10].copy_from_slice(&((8u16 << 8) | 0x80).to_le_bytes());
        mmu.arm9_io[0x10..0x12].copy_from_slice(&0u16.to_le_bytes());
        ppu.render_scanline(0, &mmu, &mut fb);
        assert_eq!((fb[0], fb[1], fb[7], fb[8], fb[15]), (0x001F, 0x03E0, 0x7FFF, 0x7FFF, 0x001F));
    }

    #[test]
    fn translucent_3d_blends_only_when_unoccluded() {
        let mut mmu = NdsMmu::new();
        // Engine A mode 0, BG0=3D (prio 1), BG1=text (prio 0, covers x=0..8), backdrop=red.
        mmu.arm9_io[0] = 0x08;
        mmu.arm9_io[1] = 0x03; // BG0 + BG1
        mmu.arm9_io[2] = 0x01;
        mmu.arm9_io[0x305] = 0x80;
        mmu.arm9_io[8..10].copy_from_slice(&1u16.to_le_bytes()); // BG0 prio 1
        mmu.arm9_io[10..12].copy_from_slice(&((8u16 << 8)).to_le_bytes()); // BG1 prio 0
        mmu.palette_ram[0..2].copy_from_slice(&0x001Fu16.to_le_bytes()); // backdrop red
        mmu.palette_ram[2..4].copy_from_slice(&0x7C00u16.to_le_bytes()); // BG1 blue
        mmu.vram.banks[0].control = 0x81;
        mmu.vram.banks[0].data[32..36].fill(0x11);
        mmu.vram.banks[0].data[0x4000..0x4002].copy_from_slice(&1u16.to_le_bytes());

        // 3D green at alpha=16 across x=0..16.
        for x in 0..16usize {
            mmu.gx.engine.fb[x] = 0x8000 | 0x03E0;
            mmu.gx.engine.fb_alpha[x] = 16;
        }
        let ppu = NdsPpu::new();
        let mut fb = vec![0u16; 256 * 384];
        ppu.render_scanline(0, &mmu, &mut fb);
        // x=0 occluded by higher-priority BG1 -> pure blue (no 3D blend).
        assert_eq!(fb[0], 0x7C00);
        // x=10 unoccluded -> green (a=16) over red backdrop (b=15).
        assert_eq!(fb[10], 15 | (16 << 5));
    }

    #[test]
    fn affine_identity_and_lcdc_mode2_and_powcnt_swap() {
        let mut mmu = NdsMmu::new();
        // Engine A mode 2 (affine BG2), identity matrix, A on BOTTOM.
        mmu.arm9_io[0] = 0x02;
        mmu.arm9_io[1] = 0x04; // BG2
        mmu.arm9_io[2] = 0x01;
        mmu.arm9_io[0x305] = 0x00; // A on bottom!
        mmu.arm9_io[12..14].copy_from_slice(&((2u16 << 8)).to_le_bytes()); // screen base 2 (0x1000)
        mmu.arm9_io[0x20..0x22].copy_from_slice(&0x0100u16.to_le_bytes()); // pa = 1.0
        mmu.arm9_io[0x26..0x28].copy_from_slice(&0x0100u16.to_le_bytes()); // pd = 1.0
        mmu.vram.banks[0].control = 0x81;
        mmu.vram.banks[0].data[0x1000] = 1;
        mmu.vram.banks[0].data[64..128].fill(2);
        mmu.palette_ram[4..6].copy_from_slice(&0x03E0u16.to_le_bytes());
        let ppu = NdsPpu::new();
        let mut fb = vec![0u16; 256 * 384];
        ppu.render_scanline(0, &mmu, &mut fb);
        assert_eq!(fb[0], 0x7FFF); // top screen (Engine B, display mode 0) forced white
        assert_eq!(fb[192 * 256], 0x03E0); // bottom screen (Engine A) green

        // Non-identity affine rotation (90 deg swap: pa=0, pb=1, pc=1, pd=0) hits tile 1 at (0,0) -> (0,0) or (1,0) -> y=8.
        mmu.arm9_io[0x20..0x22].copy_from_slice(&0x0000u16.to_le_bytes()); // pa = 0
        mmu.arm9_io[0x22..0x24].copy_from_slice(&0x0100u16.to_le_bytes()); // pb = 1
        mmu.arm9_io[0x24..0x26].copy_from_slice(&0x0100u16.to_le_bytes()); // pc = 1
        mmu.arm9_io[0x26..0x28].copy_from_slice(&0x0000u16.to_le_bytes()); // pd = 0
        ppu.render_scanline(0, &mmu, &mut fb);
        assert_eq!(fb[192 * 256], 0x03E0);

        // LCDC display mode 2 (bank A).
        mmu.vram.banks[0].control = 0x80;
        mmu.vram.banks[0].data[0..2].copy_from_slice(&0x7C1Fu16.to_le_bytes());
        mmu.arm9_io[2] = 0x02;
        ppu.render_scanline(0, &mmu, &mut fb);
        assert_eq!(fb[192 * 256], 0x7C1F);
    }

    #[test]
    fn packed_rgb555_blend_math_is_bit_exact_exhaustive() {
        let ref_brighten = |c: u16, f: u32| -> u16 {
            let ch = |v: u32| v + (31 - v) * f / 16;
            (ch(c as u32 & 31) | (ch((c as u32 >> 5) & 31) << 5) | (ch((c as u32 >> 10) & 31) << 10))
                as u16
        };
        let ref_darken = |c: u16, f: u32| -> u16 {
            let ch = |v: u32| v - v * f / 16;
            (ch(c as u32 & 31) | (ch((c as u32 >> 5) & 31) << 5) | (ch((c as u32 >> 10) & 31) << 10))
                as u16
        };
        let ref_alpha = |t: u16, u: u16, eva: u32, evb: u32| -> u16 {
            let ch = |a: u32, b: u32| ((a * eva + b * evb) / 16).min(31);
            (ch(t as u32 & 31, u as u32 & 31)
                | (ch((t as u32 >> 5) & 31, (u as u32 >> 5) & 31) << 5)
                | (ch((t as u32 >> 10) & 31, (u as u32 >> 10) & 31) << 10)) as u16
        };
        let ref_alpha31 = |t: u16, u: u16, a: u32, b: u32| -> u16 {
            let ch = |x: u32, y: u32| ((x * a + y * b) / 31).min(31);
            (ch(t as u32 & 31, u as u32 & 31)
                | (ch((t as u32 >> 5) & 31, (u as u32 >> 5) & 31) << 5)
                | (ch((t as u32 >> 10) & 31, (u as u32 >> 10) & 31) << 10)) as u16
        };

        for f in 0..=16u32 {
            for r in (0..32u16).step_by(3) {
                for g in [0u16, 1, 7, 15, 16, 30, 31] {
                    for b in [0u16, 1, 13, 25, 31] {
                        let c = r | (g << 5) | (b << 10);
                        assert_eq!(NdsPpu::brighten(c, f), ref_brighten(c, f));
                        assert_eq!(NdsPpu::darken(c, f), ref_darken(c, f));
                    }
                }
            }
        }
        for eva in 0..=16u32 {
            for evb in 0..=16u32 {
                for t in [0u16, 0x001F, 0x03E0, 0x7C00, 0x5294, 0x7FFF] {
                    for u in [0u16, 0x0001, 0x03FF, 0x7C1F, 0x294A, 0x7FFF] {
                        assert_eq!(NdsPpu::alpha_blend(t, u, eva, evb), ref_alpha(t, u, eva, evb));
                    }
                }
            }
        }
        for a in 0..=31u32 {
            let b = 31 - a;
            for t in [0u16, 0x0001, 0x001F, 0x03E0, 0x7C00, 0x4E73, 0x7FFF] {
                for u in [0u16, 0x0001, 0x001F, 0x03FF, 0x7C1F, 0x35AD, 0x7FFF] {
                    assert_eq!(
                        NdsPpu::alpha_blend_31_unit(t, u, a, b),
                        ref_alpha31(t, u, a, b)
                    );
                }
            }
        }
    }

    #[test]
    fn clip_affine_axis_matches_brute_force() {
        for limit in [8i32, 16, 64, 128, 256] {
            for lo in [0i32, 5] {
                for hi in [12i32, 32, 128] {
                    if lo >= hi {
                        continue;
                    }
                    for dx in [-600i32, -256, -1, 0, 1, 137, 256, 700] {
                        for rx0 in [-2000i32, -257, -1, 0, 128, (limit << 8) - 1, limit << 8, (limit << 8) + 500] {
                            let mut expected: Option<(i32, i32)> = None;
                            for x in lo..hi {
                                let v = (rx0 + dx * (x - lo)) >> 8;
                                if v >= 0 && v < limit {
                                    expected = Some(match expected {
                                        None => (x, x + 1),
                                        Some((a, _)) => (a, x + 1),
                                    });
                                }
                            }
                            assert_eq!(
                                clip_affine_axis(lo, hi, rx0, dx, limit),
                                expected,
                                "limit={limit} lo={lo} hi={hi} rx0={rx0} dx={dx}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn oam_y_ranges_match_wrap_modulo_256() {
        for y0 in (0..=255u8).step_by(3) {
            for ah in [8u8, 16, 32, 64, 128] {
                let (a0, a1, b0, b1) = obj_y_ranges(y0, ah);
                let mut got = [false; 192];
                for y in a0..a1 { got[y] = true; }
                for y in b0..b1 {
                    assert!(!got[y], "overlapping ranges for y0={y0} ah={ah}");
                    got[y] = true;
                }
                for y in 0..192u32 {
                    let exp = y.wrapping_sub(u32::from(y0)) & 0xFF < u32::from(ah);
                    assert_eq!(got[y as usize], exp, "y0={y0} ah={ah} y={y}");
                }
            }
        }
    }

    #[test]
    fn packed_open_prio_matches_per_lane_decrement() {
        let mut line = ObjLine::empty();
        let mut ref_open = [256u16; 4];
        for x in 0..256usize {
            let seq: &[u8] = match x % 4 {
                0 => &[3, 1, 0],
                1 => &[2, 0],
                2 => &[3, 2, 1],
                _ => &[0],
            };
            for &p in seq {
                if p < line.prio[x] {
                    let old = line.prio[x].min(4) as usize;
                    for cnt in &mut ref_open[p as usize..old] {
                        *cnt -= 1;
                    }
                    line.record_px(x, 0x1234, p);
                    for k in 0..4u8 {
                        let got = (line.open_prio >> (u32::from(k) << 4)) & 0xFFFF;
                        assert_eq!(got as u16, ref_open[k as usize]);
                        assert_eq!(line.is_prio_full(k), ref_open[k as usize] == 0);
                    }
                }
            }
        }
        assert!(!line.is_prio0_full());
        assert_eq!(line.open_prio & 0xFFFF, 64);
        assert!(line.is_prio_full(1));
        assert!(line.is_prio_full(2));
        assert!(line.is_prio_full(3));
    }

    #[test]
    fn top_down_blend_handles_backdrop_semi_obj_and_3d_alpha() {
        let mut mmu = NdsMmu::new();
        mmu.arm9_io[0] = 0x08; // BG0 = 3D
        mmu.arm9_io[1] = 0x13; // BG0 + BG1 + OBJ
        mmu.arm9_io[2] = 0x01;
        mmu.arm9_io[0x305] = 0x80;
        mmu.palette_ram[0..2].copy_from_slice(&10u16.to_le_bytes());
        mmu.palette_ram[2..4].copy_from_slice(&(20u16 << 5).to_le_bytes());
        mmu.palette_ram[0x202..0x204].copy_from_slice(&(30u16 << 10).to_le_bytes());
        mmu.vram.banks[0].control = 0x81;
        mmu.vram.banks[0].data[32..36].fill(0x11);
        mmu.vram.banks[0].data[0x4000..0x4002].copy_from_slice(&1u16.to_le_bytes());
        mmu.vram.banks[5].control = 0x82;
        mmu.vram.banks[5].data[32..64].fill(0x11);
        mmu.arm9_io[8..10].copy_from_slice(&1u16.to_le_bytes());
        mmu.arm9_io[10..12].copy_from_slice(&(2u16 | (8 << 8)).to_le_bytes());
        mmu.oam[0..6].copy_from_slice(&[0, 0x04, 4, 0, 1, 0]);
        mmu.arm9_io[0x50..0x52].copy_from_slice(&(0x3Fu16 | (1 << 6) | (0x22 << 8)).to_le_bytes());
        mmu.arm9_io[0x52..0x54].copy_from_slice(&(8u16 | (4 << 8)).to_le_bytes());

        for x in 2..6usize {
            mmu.gx.engine.fb[x] = 0x8000 | 24;
            mmu.gx.engine.fb_alpha[x] = 16;
        }

        let ppu = NdsPpu::new();
        let mut fb = vec![0u16; 256 * 384];
        ppu.render_scanline(0, &mmu, &mut fb);
        assert_eq!(fb[0], 2 | (10 << 5));
        assert_eq!(fb[2], 12 | (9 << 5));
        assert_eq!(fb[4], 30 << 10);
        assert_eq!(fb[10], 2 | (15 << 10));
        assert_eq!(fb[20], 7);
    }

    #[test]
    fn heavy_mode5_mode2_128_sprites_win_blend_cached_matches_direct() {
        let mut mmu = NdsMmu::new();
        mmu.arm9_io[0x305] = 0x80;
        mmu.write_byte_arm9(0x0400_0240, 0x81);
        mmu.write_byte_arm9(0x0400_0241, 0x89);
        mmu.write_byte_arm9(0x0400_0242, 0x84);
        mmu.write_byte_arm9(0x0400_0243, 0x84);
        mmu.write_byte_arm9(0x0400_0244, 0x82);
        for i in 0..256usize {
            let c = (((i * 3) & 31) | (((i * 5) & 31) << 5) | (((i * 7) & 31) << 10)) as u16;
            mmu.palette_ram[i * 2..i * 2 + 2].copy_from_slice(&c.to_le_bytes());
            mmu.palette_ram[0x200 + i * 2..0x200 + i * 2 + 2].copy_from_slice(&(c ^ 0x2525).to_le_bytes());
            mmu.palette_ram[0x400 + i * 2..0x400 + i * 2 + 2].copy_from_slice(&(c ^ 0x1234).to_le_bytes());
            mmu.palette_ram[0x600 + i * 2..0x600 + i * 2 + 2].copy_from_slice(&(c ^ 0x4321).to_le_bytes());
        }
        for b in [0usize, 2, 3, 4] {
            for (i, d) in mmu.vram.banks[b].data.iter_mut().enumerate() {
                let v = ((i * (17 + b * 4) + (i >> 5) * 13) & 0xFF) as u8;
                *d = if v % 5 == 0 { 0 } else { v };
            }
        }
        for i in (0..mmu.vram.banks[1].data.len()).step_by(2) {
            let px = if (i / 2) % 7 == 0 { 0u16 } else { 0x8000 | ((i as u16) & 0x7FFF) };
            mmu.vram.banks[1].data[i..i + 2].copy_from_slice(&px.to_le_bytes());
        }
        mmu.arm9_io[0..4].copy_from_slice(&(5u32 | (1 << 16) | (0xF << 8) | (1 << 12) | (7 << 13) | 0x10).to_le_bytes());
        mmu.arm9_io[8..10].copy_from_slice(&(3u16 | (8 << 8)).to_le_bytes());
        mmu.arm9_io[10..12].copy_from_slice(&(2u16 | (10 << 8) | 0x80).to_le_bytes());
        mmu.arm9_io[12..14].copy_from_slice(&(1u16 | (8 << 8) | 0x84 | (1 << 14) | (1 << 13)).to_le_bytes());
        mmu.arm9_io[14..16].copy_from_slice(&(0u16 | (12 << 8) | (1 << 14) | (1 << 13)).to_le_bytes());
        mmu.arm9_io[0x1000..0x1004].copy_from_slice(&(2u32 | (1 << 16) | (0xF << 8) | (1 << 12) | (3 << 13) | 0x10).to_le_bytes());
        mmu.arm9_io[0x1008..0x100A].copy_from_slice(&(3u16 | (8 << 8)).to_le_bytes());
        mmu.arm9_io[0x100A..0x100C].copy_from_slice(&(2u16 | (10 << 8) | 0x80).to_le_bytes());
        mmu.arm9_io[0x100C..0x100E].copy_from_slice(&(1u16 | (12 << 8) | (1 << 14) | (1 << 13)).to_le_bytes());
        mmu.arm9_io[0x100E..0x1010].copy_from_slice(&(0u16 | (14 << 8) | (1 << 14)).to_le_bytes());
        for base in [0x20usize, 0x30, 0x1020, 0x1030] {
            mmu.arm9_io[base..base + 2].copy_from_slice(&0x00D0u16.to_le_bytes());
            mmu.arm9_io[base + 2..base + 4].copy_from_slice(&0x0050u16.to_le_bytes());
            mmu.arm9_io[base + 4..base + 6].copy_from_slice(&((-0x0050i16) as u16).to_le_bytes());
            mmu.arm9_io[base + 6..base + 8].copy_from_slice(&0x00D0u16.to_le_bytes());
        }
        for io in [0usize, 0x1000] {
            mmu.arm9_io[io + 0x40..io + 0x42].copy_from_slice(&((20u16 << 8) | 220).to_le_bytes());
            mmu.arm9_io[io + 0x42..io + 0x44].copy_from_slice(&((180u16 << 8) | 60).to_le_bytes());
            mmu.arm9_io[io + 0x44..io + 0x46].copy_from_slice(&((10u16 << 8) | 180).to_le_bytes());
            mmu.arm9_io[io + 0x46..io + 0x48].copy_from_slice(&((30u16 << 8) | 160).to_le_bytes());
            mmu.arm9_io[io + 0x48..io + 0x4A].copy_from_slice(&0x3F3Fu16.to_le_bytes());
            mmu.arm9_io[io + 0x4A..io + 0x4C].copy_from_slice(&0x3E2Fu16.to_le_bytes());
        }
        mmu.arm9_io[0x50..0x52].copy_from_slice(&(0x3F1Fu16 | (1 << 6)).to_le_bytes());
        mmu.arm9_io[0x52..0x54].copy_from_slice(&(9u16 | (7 << 8)).to_le_bytes());
        mmu.arm9_io[0x1050..0x1052].copy_from_slice(&(0x3F1Fu16 | (2 << 6)).to_le_bytes());
        mmu.arm9_io[0x1054] = 6;
        for eng in 0..2usize {
            let base = eng * 0x400;
            for g in 0..32usize {
                let ga = base + g * 32;
                mmu.oam[ga + 6..ga + 8].copy_from_slice(&(0x00C0u16 + (g as u16) * 4).to_le_bytes());
                mmu.oam[ga + 14..ga + 16].copy_from_slice(&(((g as i16 - 16) * 5) as u16).to_le_bytes());
                mmu.oam[ga + 22..ga + 24].copy_from_slice(&((-(g as i16 - 16) * 5) as u16).to_le_bytes());
                mmu.oam[ga + 30..ga + 32].copy_from_slice(&(0x00D0u16 + (g as u16) * 3).to_le_bytes());
            }
            for i in 0..128usize {
                let mode = if i % 17 == 0 { 2u16 } else if i % 11 == 0 { 1 } else if i % 23 == 0 { 3 } else { 0 };
                let aff = i % 3 == 0;
                let mut a0 = ((i * 11) % 180) as u16 | (mode << 10);
                if aff { a0 |= 0x100 | if i % 2 == 0 { 0x200 } else { 0 }; }
                if mode != 3 && i % 4 == 0 { a0 |= 0x2000; }
                let mut a1 = ((i * 29) % 240) as u16 | (((i % 3) as u16) << 14);
                if aff { a1 |= ((i % 32) as u16) << 9; } else { a1 |= ((i % 4) as u16) << 12; }
                let a2 = ((i * 7) % 128) as u16 | (((i % 4) as u16) << 10) | (((i % 16) as u16) << 12);
                let at = base + i * 8;
                mmu.oam[at..at + 2].copy_from_slice(&a0.to_le_bytes());
                mmu.oam[at + 2..at + 4].copy_from_slice(&a1.to_le_bytes());
                mmu.oam[at + 4..at + 6].copy_from_slice(&a2.to_le_bytes());
            }
        }
        mmu.oam_version = mmu.oam_version.wrapping_add(1);

        let mut ppu = NdsPpu::new();
        let mut fb_cached = vec![0u16; 256 * 384];
        let mut fb_direct = vec![0u16; 256 * 384];
        for ly in 0..192u16 {
            ppu.render_scanline_cached(ly, &mmu, &mut fb_cached);
            ppu.render_scanline(ly, &mmu, &mut fb_direct);
        }
        assert_eq!(fb_cached, fb_direct);
        mmu.arm9_io[0x305] = 0x00;
        ppu.render_scanline_cached(96, &mmu, &mut fb_cached);
        ppu.render_scanline(96, &mmu, &mut fb_direct);
        assert_eq!(fb_cached[96 * 256..97 * 256], fb_direct[96 * 256..97 * 256]);
        assert_eq!(
            fb_cached[(192 + 96) * 256..(192 + 97) * 256],
            fb_direct[(192 + 96) * 256..(192 + 97) * 256]
        );
    }
}
