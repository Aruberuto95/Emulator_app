// core/src/nds/gx.rs
//
// NDS 3D geometry engine, command decoder, and software rasterizer.

use crate::nds::mmu::{VramManager, VRAM_BANK_CHUNKS};
use crate::snapshot::{snap_capped_vec, snap_fixed_vec, Snap, Visitor};
use std::collections::HashMap;

const fn build_param_count_lut() -> [i8; 256] {
    let mut lut = [-1i8; 256];
    let mut c = 0usize;
    while c < 256 {
        lut[c] = match c as u8 {
            0x00 | 0x11 | 0x15 | 0x41 => 0,
            0x10 | 0x12..=0x14 | 0x20..=0x22 | 0x24..=0x2B | 0x30..=0x33 | 0x40 | 0x50 | 0x60 | 0x72 => 1,
            0x23 | 0x71 => 2,
            0x1B | 0x1C | 0x70 => 3,
            0x1A => 9,
            0x17 | 0x19 => 12,
            0x16 | 0x18 => 16,
            0x34 => 32,
            _ => -1,
        };
        c += 1;
    }
    lut
}

const PARAM_COUNT_LUT: [i8; 256] = build_param_count_lut();

/// Parameter word count for a geometry command, or `None` if unknown.
#[inline(always)]
pub const fn param_count(cmd: u8) -> Option<u32> {
    let n = PARAM_COUNT_LUT[cmd as usize];
    if n >= 0 { Some(n as u32) } else { None }
}

/// Human-readable name for a GX command opcode.
pub const fn cmd_name(cmd: u8) -> &'static str {
    match cmd {
        0x00 => "NOP",
        0x10 => "MTX_MODE",
        0x11 => "MTX_PUSH",
        0x12 => "MTX_POP",
        0x13 => "MTX_STORE",
        0x14 => "MTX_RESTORE",
        0x15 => "MTX_IDENTITY",
        0x16 => "MTX_LOAD_4x4",
        0x17 => "MTX_LOAD_4x3",
        0x18 => "MTX_MULT_4x4",
        0x19 => "MTX_MULT_4x3",
        0x1A => "MTX_MULT_3x3",
        0x1B => "MTX_SCALE",
        0x1C => "MTX_TRANS",
        0x20 => "COLOR",
        0x21 => "NORMAL",
        0x22 => "TEXCOORD",
        0x23 => "VTX_16",
        0x24 => "VTX_10",
        0x25 => "VTX_XY",
        0x26 => "VTX_XZ",
        0x27 => "VTX_YZ",
        0x28 => "VTX_DIFF",
        0x29 => "POLYGON_ATTR",
        0x2A => "TEXIMAGE_PARAM",
        0x2B => "PLTT_BASE",
        0x30 => "DIF_AMB",
        0x31 => "SPE_EMI",
        0x32 => "LIGHT_VECTOR",
        0x33 => "LIGHT_COLOR",
        0x34 => "SHININESS",
        0x40 => "BEGIN_VTXS",
        0x41 => "END_VTXS",
        0x50 => "SWAP_BUFFERS",
        0x60 => "VIEWPORT",
        0x70 => "BOX_TEST",
        0x71 => "POS_TEST",
        0x72 => "VEC_TEST",
        _ => "?",
    }
}

#[cfg(test)]
const TRACE_CAP: usize = 768;
const TRI_CAP: usize = 16384;
const NO_TRANS_ID: u8 = 0xFF;
const W_NEAR: f32 = 1.0;
const FB_PIXELS: usize = 256 * 192;
const EDGE_EPS: f32 = 1e-4;
const MAX_TEX_CACHE_PIXELS: usize = 256 * 256;
const MAX_TEX_CACHE_BYTES: usize = 4 * 1024 * 1024;
const MAX_TEX_CACHE_ENTRIES: usize = 512;
const INV_31: f32 = 1.0 / 31.0;
const INV_255: f32 = 1.0 / 255.0;

type Mtx = [[f32; 4]; 4];

const IDENTITY: Mtx = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

#[inline]
fn mtx_mul(a: &Mtx, b: &Mtx) -> Mtx {
    let mut out = [[0.0f32; 4]; 4];
    for r in 0..4 {
        let ar = a[r];
        for c in 0..4 {
            out[r][c] = ar[0] * b[0][c] + ar[1] * b[1][c] + ar[2] * b[2][c] + ar[3] * b[3][c];
        }
    }
    out
}

#[inline(always)]
fn fx32(p: u32) -> f32 {
    p as i32 as f32 * (1.0 / 4096.0)
}

#[inline(always)]
fn fx32_raw(v: f32) -> u32 {
    (v * 4096.0).round().clamp(i32::MIN as f32, i32::MAX as f32) as i32 as u32
}

#[inline(always)]
fn fx16(p: u16) -> f32 {
    p as i16 as f32 * (1.0 / 4096.0)
}

#[inline(always)]
fn fx10(p: u32) -> f32 {
    ((((p & 0x3FF) as i32) << 22 >> 22) << 6) as f32 * (1.0 / 4096.0)
}

#[inline(always)]
fn s10n(w: u32, sh: u32) -> f32 {
    ((((w >> sh) & 0x3FF) as i32) << 22 >> 22) as f32 * (1.0 / 512.0)
}

#[inline(always)]
fn rgb5(c: u16) -> [f32; 3] {
    [(c & 0x1F) as f32, ((c >> 5) & 0x1F) as f32, ((c >> 10) & 0x1F) as f32]
}

#[inline(always)]
fn quant5(v: f32) -> u16 {
    v.round().clamp(0.0, 31.0) as u16
}

#[derive(Clone, Copy)]
struct ClipV {
    pos: [f32; 4],
    col: [f32; 3],
    uv: [f32; 2],
}

#[inline]
fn lerp_clipv(a: &ClipV, b: &ClipV, t: f32) -> ClipV {
    ClipV {
        pos: [
            a.pos[0] + (b.pos[0] - a.pos[0]) * t,
            a.pos[1] + (b.pos[1] - a.pos[1]) * t,
            a.pos[2] + (b.pos[2] - a.pos[2]) * t,
            a.pos[3] + (b.pos[3] - a.pos[3]) * t,
        ],
        col: [
            a.col[0] + (b.col[0] - a.col[0]) * t,
            a.col[1] + (b.col[1] - a.col[1]) * t,
            a.col[2] + (b.col[2] - a.col[2]) * t,
        ],
        uv: [
            a.uv[0] + (b.uv[0] - a.uv[0]) * t,
            a.uv[1] + (b.uv[1] - a.uv[1]) * t,
        ],
    }
}

/// Sutherland-Hodgman clip against a single linear half-space `dist(v) >= 0`.
fn clip_poly(input: &[ClipV], out: &mut [ClipV; 8], dist: impl Fn(&ClipV) -> f32) -> usize {
    let n = input.len();
    if n == 0 {
        return 0;
    }
    let mut count = 0usize;
    let mut a = input[n - 1];
    let mut da = dist(&a);
    for &b in input {
        let db = dist(&b);
        let ain = da >= 0.0;
        let bin = db >= 0.0;
        if ain != bin {
            let denom = da - db;
            let t = if denom.abs() > 1e-12 { (da / denom).clamp(0.0, 1.0) } else { 0.0 };
            if count < out.len() {
                out[count] = lerp_clipv(&a, &b, t);
                count += 1;
            }
        }
        if bin && count < out.len() {
            out[count] = b;
            count += 1;
        }
        a = b;
        da = db;
    }
    count
}

#[cfg(test)]
fn clip_near_tri(v: [ClipV; 3]) -> ([[ClipV; 3]; 2], usize) {
    let mut out = [[v[0]; 3]; 2];
    let mut poly = [v[0]; 8];
    let count = clip_poly(&v, &mut poly, |cv| cv.pos[3] - W_NEAR);
    match count {
        3 => {
            out[0] = [poly[0], poly[1], poly[2]];
            (out, 1)
        }
        4 => {
            out[0] = [poly[0], poly[1], poly[2]];
            out[1] = [poly[0], poly[2], poly[3]];
            (out, 2)
        }
        _ => (out, 0),
    }
}

#[derive(Clone, Default)]
struct Tri {
    v: [[f32; 4]; 3],
    col: [u16; 3],
    uv: [[f32; 2]; 3],
    tex: u32,
    pal: u32,
    alpha: u16,
    raw_alpha: u16,
    poly_id: u8,
    attr: u32,
}

#[derive(Clone, Copy)]
struct RasterState {
    viewport: (u32, u32, u32, u32),
    clear: u16,
    clear_alpha: u8,
    wbuffer: bool,
}

/// Compact 4 KiB chunk-dirty snapshot of active texture VRAM banks (A-G with MST == 3).
struct TexSnapshot {
    controls: [u8; 7],
    versions: [u64; 7],
    chunk_versions: [[u32; VRAM_BANK_CHUNKS]; 7],
    banks: [Vec<u8>; 7],
}

impl Default for TexSnapshot {
    fn default() -> Self {
        Self {
            controls: [0; 7],
            versions: [0; 7],
            chunk_versions: [[0; VRAM_BANK_CHUNKS]; 7],
            banks: Default::default(),
        }
    }
}

impl TexSnapshot {
    fn capture(&mut self, vram: &VramManager) {
        for i in 0..7 {
            let ctl = vram.banks[i].control;
            let ver = vram.banks[i].version;
            if ctl & 0x87 == 0x83 {
                let src = &vram.banks[i].data;
                let src_chunks = &vram.banks[i].chunk_versions;
                let unchanged = self.controls[i] == ctl
                    && self.versions[i] == ver
                    && self.banks[i].len() == src.len();
                if unchanged {
                    continue;
                }
                self.controls[i] = ctl;
                self.versions[i] = ver;
                if self.banks[i].len() != src.len() {
                    self.banks[i].resize(src.len(), 0);
                    self.banks[i].copy_from_slice(src);
                    self.chunk_versions[i] = *src_chunks;
                } else {
                    let chunks = ((src.len() + 0xFFF) >> 12).min(VRAM_BANK_CHUNKS);
                    let dst_chunks = &mut self.chunk_versions[i];
                    let dst = &mut self.banks[i];
                    for c in 0..chunks {
                        if dst_chunks[c] != src_chunks[c] {
                            let start = c << 12;
                            let end = (start + 0x1000).min(src.len());
                            dst[start..end].copy_from_slice(&src[start..end]);
                            dst_chunks[c] = src_chunks[c];
                        }
                    }
                }
            } else {
                self.controls[i] = ctl;
                self.versions[i] = ver;
                self.banks[i].clear();
            }
        }
    }

    fn view(&self) -> TextureView<'_> {
        let mut view = TextureView { image: [&[]; 4], palette: [&[]; 6] };
        for i in (0..7).rev() {
            let ctl = self.controls[i];
            if ctl & 0x87 != 0x83 || self.banks[i].is_empty() {
                continue;
            }
            install_bank(&mut view, i, ctl, &self.banks[i]);
        }
        view
    }
}

/// Zero-copy view of texture VRAM bank controls, versions, and 4 KiB chunk versions.
struct TexSourceMeta<'a> {
    controls: [u8; 7],
    versions: [u64; 7],
    img_src: [u8; 4],
    pal_src: [u8; 6],
    chunk_versions: [&'a [u32; VRAM_BANK_CHUNKS]; 7],
}

impl<'a> TexSourceMeta<'a> {
    fn from_parts(
        controls: [u8; 7],
        versions: [u64; 7],
        chunk_versions: [&'a [u32; VRAM_BANK_CHUNKS]; 7],
    ) -> Self {
        let mut img_src = [0xFFu8; 4];
        let mut pal_src = [0xFFu8; 6];
        for i in (0..7).rev() {
            let ctl = controls[i];
            if ctl & 0x87 != 0x83 {
                continue;
            }
            let ofs = usize::from((ctl >> 3) & 3);
            if i < 4 {
                img_src[ofs] = i as u8;
            } else if i == 4 {
                pal_src[..4].fill(4);
            } else {
                pal_src[(ofs & 1) + (ofs >> 1) * 4] = i as u8;
            }
        }
        Self { controls, versions, img_src, pal_src, chunk_versions }
    }

    fn from_vram(vram: &'a VramManager) -> Self {
        let controls = std::array::from_fn(|i| vram.banks[i].control);
        let versions = std::array::from_fn(|i| vram.banks[i].version);
        let chunk_versions = std::array::from_fn(|i| &vram.banks[i].chunk_versions);
        Self::from_parts(controls, versions, chunk_versions)
    }

    fn from_snapshot(snap: &'a TexSnapshot) -> Self {
        let chunk_versions = std::array::from_fn(|i| &snap.chunk_versions[i]);
        Self::from_parts(snap.controls, snap.versions, chunk_versions)
    }
}

struct RasterJob {
    tris: Vec<Tri>,
    tex_snap: TexSnapshot,
    state: RasterState,
}

#[inline]
fn install_bank<'a>(view: &mut TextureView<'a>, i: usize, ctl: u8, data: &'a [u8]) {
    let ofs = usize::from((ctl >> 3) & 3);
    if i < 4 {
        view.image[ofs] = data;
    } else if i == 4 {
        for (slot, bytes) in view.palette[..4].iter_mut().zip(data.chunks_exact(0x4000)) {
            *slot = bytes;
        }
    } else {
        view.palette[(ofs & 1) + (ofs >> 1) * 4] = data;
    }
}

struct TextureView<'a> {
    image: [&'a [u8]; 4],
    palette: [&'a [u8]; 6],
}

impl<'a> TextureView<'a> {
    fn new(vram: &'a VramManager) -> Self {
        let mut view = Self { image: [&[]; 4], palette: [&[]; 6] };
        for (i, bank) in vram.banks[..7].iter().enumerate().rev() {
            if bank.control & 0x87 == 0x83 {
                install_bank(&mut view, i, bank.control, &bank.data);
            }
        }
        view
    }

    #[inline(always)]
    fn read_tex_image(&self, offset: u32) -> u8 {
        self.image
            .get((offset >> 17) as usize)
            .and_then(|s| s.get((offset & 0x1FFFF) as usize))
            .copied()
            .unwrap_or(0)
    }

    #[inline(always)]
    fn read_tex_pal(&self, offset: u32) -> u8 {
        self.palette
            .get((offset >> 14) as usize)
            .and_then(|s| s.get((offset & 0x3FFF) as usize))
            .copied()
            .unwrap_or(0)
    }
}

#[inline(always)]
fn read_img_u16(vram: &TextureView<'_>, addr: u32) -> u16 {
    u16::from_le_bytes([vram.read_tex_image(addr), vram.read_tex_image(addr.wrapping_add(1))])
}

#[inline(always)]
fn read_pal_u16(vram: &TextureView<'_>, addr: u32) -> u16 {
    u16::from_le_bytes([vram.read_tex_pal(addr), vram.read_tex_pal(addr.wrapping_add(1))]) & 0x7FFF
}

#[inline(always)]
fn blend555(a: u16, b: u16, wa: u32, wb: u32, den: u32) -> u16 {
    let r = (((u32::from(a & 0x1F) * wa + u32::from(b & 0x1F) * wb) / den) & 0x1F) as u16;
    let g = ((((u32::from(a >> 5) & 0x1F) * wa + (u32::from(b >> 5) & 0x1F) * wb) / den) & 0x1F) as u16;
    let bl = ((((u32::from(a >> 10) & 0x1F) * wa + (u32::from(b >> 10) & 0x1F) * wb) / den) & 0x1F) as u16;
    r | (g << 5) | (bl << 10)
}

#[inline(always)]
fn pack_texel(color: u16, alpha: u16) -> u32 {
    0x8000_0000 | (u32::from(alpha) << 15) | u32::from(color & 0x7FFF)
}

#[inline(always)]
fn unpack_texel_color(t: u32) -> u16 {
    (t & 0x7FFF) as u16
}

#[inline(always)]
fn unpack_texel_alpha(t: u32) -> u32 {
    (t >> 15) & 0x1F
}

#[inline(always)]
fn mod5(a: u32, b: u32) -> u32 {
    (a * b + 15) / 31
}

#[inline(always)]
fn pack_rgb5(r: u32, g: u32, b: u32) -> u16 {
    (r | (g << 5) | (b << 10) | 0x8000) as u16
}

/// Texture coordinate wrap policy hoisted per triangle axis.
#[derive(Clone, Copy)]
enum WrapMode {
    Repeat,
    Mirror,
    Clamp,
}

impl WrapMode {
    #[inline(always)]
    fn from_flags(repeat: bool, flip: bool) -> Self {
        if repeat {
            if flip { Self::Mirror } else { Self::Repeat }
        } else {
            Self::Clamp
        }
    }

    #[inline(always)]
    fn apply(self, c: i32, n: i32, mask: i32) -> u32 {
        match self {
            Self::Repeat => (c & mask) as u32,
            Self::Mirror => {
                let m = c & (2 * n - 1);
                (if m >= n { 2 * n - 1 - m } else { m }) as u32
            }
            Self::Clamp => c.clamp(0, mask) as u32,
        }
    }
}

/// 1-entry 4x4 compressed block cache used when oversized textures bypass the full cache.
#[derive(Clone, Copy)]
struct CompressedBlockCache {
    addr: u32,
    pal_addr: u32,
    colors: [u32; 4],
}

impl Default for CompressedBlockCache {
    fn default() -> Self {
        Self { addr: u32::MAX, pal_addr: 0, colors: [0; 4] }
    }
}

/// Tracks exact 4 KiB image/palette chunks read while decoding a cached texture.
struct TrackingTexView<'a> {
    inner: &'a TextureView<'a>,
    img_chunks: [u32; 4],
    pal_chunks: [u8; 6],
}

impl<'a> TrackingTexView<'a> {
    fn new(inner: &'a TextureView<'a>) -> Self {
        Self { inner, img_chunks: [0; 4], pal_chunks: [0; 6] }
    }

    #[inline(always)]
    fn read_tex_image(&mut self, offset: u32) -> u8 {
        let slot = (offset >> 17) as usize;
        let inner = (offset & 0x1FFFF) as usize;
        if slot < 4 {
            self.img_chunks[slot] |= 1u32 << (inner >> 12);
        }
        self.inner.read_tex_image(offset)
    }

    #[inline(always)]
    fn read_tex_pal(&mut self, offset: u32) -> u8 {
        let slot = (offset >> 14) as usize;
        let inner = (offset & 0x3FFF) as usize;
        if slot < 6 {
            self.pal_chunks[slot] |= 1u8 << (inner >> 12);
        }
        self.inner.read_tex_pal(offset)
    }

    #[inline(always)]
    fn read_img_u16(&mut self, addr: u32) -> u16 {
        u16::from_le_bytes([self.read_tex_image(addr), self.read_tex_image(addr.wrapping_add(1))])
    }

    #[inline(always)]
    fn read_pal_u16(&mut self, addr: u32) -> u16 {
        u16::from_le_bytes([self.read_tex_pal(addr), self.read_tex_pal(addr.wrapping_add(1))]) & 0x7FFF
    }
}

struct TexCacheEntry {
    texels: Vec<u32>,
    img_chunks: [u32; 4],
    pal_chunks: [u8; 6],
    last_used: u64,
}

/// Bounded (4 MB / 512-entry) decoded texture cache with exact 4 KiB chunk invalidation.
struct TexDecodeCache {
    controls: [u8; 7],
    versions: [u64; 7],
    img_src: [u8; 4],
    pal_src: [u8; 6],
    chunk_versions: [[u32; VRAM_BANK_CHUNKS]; 7],
    entries: HashMap<u64, TexCacheEntry>,
    total_bytes: usize,
    tick: u64,
}

impl Default for TexDecodeCache {
    fn default() -> Self {
        Self {
            controls: [0; 7],
            versions: [0; 7],
            img_src: [0xFF; 4],
            pal_src: [0xFF; 6],
            chunk_versions: [[0; VRAM_BANK_CHUNKS]; 7],
            entries: HashMap::new(),
            total_bytes: 0,
            tick: 0,
        }
    }
}

impl TexDecodeCache {
    fn clear(&mut self) {
        self.entries.clear();
        self.total_bytes = 0;
        self.img_src = [0xFF; 4];
        self.pal_src = [0xFF; 6];
        self.versions = [0; 7];
        self.controls = [0; 7];
        self.chunk_versions = [[0; VRAM_BANK_CHUNKS]; 7];
    }

    fn sync_source(&mut self, meta: &TexSourceMeta<'_>) {
        if self.controls == meta.controls && self.versions == meta.versions {
            return;
        }
        if !self.entries.is_empty() {
            let mut dirty_img = [0u32; 4];
            let mut dirty_pal = [0u8; 6];
            let mut any_dirty = false;

            for slot in 0..4 {
                let src = meta.img_src[slot];
                if src != self.img_src[slot] {
                    dirty_img[slot] = u32::MAX;
                    any_dirty = true;
                } else if src < 4 {
                    let b = src as usize;
                    if self.versions[b] != meta.versions[b] {
                        let old_c = &self.chunk_versions[b];
                        let new_c = meta.chunk_versions[b];
                        let mut mask = 0u32;
                        for c in 0..32 {
                            if old_c[c] != new_c[c] {
                                mask |= 1u32 << c;
                            }
                        }
                        if mask != 0 {
                            dirty_img[slot] = mask;
                            any_dirty = true;
                        }
                    }
                }
            }

            for slot in 0..6 {
                let src = meta.pal_src[slot];
                if src != self.pal_src[slot] {
                    dirty_pal[slot] = 0x0F;
                    any_dirty = true;
                } else if (4..7).contains(&src) {
                    let b = src as usize;
                    if self.versions[b] != meta.versions[b] {
                        let base_c = if b == 4 { slot * 4 } else { 0 };
                        let old_c = &self.chunk_versions[b];
                        let new_c = meta.chunk_versions[b];
                        let mut mask = 0u8;
                        for c in 0..4 {
                            if old_c[base_c + c] != new_c[base_c + c] {
                                mask |= 1u8 << c;
                            }
                        }
                        if mask != 0 {
                            dirty_pal[slot] = mask;
                            any_dirty = true;
                        }
                    }
                }
            }

            if any_dirty {
                let mut freed = 0usize;
                self.entries.retain(|_, e| {
                    let hit_img = (e.img_chunks[0] & dirty_img[0])
                        | (e.img_chunks[1] & dirty_img[1])
                        | (e.img_chunks[2] & dirty_img[2])
                        | (e.img_chunks[3] & dirty_img[3]);
                    let hit_pal = (e.pal_chunks[0] & dirty_pal[0])
                        | (e.pal_chunks[1] & dirty_pal[1])
                        | (e.pal_chunks[2] & dirty_pal[2])
                        | (e.pal_chunks[3] & dirty_pal[3])
                        | (e.pal_chunks[4] & dirty_pal[4])
                        | (e.pal_chunks[5] & dirty_pal[5]);
                    if hit_img != 0 || hit_pal != 0 {
                        freed += e.texels.len() * 4;
                        false
                    } else {
                        true
                    }
                });
                self.total_bytes = self.total_bytes.saturating_sub(freed);
            }
        }

        self.controls = meta.controls;
        self.versions = meta.versions;
        self.img_src = meta.img_src;
        self.pal_src = meta.pal_src;
        for b in 0..7 {
            self.chunk_versions[b] = *meta.chunk_versions[b];
        }
    }

    fn get_or_decode(
        &mut self,
        vram: &TextureView<'_>,
        spec: &TexSpec,
        tex: u32,
        pal: u32,
    ) -> Option<&[u32]> {
        let count = (spec.w as usize) * (spec.h as usize);
        if spec.fmt == 0 || count > MAX_TEX_CACHE_PIXELS {
            return None;
        }
        let key = u64::from(tex & 0x3FF0_FFFF) | (u64::from(pal) << 32);
        self.tick = self.tick.wrapping_add(1);
        let tick = self.tick;

        if self.entries.contains_key(&key) {
            let entry = self.entries.get_mut(&key)?;
            entry.last_used = tick;
            return Some(&entry.texels);
        }

        let need_bytes = count * 4;
        while !self.entries.is_empty()
            && (self.total_bytes + need_bytes > MAX_TEX_CACHE_BYTES
                || self.entries.len() >= MAX_TEX_CACHE_ENTRIES)
        {
            if let Some(&victim_key) =
                self.entries.iter().min_by_key(|(_, e)| e.last_used).map(|(k, _)| k)
            {
                if let Some(removed) = self.entries.remove(&victim_key) {
                    self.total_bytes = self.total_bytes.saturating_sub(removed.texels.len() * 4);
                }
            } else {
                break;
            }
        }

        let mut tracker = TrackingTexView::new(vram);
        let mut texels = vec![0u32; count];
        spec.decode_tracked(&mut tracker, &mut texels);
        self.total_bytes += need_bytes;
        let entry = self.entries.entry(key).or_insert(TexCacheEntry {
            texels,
            img_chunks: tracker.img_chunks,
            pal_chunks: tracker.pal_chunks,
            last_used: tick,
        });
        Some(&entry.texels)
    }
}

/// Hoisted per-triangle texture parameters (avoids recomputing shifts/masks per pixel).
#[derive(Clone, Copy)]
struct TexSpec {
    w: i32,
    h: i32,
    w_shift: u32,
    w_mask: i32,
    h_mask: i32,
    base: u32,
    pal_addr_base: u32,
    fmt: u32,
    wrap_s: WrapMode,
    wrap_t: WrapMode,
    color0_clear: bool,
    blocks_per_row: u32,
}

impl TexSpec {
    #[inline]
    fn from_params(tex: u32, pal_base: u32) -> Self {
        let w_shift = ((tex >> 20) & 7) + 3;
        let h_shift = ((tex >> 23) & 7) + 3;
        let w = 1i32 << w_shift;
        let h = 1i32 << h_shift;
        let fmt = (tex >> 26) & 7;
        Self {
            w,
            h,
            w_shift,
            w_mask: w - 1,
            h_mask: h - 1,
            base: (tex & 0xFFFF) * 8,
            pal_addr_base: if fmt == 2 { pal_base * 8 } else { pal_base * 16 },
            fmt,
            wrap_s: WrapMode::from_flags(tex & (1 << 16) != 0, tex & (1 << 18) != 0),
            wrap_t: WrapMode::from_flags(tex & (1 << 17) != 0, tex & (1 << 19) != 0),
            color0_clear: tex & (1 << 29) != 0,
            blocks_per_row: ((w as u32) / 4).max(1),
        }
    }

    #[inline(always)]
    fn wrap_xy(&self, x: i32, y: i32) -> (u32, u32) {
        (
            self.wrap_s.apply(x, self.w, self.w_mask),
            self.wrap_t.apply(y, self.h, self.h_mask),
        )
    }

    /// Decode the entire texture into `out` while tracking every 4 KiB VRAM chunk read.
    fn decode_tracked(&self, vram: &mut TrackingTexView<'_>, out: &mut [u32]) {
        let w = self.w as u32;
        let h = self.h as u32;
        match self.fmt {
            1 => {
                let mut pal_lut = [u16::MAX; 32];
                for y in 0..h {
                    let row_base = self.base + (y << self.w_shift);
                    let out_row = &mut out[(y << self.w_shift) as usize..((y << self.w_shift) + w) as usize];
                    for (x, dst) in out_row.iter_mut().enumerate() {
                        let b = vram.read_tex_image(row_base + x as u32);
                        let a3 = (b >> 5) as u16;
                        if a3 != 0 {
                            let idx = (b & 0x1F) as usize;
                            let mut c = pal_lut[idx];
                            if c == u16::MAX {
                                c = vram.read_pal_u16(self.pal_addr_base + idx as u32 * 2);
                                pal_lut[idx] = c;
                            }
                            *dst = pack_texel(c, a3 * 4 + a3 / 2);
                        }
                    }
                }
            }
            2 => {
                let mut pal_lut = [0u16; 4];
                for (i, p) in pal_lut.iter_mut().enumerate() {
                    *p = vram.read_pal_u16(self.pal_addr_base + i as u32 * 2);
                }
                for y in 0..h {
                    let row_base = self.base + ((y << self.w_shift) >> 2);
                    let out_row = &mut out[(y << self.w_shift) as usize..((y << self.w_shift) + w) as usize];
                    for (bx, chunk) in out_row.chunks_exact_mut(4).enumerate() {
                        let b = vram.read_tex_image(row_base + bx as u32);
                        for k in 0..4usize {
                            let i = ((b >> (k * 2)) & 3) as usize;
                            if i != 0 || !self.color0_clear {
                                chunk[k] = pack_texel(pal_lut[i], 31);
                            }
                        }
                    }
                }
            }
            3 => {
                let mut pal_lut = [u16::MAX; 16];
                for y in 0..h {
                    let row_base = self.base + ((y << self.w_shift) >> 1);
                    let out_row = &mut out[(y << self.w_shift) as usize..((y << self.w_shift) + w) as usize];
                    for (bx, chunk) in out_row.chunks_exact_mut(2).enumerate() {
                        let b = vram.read_tex_image(row_base + bx as u32);
                        for k in 0..2usize {
                            let i = ((b >> (k * 4)) & 0xF) as usize;
                            if i != 0 || !self.color0_clear {
                                let mut c = pal_lut[i];
                                if c == u16::MAX {
                                    c = vram.read_pal_u16(self.pal_addr_base + i as u32 * 2);
                                    pal_lut[i] = c;
                                }
                                chunk[k] = pack_texel(c, 31);
                            }
                        }
                    }
                }
            }
            4 => {
                let mut pal_lut = [u16::MAX; 256];
                for y in 0..h {
                    let row_base = self.base + (y << self.w_shift);
                    let out_row = &mut out[(y << self.w_shift) as usize..((y << self.w_shift) + w) as usize];
                    for (x, dst) in out_row.iter_mut().enumerate() {
                        let i = vram.read_tex_image(row_base + x as u32) as usize;
                        if i != 0 || !self.color0_clear {
                            let mut c = pal_lut[i];
                            if c == u16::MAX {
                                c = vram.read_pal_u16(self.pal_addr_base + i as u32 * 2);
                                pal_lut[i] = c;
                            }
                            *dst = pack_texel(c, 31);
                        }
                    }
                }
            }
            5 => {
                let blocks_y = h / 4;
                let blocks_x = w / 4;
                for by in 0..blocks_y {
                    for bx in 0..blocks_x {
                        let texel_addr = self.base + (by * self.blocks_per_row + bx) * 4;
                        let index_addr = if texel_addr < 0x20000 {
                            0x20000 + texel_addr / 2
                        } else if (0x40000..0x60000).contains(&texel_addr) {
                            0x30000 + (texel_addr - 0x40000) / 2
                        } else {
                            continue;
                        };
                        let index = vram.read_img_u16(index_addr);
                        let pal = self.pal_addr_base + (u32::from(index) & 0x3FFF) * 4;
                        let mode = index >> 14;
                        let c0 = vram.read_pal_u16(pal);
                        let c1 = vram.read_pal_u16(pal + 2);
                        let c2 = match mode {
                            0 | 2 => vram.read_pal_u16(pal + 4),
                            1 => blend555(c0, c1, 1, 1, 2),
                            _ => blend555(c0, c1, 5, 3, 8),
                        };
                        let c3 = match mode {
                            0 | 1 => 0u32,
                            2 => pack_texel(vram.read_pal_u16(pal + 6), 31),
                            _ => pack_texel(blend555(c0, c1, 3, 5, 8), 31),
                        };
                        let colors = [pack_texel(c0, 31), pack_texel(c1, 31), pack_texel(c2, 31), c3];
                        for py in 0..4u32 {
                            let bits = vram.read_tex_image(texel_addr + py);
                            let dst_row = (((by * 4 + py) << self.w_shift) + bx * 4) as usize;
                            out[dst_row] = colors[(bits & 3) as usize];
                            out[dst_row + 1] = colors[((bits >> 2) & 3) as usize];
                            out[dst_row + 2] = colors[((bits >> 4) & 3) as usize];
                            out[dst_row + 3] = colors[((bits >> 6) & 3) as usize];
                        }
                    }
                }
            }
            6 => {
                let mut pal_lut = [u16::MAX; 8];
                for y in 0..h {
                    let row_base = self.base + (y << self.w_shift);
                    let out_row = &mut out[(y << self.w_shift) as usize..((y << self.w_shift) + w) as usize];
                    for (x, dst) in out_row.iter_mut().enumerate() {
                        let b = vram.read_tex_image(row_base + x as u32);
                        let alpha = (b >> 3) as u16;
                        if alpha != 0 {
                            let idx = (b & 7) as usize;
                            let mut c = pal_lut[idx];
                            if c == u16::MAX {
                                c = vram.read_pal_u16(self.pal_addr_base + idx as u32 * 2);
                                pal_lut[idx] = c;
                            }
                            *dst = pack_texel(c, alpha);
                        }
                    }
                }
            }
            7 => {
                for y in 0..h {
                    let row_base = self.base + ((y << self.w_shift) << 1);
                    let out_row = &mut out[(y << self.w_shift) as usize..((y << self.w_shift) + w) as usize];
                    for (x, dst) in out_row.iter_mut().enumerate() {
                        let c = vram.read_img_u16(row_base + x as u32 * 2);
                        if c & 0x8000 != 0 {
                            *dst = pack_texel(c & 0x7FFF, 31);
                        }
                    }
                }
            }
            _ => {}
        }
    }

    #[inline]
    fn fetch_packed_uncached(
        &self,
        vram: &TextureView<'_>,
        x: i32,
        y: i32,
        pal_lut: &mut [u16; 256],
        blk: &mut CompressedBlockCache,
    ) -> u32 {
        let (tx, ty) = self.wrap_xy(x, y);
        let wu = self.w as u32;
        match self.fmt {
            1 => {
                let b = vram.read_tex_image(self.base + ty * wu + tx);
                let a3 = (b >> 5) as u16;
                if a3 == 0 {
                    return 0;
                }
                let idx = (b & 0x1F) as usize;
                let mut c = pal_lut[idx];
                if c == u16::MAX {
                    c = read_pal_u16(vram, self.pal_addr_base + idx as u32 * 2);
                    pal_lut[idx] = c;
                }
                pack_texel(c, a3 * 4 + a3 / 2)
            }
            2 => {
                let b = vram.read_tex_image(self.base + ((ty * wu + tx) >> 2));
                let idx = ((b >> ((tx & 3) * 2)) & 3) as usize;
                if idx == 0 && self.color0_clear {
                    return 0;
                }
                let mut c = pal_lut[idx];
                if c == u16::MAX {
                    c = read_pal_u16(vram, self.pal_addr_base + idx as u32 * 2);
                    pal_lut[idx] = c;
                }
                pack_texel(c, 31)
            }
            3 => {
                let b = vram.read_tex_image(self.base + ((ty * wu + tx) >> 1));
                let idx = ((b >> ((tx & 1) * 4)) & 0xF) as usize;
                if idx == 0 && self.color0_clear {
                    return 0;
                }
                let mut c = pal_lut[idx];
                if c == u16::MAX {
                    c = read_pal_u16(vram, self.pal_addr_base + idx as u32 * 2);
                    pal_lut[idx] = c;
                }
                pack_texel(c, 31)
            }
            4 => {
                let idx = vram.read_tex_image(self.base + ty * wu + tx) as usize;
                if idx == 0 && self.color0_clear {
                    return 0;
                }
                let mut c = pal_lut[idx];
                if c == u16::MAX {
                    c = read_pal_u16(vram, self.pal_addr_base + idx as u32 * 2);
                    pal_lut[idx] = c;
                }
                pack_texel(c, 31)
            }
            5 => {
                let texel_addr = self.base + ((ty / 4) * self.blocks_per_row + tx / 4) * 4;
                if blk.addr != texel_addr || blk.pal_addr != self.pal_addr_base {
                    let index_addr = if texel_addr < 0x20000 {
                        0x20000 + texel_addr / 2
                    } else if (0x40000..0x60000).contains(&texel_addr) {
                        0x30000 + (texel_addr - 0x40000) / 2
                    } else {
                        return 0;
                    };
                    let index = read_img_u16(vram, index_addr);
                    let pal = self.pal_addr_base + (u32::from(index) & 0x3FFF) * 4;
                    let mode = index >> 14;
                    let c0 = read_pal_u16(vram, pal);
                    let c1 = read_pal_u16(vram, pal + 2);
                    let c2 = match mode {
                        0 | 2 => read_pal_u16(vram, pal + 4),
                        1 => blend555(c0, c1, 1, 1, 2),
                        _ => blend555(c0, c1, 5, 3, 8),
                    };
                    let c3 = match mode {
                        0 | 1 => 0u32,
                        2 => pack_texel(read_pal_u16(vram, pal + 6), 31),
                        _ => pack_texel(blend555(c0, c1, 3, 5, 8), 31),
                    };
                    *blk = CompressedBlockCache {
                        addr: texel_addr,
                        pal_addr: self.pal_addr_base,
                        colors: [pack_texel(c0, 31), pack_texel(c1, 31), pack_texel(c2, 31), c3],
                    };
                }
                let bits = vram.read_tex_image(texel_addr + (ty & 3));
                blk.colors[((bits >> ((tx & 3) * 2)) & 3) as usize]
            }
            6 => {
                let b = vram.read_tex_image(self.base + ty * wu + tx);
                let alpha = (b >> 3) as u16;
                if alpha == 0 {
                    return 0;
                }
                let idx = (b & 7) as usize;
                let mut c = pal_lut[idx];
                if c == u16::MAX {
                    c = read_pal_u16(vram, self.pal_addr_base + idx as u32 * 2);
                    pal_lut[idx] = c;
                }
                pack_texel(c, alpha)
            }
            7 => {
                let c = read_img_u16(vram, self.base + (ty * wu + tx) * 2);
                if c & 0x8000 != 0 { pack_texel(c & 0x7FFF, 31) } else { 0 }
            }
            _ => 0,
        }
    }

    #[inline]
    fn fetch(&self, vram: &TextureView<'_>, x: i32, y: i32) -> Option<(u16, u16)> {
        let mut pal_lut = [u16::MAX; 256];
        let mut blk = CompressedBlockCache::default();
        let packed = self.fetch_packed_uncached(vram, x, y, &mut pal_lut, &mut blk);
        (packed != 0).then(|| (unpack_texel_color(packed), unpack_texel_alpha(packed) as u16))
    }
}

/// Decode a whole texture exactly as the rasterizer samples it (BGR555 + bit15 opaque).
pub fn decode_texture(vram: &VramManager, tex: u32, pal: u32) -> (usize, usize, Vec<u16>) {
    let view = TextureView::new(vram);
    let spec = TexSpec::from_params(tex, pal);
    let (w, h) = (spec.w as usize, spec.h as usize);
    let mut out = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            out.push(match spec.fetch(&view, x as i32, y as i32) {
                Some((c, _)) => c | 0x8000,
                None => 0,
            });
        }
    }
    (w, h, out)
}

pub struct Gx3d {
    mtx_mode: u32,
    proj: Mtx,
    pos: Mtx,
    vec: Mtx,
    tex_mtx: Mtx,
    proj_stack: Mtx,
    pos_stack: [Mtx; 32],
    vec_stack: [Mtx; 32],
    tex_stack: Mtx,
    stack_ptr: usize,
    color: u16,
    last_vtx: [f32; 3],
    prim: u32,
    verts: Vec<([f32; 4], u16, [f32; 2])>,
    tris: Vec<Tri>,
    /// Reusable triangle buffer swapped with `tris` on eager/deferred swap.
    tris_pool: Vec<Tri>,
    opaque_order: Vec<usize>,
    trans_order: Vec<(f32, usize)>,
    cur_uv: [f32; 2],
    pub teximage: u32,
    pltt_base: u32,
    pub swap_pending: bool,
    clip: Mtx,
    clip_dirty: bool,
    zbuf: Vec<f32>,
    /// True when `zbuf` currently stores `1/w` (closer = larger) instead of `w` or `z/w`.
    zbuf_is_inv_w: bool,
    pub clear_px: u16,
    clear_alpha: u8,
    viewport: (u32, u32, u32, u32),
    dif_amb: u32,
    spe_emi: u32,
    shininess: [u8; 128],
    light_vec: [[f32; 3]; 4],
    light_color: [u16; 4],
    // Pre-unpacked lighting caches (non-serialized; rebuilt on 0x30..=0x34 and Snap load).
    dif_rgb: [f32; 3],
    amb_rgb: [f32; 3],
    spe_rgb: [f32; 3],
    emi_rgb: [f32; 3],
    light_rgb: [[f32; 3]; 4],
    neg_half_vec: [[f32; 3]; 4],
    shininess_f32: [f32; 128],
    poly_attr: u32,
    poly_attr_active: u32,
    wbuffer: bool,
    strip_odd: bool,
    /// BOX_TEST / POS_TEST / VEC_TEST results for GXSTAT (0x600), POS_RESULT (0x620), VEC_RESULT (0x630).
    pub box_test_ok: bool,
    pub pos_result: [u32; 4],
    pub vec_result: [u16; 3],
    /// Front/back 3D framebuffers (bit 15 = non-empty pixel).
    pub fb: Vec<u16>,
    /// Per-pixel 5-bit alpha for the front buffer (31 = opaque / legacy direct write).
    pub fb_alpha: Vec<u8>,
    fb_back: Vec<u16>,
    fb_back_alpha: Vec<u8>,
    pub fb_ready: bool,
    front_job: Option<RasterJob>,
    back_job: Option<RasterJob>,
    snap_pool: Option<TexSnapshot>,
    tex_cache: TexDecodeCache,
    trans_id: Vec<u8>,
    texgen_off: bool,
    flat_light: bool,
    cull_off: bool,
    no_ztest: bool,
    zeropx_log: bool,
    pub swap_count: u32,
    pub max_tris_per_frame: usize,
    pub last_frame_tris: usize,
    pub tris_dropped: u32,
    pub prof_raster_ns: u64,
    pub prof_deferred_ns: u64,
    pub last_culled: u32,
    pub zero_scale_count: u32,
}

impl Default for Gx3d {
    fn default() -> Self {
        Self {
            mtx_mode: 0,
            proj: IDENTITY,
            pos: IDENTITY,
            vec: IDENTITY,
            tex_mtx: IDENTITY,
            proj_stack: IDENTITY,
            pos_stack: [IDENTITY; 32],
            vec_stack: [IDENTITY; 32],
            tex_stack: IDENTITY,
            stack_ptr: 0,
            color: 0x7FFF,
            last_vtx: [0.0; 3],
            prim: 0,
            verts: Vec::new(),
            tris: Vec::new(),
            tris_pool: Vec::new(),
            opaque_order: Vec::new(),
            trans_order: Vec::new(),
            cur_uv: [0.0; 2],
            teximage: 0,
            pltt_base: 0,
            swap_pending: false,
            clip: IDENTITY,
            clip_dirty: false,
            zbuf: vec![f32::INFINITY; FB_PIXELS],
            zbuf_is_inv_w: false,
            clear_px: 0,
            clear_alpha: 31,
            viewport: (0, 0, 255, 191),
            dif_amb: 0,
            spe_emi: 0,
            shininess: [0; 128],
            light_vec: [[0.0; 3]; 4],
            light_color: [0; 4],
            dif_rgb: [0.0; 3],
            amb_rgb: [0.0; 3],
            spe_rgb: [0.0; 3],
            emi_rgb: [0.0; 3],
            light_rgb: [[0.0; 3]; 4],
            neg_half_vec: [[0.0, 0.0, 1.0]; 4],
            shininess_f32: [0.0; 128],
            poly_attr: 0,
            poly_attr_active: 0,
            wbuffer: false,
            strip_odd: false,
            box_test_ok: true,
            pos_result: [0; 4],
            vec_result: [0; 3],
            fb: vec![0; FB_PIXELS],
            fb_alpha: vec![31; FB_PIXELS],
            fb_back: vec![0; FB_PIXELS],
            fb_back_alpha: vec![31; FB_PIXELS],
            fb_ready: false,
            front_job: None,
            back_job: None,
            snap_pool: None,
            tex_cache: TexDecodeCache::default(),
            trans_id: vec![NO_TRANS_ID; FB_PIXELS],
            texgen_off: std::env::var_os("GX_NO_TEXGEN").is_some(),
            flat_light: std::env::var_os("GX_FLAT_LIGHT").is_some(),
            cull_off: std::env::var("GX_NO_CULL").ok().as_deref() == Some("1"),
            no_ztest: std::env::var_os("GX_NO_ZTEST").is_some(),
            zeropx_log: std::env::var_os("GX_ZEROPX").is_some(),
            swap_count: 0,
            max_tris_per_frame: 0,
            last_frame_tris: 0,
            tris_dropped: 0,
            prof_raster_ns: 0,
            prof_deferred_ns: 0,
            last_culled: 0,
            zero_scale_count: 0,
        }
    }
}

impl Gx3d {
    /// Update `clear_px` and `clear_alpha` from `CLEAR_COLOR` (0x04000350).
    pub fn set_clear_color(&mut self, val: u32) {
        let a = ((val >> 16) & 0x1F) as u8;
        self.clear_alpha = a;
        self.clear_px = if a != 0 { (val as u16 & 0x7FFF) | 0x8000 } else { 0 };
    }

    /// Approximate `(poly_ram_count, vtx_ram_count)` for `RAM_COUNT` (0x04000604).
    #[inline]
    pub fn ram_count(&self) -> (u16, u16) {
        let polys = self.tris.len().min(2048) as u16;
        let verts = (self.tris.len() * 3).min(6144) as u16;
        (polys, verts)
    }

    #[inline]
    fn cur(&mut self) -> &mut Mtx {
        if self.mtx_mode != 3 {
            self.clip_dirty = true;
        }
        match self.mtx_mode {
            0 => &mut self.proj,
            3 => &mut self.tex_mtx,
            _ => &mut self.pos,
        }
    }

    #[inline]
    fn set_light_vec(&mut self, idx: usize, lv: [f32; 3]) {
        self.light_vec[idx] = lv;
        let h = [lv[0], lv[1], lv[2] - 1.0];
        let inv_hm = 1.0 / (h[0] * h[0] + h[1] * h[1] + h[2] * h[2]).sqrt().max(1e-6);
        self.neg_half_vec[idx] = [-h[0] * inv_hm, -h[1] * inv_hm, -h[2] * inv_hm];
    }

    #[inline]
    fn set_light_color(&mut self, idx: usize, w: u32) {
        let c = w as u16 & 0x7FFF;
        self.light_color[idx] = c;
        let rgb = rgb5(c);
        self.light_rgb[idx] = [rgb[0] * INV_31, rgb[1] * INV_31, rgb[2] * INV_31];
    }

    fn rebuild_light_cache(&mut self) {
        self.dif_rgb = rgb5(self.dif_amb as u16 & 0x7FFF);
        self.amb_rgb = rgb5((self.dif_amb >> 16) as u16 & 0x7FFF);
        self.spe_rgb = rgb5(self.spe_emi as u16 & 0x7FFF);
        self.emi_rgb = rgb5((self.spe_emi >> 16) as u16 & 0x7FFF);
        for l in 0..4 {
            let lv = self.light_vec[l];
            self.set_light_vec(l, lv);
            let lc = u32::from(self.light_color[l]);
            self.set_light_color(l, lc);
        }
        for i in 0..128 {
            self.shininess_f32[i] = self.shininess[i] as f32 * INV_255;
        }
    }

    #[inline]
    fn convert_zbuf_wbuf(&mut self, to_wire: bool) {
        if to_wire {
            for z in &mut self.zbuf {
                *z = if *z > 0.0 { 1.0 / *z } else { f32::INFINITY };
            }
            self.zbuf_is_inv_w = false;
        } else {
            for z in &mut self.zbuf {
                *z = if z.is_finite() && *z > 0.0 { 1.0 / *z } else { 0.0 };
            }
            self.zbuf_is_inv_w = true;
        }
    }

    #[inline]
    fn mult(&mut self, m: Mtx) {
        let cur = self.cur();
        *cur = mtx_mul(&m, cur);
        if self.mtx_mode == 2 {
            self.vec = mtx_mul(&m, &self.vec);
        }
    }

    #[inline]
    fn vec_dir(&self, v: [f32; 3]) -> [f32; 3] {
        [
            v[0] * self.vec[0][0] + v[1] * self.vec[1][0] + v[2] * self.vec[2][0],
            v[0] * self.vec[0][1] + v[1] * self.vec[1][1] + v[2] * self.vec[2][1],
            v[0] * self.vec[0][2] + v[1] * self.vec[1][2] + v[2] * self.vec[2][2],
        ]
    }

    #[inline]
    fn refresh_clip(&mut self) {
        if self.clip_dirty {
            self.clip = mtx_mul(&self.pos, &self.proj);
            self.clip_dirty = false;
        }
    }

    #[inline]
    fn transform_clip(&mut self, x: f32, y: f32, z: f32) -> [f32; 4] {
        self.refresh_clip();
        let c = &self.clip;
        [
            x * c[0][0] + y * c[1][0] + z * c[2][0] + c[3][0],
            x * c[0][1] + y * c[1][1] + z * c[2][1] + c[3][1],
            x * c[0][2] + y * c[1][2] + z * c[2][2] + c[3][2],
            x * c[0][3] + y * c[1][3] + z * c[2][3] + c[3][3],
        ]
    }

    fn exec_box_test(&mut self, p: &[u32]) {
        let w0 = p.first().copied().unwrap_or(0);
        let w1 = p.get(1).copied().unwrap_or(0);
        let w2 = p.get(2).copied().unwrap_or(0);
        let x0 = fx16(w0 as u16);
        let y0 = fx16((w0 >> 16) as u16);
        let z0 = fx16(w1 as u16);
        let x1 = x0 + fx16((w1 >> 16) as u16);
        let y1 = y0 + fx16(w2 as u16);
        let z1 = z0 + fx16((w2 >> 16) as u16);

        let mut out_mask = 0x3Fu8;
        for &x in &[x0, x1] {
            for &y in &[y0, y1] {
                for &z in &[z0, z1] {
                    let v = self.transform_clip(x, y, z);
                    let mut m = 0u8;
                    if v[0] < -v[3] { m |= 1 << 0; }
                    if v[0] > v[3] { m |= 1 << 1; }
                    if v[1] < -v[3] { m |= 1 << 2; }
                    if v[1] > v[3] { m |= 1 << 3; }
                    if v[2] < -v[3] { m |= 1 << 4; }
                    if v[2] > v[3] { m |= 1 << 5; }
                    out_mask &= m;
                }
            }
        }
        self.box_test_ok = out_mask == 0;
    }

    fn exec(&mut self, cmd: u8, p: &[u32]) {
        match cmd {
            0x10 => self.mtx_mode = p.first().copied().unwrap_or(0) & 3,
            0x11 => match self.mtx_mode {
                0 => self.proj_stack = self.proj,
                3 => self.tex_stack = self.tex_mtx,
                _ => {
                    self.pos_stack[self.stack_ptr & 31] = self.pos;
                    self.vec_stack[self.stack_ptr & 31] = self.vec;
                    self.stack_ptr = (self.stack_ptr + 1).min(63);
                }
            },
            0x12 => {
                if self.mtx_mode != 3 {
                    self.clip_dirty = true;
                }
                match self.mtx_mode {
                    0 => self.proj = self.proj_stack,
                    3 => self.tex_mtx = self.tex_stack,
                    _ => {
                        let n = ((p.first().copied().unwrap_or(1) & 0x3F) as i32) << 26 >> 26;
                        self.stack_ptr = (self.stack_ptr as i32 - n).clamp(0, 63) as usize;
                        self.pos = self.pos_stack[self.stack_ptr & 31];
                        self.vec = self.vec_stack[self.stack_ptr & 31];
                    }
                }
            }
            0x13 => {
                let s = (p.first().copied().unwrap_or(0) & 0x1F) as usize;
                match self.mtx_mode {
                    0 => self.proj_stack = self.proj,
                    3 => self.tex_stack = self.tex_mtx,
                    _ => {
                        self.pos_stack[s] = self.pos;
                        self.vec_stack[s] = self.vec;
                    }
                }
            }
            0x14 => {
                if self.mtx_mode != 3 {
                    self.clip_dirty = true;
                }
                let s = (p.first().copied().unwrap_or(0) & 0x1F) as usize;
                match self.mtx_mode {
                    0 => self.proj = self.proj_stack,
                    3 => self.tex_mtx = self.tex_stack,
                    _ => {
                        self.pos = self.pos_stack[s];
                        self.vec = self.vec_stack[s];
                    }
                }
            }
            0x15 => {
                *self.cur() = IDENTITY;
                if self.mtx_mode == 2 {
                    self.vec = IDENTITY;
                }
            }
            0x16 | 0x18 => {
                let mut m = IDENTITY;
                for (i, &w) in p.iter().take(16).enumerate() {
                    m[i / 4][i % 4] = fx32(w);
                }
                if cmd == 0x16 {
                    *self.cur() = m;
                    if self.mtx_mode == 2 {
                        self.vec = m;
                    }
                } else {
                    self.mult(m);
                }
            }
            0x17 | 0x19 => {
                let mut m = IDENTITY;
                for (i, &w) in p.iter().take(12).enumerate() {
                    m[i / 3][i % 3] = fx32(w);
                }
                if cmd == 0x17 {
                    *self.cur() = m;
                    if self.mtx_mode == 2 {
                        self.vec = m;
                    }
                } else {
                    self.mult(m);
                }
            }
            0x1A => {
                let mut m = IDENTITY;
                for (i, &w) in p.iter().take(9).enumerate() {
                    m[i / 3][i % 3] = fx32(w);
                }
                self.mult(m);
            }
            0x1B => {
                let sx = fx32(p.first().copied().unwrap_or(0x1000));
                let sy = fx32(p.get(1).copied().unwrap_or(0x1000));
                let sz = fx32(p.get(2).copied().unwrap_or(0x1000));
                if p.len() >= 3 && p[..3].iter().all(|&w| w == 0) {
                    self.zero_scale_count = self.zero_scale_count.wrapping_add(1);
                }
                let m = match self.mtx_mode {
                    0 => {
                        self.clip_dirty = true;
                        &mut self.proj
                    }
                    3 => &mut self.tex_mtx,
                    _ => {
                        self.clip_dirty = true;
                        &mut self.pos
                    }
                };
                for c in 0..4 {
                    m[0][c] *= sx;
                    m[1][c] *= sy;
                    m[2][c] *= sz;
                }
            }
            0x1C => {
                let tx = fx32(p.first().copied().unwrap_or(0));
                let ty = fx32(p.get(1).copied().unwrap_or(0));
                let tz = fx32(p.get(2).copied().unwrap_or(0));
                let mode = self.mtx_mode;
                let m = self.cur();
                for c in 0..4 {
                    m[3][c] += tx * m[0][c] + ty * m[1][c] + tz * m[2][c];
                }
                if mode == 2 {
                    for c in 0..4 {
                        self.vec[3][c] += tx * self.vec[0][c] + ty * self.vec[1][c] + tz * self.vec[2][c];
                    }
                }
            }
            0x20 => self.color = (p.first().copied().unwrap_or(0) as u16) & 0x7FFF,
            0x21 => {
                let w = p.first().copied().unwrap_or(0);
                if self.flat_light {
                    self.color = self.dif_amb as u16 & 0x7FFF;
                } else {
                    let light_mask = self.poly_attr_active & 0xF;
                    let ns = [s10n(w, 0), s10n(w, 10), s10n(w, 20)];
                    if light_mask == 0 {
                        self.color = (self.spe_emi >> 16) as u16 & 0x7FFF;
                    } else {
                        let n = self.vec_dir(ns);
                        let dif = self.dif_rgb;
                        let amb = self.amb_rgb;
                        let spe = self.spe_rgb;
                        let use_shiny = self.spe_emi & 0x8000 != 0;
                        let mut acc = self.emi_rgb;
                        for l in 0..4 {
                            if light_mask & (1 << l) == 0 {
                                continue;
                            }
                            let lc = self.light_rgb[l];
                            let lv = self.light_vec[l];
                            let nh = self.neg_half_vec[l];
                            let dl = (-(lv[0] * n[0] + lv[1] * n[1] + lv[2] * n[2])).max(0.0);
                            let hd = (nh[0] * n[0] + nh[1] * n[1] + nh[2] * n[2]).max(0.0);
                            let mut sl = (2.0 * hd * hd - 1.0).max(0.0);
                            if use_shiny {
                                let idx = (sl * 127.0).clamp(0.0, 127.0) as usize;
                                sl = self.shininess_f32[idx];
                            }
                            acc[0] += (dif[0] * dl + amb[0] + spe[0] * sl) * lc[0];
                            acc[1] += (dif[1] * dl + amb[1] + spe[1] * sl) * lc[1];
                            acc[2] += (dif[2] * dl + amb[2] + spe[2] * sl) * lc[2];
                        }
                        self.color = quant5(acc[0]) | (quant5(acc[1]) << 5) | (quant5(acc[2]) << 10);
                    }
                    // Texgen mode 2: normal source.
                    if (self.teximage >> 30) & 3 == 2 && !self.texgen_off {
                        let m = &self.tex_mtx;
                        self.cur_uv = [
                            ns[0] * m[0][0] + ns[1] * m[1][0] + ns[2] * m[2][0] + m[3][0] * (1.0 / 16.0),
                            ns[0] * m[0][1] + ns[1] * m[1][1] + ns[2] * m[2][1] + m[3][1] * (1.0 / 16.0),
                        ];
                    }
                }
            }
            0x22 => {
                let w = p.first().copied().unwrap_or(0);
                let s = (w as u16 as i16) as f32 * (1.0 / 16.0);
                let t = ((w >> 16) as u16 as i16) as f32 * (1.0 / 16.0);
                self.cur_uv = if (self.teximage >> 30) & 3 == 1 && !self.texgen_off {
                    let m = &self.tex_mtx;
                    [
                        s * m[0][0] + t * m[1][0] + (m[2][0] + m[3][0]) * (1.0 / 16.0),
                        s * m[0][1] + t * m[1][1] + (m[2][1] + m[3][1]) * (1.0 / 16.0),
                    ]
                } else {
                    [s, t]
                };
            }
            0x23 => {
                let w0 = p.first().copied().unwrap_or(0);
                let w1 = p.get(1).copied().unwrap_or(0);
                self.vertex(fx16(w0 as u16), fx16((w0 >> 16) as u16), fx16(w1 as u16));
            }
            0x24 => {
                let w = p.first().copied().unwrap_or(0);
                self.vertex(fx10(w), fx10(w >> 10), fx10(w >> 20));
            }
            0x25 => {
                let w = p.first().copied().unwrap_or(0);
                self.vertex(fx16(w as u16), fx16((w >> 16) as u16), self.last_vtx[2]);
            }
            0x26 => {
                let w = p.first().copied().unwrap_or(0);
                self.vertex(fx16(w as u16), self.last_vtx[1], fx16((w >> 16) as u16));
            }
            0x27 => {
                let w = p.first().copied().unwrap_or(0);
                self.vertex(self.last_vtx[0], fx16(w as u16), fx16((w >> 16) as u16));
            }
            0x28 => {
                let w = p.first().copied().unwrap_or(0);
                let d = |sh: u32| (((w >> sh) & 0x3FF) as i32) << 22 >> 22;
                self.vertex(
                    self.last_vtx[0] + d(0) as f32 * (1.0 / 4096.0),
                    self.last_vtx[1] + d(10) as f32 * (1.0 / 4096.0),
                    self.last_vtx[2] + d(20) as f32 * (1.0 / 4096.0),
                );
            }
            0x29 => self.poly_attr = p.first().copied().unwrap_or(0),
            0x2A => self.teximage = p.first().copied().unwrap_or(0),
            0x2B => self.pltt_base = p.first().copied().unwrap_or(0) & 0x1FFF,
            0x30 => {
                let w = p.first().copied().unwrap_or(0);
                self.dif_amb = w;
                self.dif_rgb = rgb5(w as u16 & 0x7FFF);
                self.amb_rgb = rgb5((w >> 16) as u16 & 0x7FFF);
                if w & 0x8000 != 0 {
                    self.color = w as u16 & 0x7FFF;
                }
            }
            0x31 => {
                let w = p.first().copied().unwrap_or(0);
                self.spe_emi = w;
                self.spe_rgb = rgb5(w as u16 & 0x7FFF);
                self.emi_rgb = rgb5((w >> 16) as u16 & 0x7FFF);
            }
            0x32 => {
                let w = p.first().copied().unwrap_or(0);
                let lv = self.vec_dir([s10n(w, 0), s10n(w, 10), s10n(w, 20)]);
                self.set_light_vec(((w >> 30) & 3) as usize, lv);
            }
            0x33 => {
                let w = p.first().copied().unwrap_or(0);
                self.set_light_color(((w >> 30) & 3) as usize, w);
            }
            0x34 => {
                for (i, &w) in p.iter().take(32).enumerate() {
                    let b = w.to_le_bytes();
                    self.shininess[i * 4..i * 4 + 4].copy_from_slice(&b);
                    for k in 0..4 {
                        self.shininess_f32[i * 4 + k] = b[k] as f32 * INV_255;
                    }
                }
            }
            0x40 => {
                self.prim = p.first().copied().unwrap_or(0) & 3;
                self.poly_attr_active = self.poly_attr;
                self.verts.clear();
                self.strip_odd = false;
            }
            0x50 => {
                self.wbuffer = p.first().copied().unwrap_or(0) & 2 != 0;
                self.swap_pending = true;
            }
            0x60 => {
                let w = p.first().copied().unwrap_or(0);
                self.viewport = (w & 0xFF, (w >> 8) & 0xFF, (w >> 16) & 0xFF, (w >> 24) & 0xFF);
            }
            0x70 => self.exec_box_test(p),
            0x71 => {
                let w0 = p.first().copied().unwrap_or(0);
                let w1 = p.get(1).copied().unwrap_or(0);
                let v = self.transform_clip(fx16(w0 as u16), fx16((w0 >> 16) as u16), fx16(w1 as u16));
                self.pos_result = v.map(fx32_raw);
            }
            0x72 => {
                let w = p.first().copied().unwrap_or(0);
                let r = self.vec_dir([s10n(w, 0), s10n(w, 10), s10n(w, 20)]);
                self.vec_result = [
                    ((r[0] * 4096.0).round().clamp(-4096.0, 4095.0) as i16) as u16,
                    ((r[1] * 4096.0).round().clamp(-4096.0, 4095.0) as i16) as u16,
                    ((r[2] * 4096.0).round().clamp(-4096.0, 4095.0) as i16) as u16,
                ];
            }
            _ => {}
        }
    }

    pub fn clipmtx_word(&self, i: usize) -> u32 {
        let (r, c) = (i / 4, i % 4);
        fx32_raw(
            self.pos[r][0] * self.proj[0][c]
                + self.pos[r][1] * self.proj[1][c]
                + self.pos[r][2] * self.proj[2][c]
                + self.pos[r][3] * self.proj[3][c],
        )
    }

    pub fn vecmtx_word(&self, i: usize) -> u32 {
        fx32_raw(self.vec[i / 3][i % 3])
    }

    fn vertex(&mut self, x: f32, y: f32, z: f32) {
        self.last_vtx = [x, y, z];
        // Texgen mode 3: vertex source.
        if (self.teximage >> 30) & 3 == 3 && !self.texgen_off {
            let m = &self.tex_mtx;
            self.cur_uv = [
                x * m[0][0] + y * m[1][0] + z * m[2][0] + m[3][0] * (1.0 / 16.0),
                x * m[0][1] + y * m[1][1] + z * m[2][1] + m[3][1] * (1.0 / 16.0),
            ];
        }
        let out = self.transform_clip(x, y, z);
        self.verts.push((out, self.color, self.cur_uv));
        let n = self.verts.len();
        match self.prim {
            0 if n == 3 => {
                self.emit([0, 1, 2]);
                self.verts.clear();
            }
            1 if n == 4 => {
                self.emit([0, 1, 2]);
                self.emit([0, 2, 3]);
                self.verts.clear();
            }
            2 if n >= 3 => {
                if self.strip_odd {
                    self.emit([n - 2, n - 3, n - 1]);
                } else {
                    self.emit([n - 3, n - 2, n - 1]);
                }
                self.strip_odd = !self.strip_odd;
                if n > 128 {
                    self.verts.drain(..n - 2);
                }
            }
            3 if n >= 4 && n % 2 == 0 => {
                self.emit([n - 4, n - 3, n - 1]);
                self.emit([n - 4, n - 1, n - 2]);
                if n > 128 {
                    self.verts.drain(..n - 2);
                }
            }
            _ => {}
        }
    }

    fn emit(&mut self, idx: [usize; 3]) {
        if self.tris.len() >= TRI_CAP {
            self.tris_dropped += 1;
            return;
        }
        let cull = (self.poly_attr_active >> 6) & 3;
        if !self.cull_off && cull == 0 {
            self.last_culled += 1;
            return;
        }
        let [pa, pb, pc] = idx.map(|i| self.verts[i].0);
        // 6-bit linear half-space frustum reject (guaranteed invisible after clipping).
        let outcode = |p: [f32; 4]| -> u8 {
            let mut m = 0u8;
            if p[0] < -p[3] { m |= 1 << 0; }
            if p[0] > p[3] { m |= 1 << 1; }
            if p[1] < -p[3] { m |= 1 << 2; }
            if p[1] > p[3] { m |= 1 << 3; }
            if p[2] < -p[3] { m |= 1 << 4; }
            if p[3] < W_NEAR { m |= 1 << 5; }
            m
        };
        if (outcode(pa) & outcode(pb) & outcode(pc)) != 0 {
            self.last_culled += 1;
            return;
        }
        if !self.cull_off && cull != 3 {
            let e1 = [pb[0] - pa[0], pb[1] - pa[1], pb[3] - pa[3]];
            let e2 = [pc[0] - pa[0], pc[1] - pa[1], pc[3] - pa[3]];
            let n = [
                e1[1] * e2[2] - e1[2] * e2[1],
                e1[2] * e2[0] - e1[0] * e2[2],
                e1[0] * e2[1] - e1[1] * e2[0],
            ];
            let front = pa[0] * n[0] + pa[1] * n[1] + pa[3] * n[2] > 0.0;
            let draw = if cull == 1 { !front } else { front };
            if !draw {
                self.last_culled += 1;
                return;
            }
        }
        let [a, b, c] = idx.map(|i| &self.verts[i]);
        let raw_alpha = ((self.poly_attr_active >> 16) & 0x1F) as u16;
        self.tris.push(Tri {
            v: [a.0, b.0, c.0],
            col: [a.1, b.1, c.1],
            uv: [a.2, b.2, c.2],
            tex: self.teximage,
            pal: self.pltt_base,
            alpha: if raw_alpha == 0 { 31 } else { raw_alpha },
            raw_alpha,
            poly_id: ((self.poly_attr_active >> 24) & 0x3F) as u8,
            attr: self.poly_attr_active,
        });
    }

    pub fn viewport(&self) -> (u32, u32, u32, u32) {
        self.viewport
    }

    pub fn swap_buffers(&mut self, vram: &VramManager, raster: bool) {
        self.swap_pending = false;
        self.swap_count += 1;
        self.max_tris_per_frame = self.max_tris_per_frame.max(self.tris.len());
        let mut tris = std::mem::take(&mut self.tris_pool);
        tris.clear();
        std::mem::swap(&mut self.tris, &mut tris);
        self.last_frame_tris = tris.len();
        let state = RasterState {
            viewport: self.viewport,
            clear: self.clear_px,
            clear_alpha: self.clear_alpha,
            wbuffer: self.wbuffer,
        };
        if let Some(old) = self.back_job.take() {
            self.snap_pool = Some(old.tex_snap);
            if self.tris_pool.capacity() < old.tris.capacity() {
                self.tris_pool = old.tris;
                self.tris_pool.clear();
            }
        }
        if raster {
            let view = TextureView::new(vram);
            let meta = TexSourceMeta::from_vram(vram);
            self.rasterize(&tris, &view, &meta, state, false);
            self.tris_pool = tris;
        } else {
            let mut tex_snap = self.snap_pool.take().unwrap_or_default();
            tex_snap.capture(vram);
            self.back_job = Some(RasterJob { tris, tex_snap, state });
        }
        self.fb_ready = true;
    }

    pub fn prepare_front(&mut self) {
        if let Some(job) = self.front_job.take() {
            let before = self.prof_raster_ns;
            let view = job.tex_snap.view();
            let meta = TexSourceMeta::from_snapshot(&job.tex_snap);
            self.rasterize(&job.tris, &view, &meta, job.state, true);
            self.prof_deferred_ns =
                self.prof_deferred_ns.wrapping_add(self.prof_raster_ns.wrapping_sub(before));
            self.snap_pool = Some(job.tex_snap);
            if self.tris_pool.capacity() < job.tris.capacity() {
                self.tris_pool = job.tris;
                self.tris_pool.clear();
            }
        }
    }

    fn rasterize(
        &mut self,
        tris: &[Tri],
        vram: &TextureView<'_>,
        meta: &TexSourceMeta<'_>,
        state: RasterState,
        front: bool,
    ) {
        let prof_t0 = std::time::Instant::now();
        let (x1, y1, x2, y2) = state.viewport;
        let vw = (x2.wrapping_sub(x1) & 0xFF) as f32 + 1.0;
        let vh = (y2.wrapping_sub(y1) & 0xFF) as f32 + 1.0;
        let clear = state.clear;
        let clear_alpha = state.clear_alpha;
        let wbuf = state.wbuffer;
        let no_ztest = self.no_ztest;
        let zeropx_log = self.zeropx_log;
        let debug_mode = no_ztest || zeropx_log;

        // Partition BEFORE clears so `trans_id` clear is skipped when no translucent polys exist.
        self.opaque_order.clear();
        self.trans_order.clear();
        for (i, t) in tris.iter().enumerate() {
            let mode = (t.attr >> 4) & 3;
            if mode == 3 {
                continue; // shadow volume pass skipped (no stencil buffer)
            }
            let fmt = (t.tex >> 26) & 7;
            if fmt == 1 || fmt == 6 || t.alpha < 31 {
                let avg_y = (t.v[0][1] + t.v[1][1] + t.v[2][1]) * (1.0 / 3.0);
                self.trans_order.push((-avg_y, i));
            } else {
                self.opaque_order.push(i);
            }
        }
        if self.trans_order.len() > 1 {
            self.trans_order.sort_by(|a, b| a.0.total_cmp(&b.0));
        }
        let has_trans = !self.trans_order.is_empty();

        self.tex_cache.sync_source(meta);
        self.zbuf_is_inv_w = wbuf;

        let (fb, fb_alpha) = if front {
            (&mut self.fb, &mut self.fb_alpha)
        } else {
            (&mut self.fb_back, &mut self.fb_back_alpha)
        };
        fb.fill(clear);
        fb_alpha.fill(if clear & 0x8000 != 0 { clear_alpha } else { 0 });
        self.zbuf.fill(if wbuf { 0.0 } else { f32::INFINITY });
        if has_trans {
            self.trans_id.fill(NO_TRANS_ID);
        }

        let zbuf = &mut self.zbuf;
        let trans_id = &mut self.trans_id;
        let opaque_order = &self.opaque_order;
        let trans_order = &self.trans_order;
        let tex_cache = &mut self.tex_cache;

        let total_draws = opaque_order.len() + trans_order.len();
        let mut poly_a_buf = [ClipV { pos: [0.0; 4], col: [0.0; 3], uv: [0.0; 2] }; 8];
        let mut poly_b_buf = [ClipV { pos: [0.0; 4], col: [0.0; 3], uv: [0.0; 2] }; 8];

        for draw_idx in 0..total_draws {
            let is_trans_pass = draw_idx >= opaque_order.len();
            let ti = if !is_trans_pass {
                opaque_order[draw_idx]
            } else {
                trans_order[draw_idx - opaque_order.len()].1
            };
            let t = &tris[ti];
            let fmt = (t.tex >> 26) & 7;
            let textured = fmt != 0;
            let poly_mode = (t.attr >> 4) & 3;
            let trans_depth_write = t.attr & (1 << 11) != 0;
            let wireframe = t.raw_alpha == 0;
            let poly_a = t.alpha as f32;

            // Fast path: skip clipping when all 3 vertices sit inside near plane.
            let need_w_clip = t.v[0][3] < W_NEAR || t.v[1][3] < W_NEAR || t.v[2][3] < W_NEAR;
            let need_z_clip = (t.v[0][2] < -t.v[0][3]
                || t.v[1][2] < -t.v[1][3]
                || t.v[2][2] < -t.v[2][3])
                && (t.v[0][2] != t.v[0][3] || t.v[1][2] != t.v[1][3] || t.v[2][2] != t.v[2][3]);

            let base = [0usize, 1, 2].map(|i| ClipV {
                pos: t.v[i],
                col: rgb5(t.col[i]),
                uv: t.uv[i],
            });
            let (poly, poly_len): (&[ClipV], usize) = if !need_w_clip && !need_z_clip {
                (&base, 3)
            } else {
                let mut n = clip_poly(&base, &mut poly_a_buf, |cv| cv.pos[3] - W_NEAR);
                if need_z_clip && n >= 3 {
                    n = clip_poly(&poly_a_buf[..n], &mut poly_b_buf, |cv| cv.pos[2] + cv.pos[3]);
                    (&poly_b_buf[..n], n)
                } else {
                    (&poly_a_buf[..n], n)
                }
            };
            if poly_len < 3 {
                continue;
            }

            let mut tex_resolved = false;
            let mut tex_spec = TexSpec::from_params(0, 0);
            let mut cached_tex: Option<&[u32]> = None;

            for fan in 1..poly_len - 1 {
                let sub = [poly[0], poly[fan], poly[fan + 1]];
                let mut s = [[0.0f32; 4]; 3];
                for i in 0..3 {
                    let v = &sub[i];
                    let inv_w = 1.0 / v.pos[3];
                    s[i] = [
                        x1 as f32 + (v.pos[0] * inv_w + 1.0) * 0.5 * vw,
                        y1 as f32 + (1.0 - v.pos[1] * inv_w) * 0.5 * vh,
                        v.pos[2] * inv_w,
                        inv_w,
                    ];
                }
                let area = (s[1][0] - s[0][0]) * (s[2][1] - s[0][1])
                    - (s[2][0] - s[0][0]) * (s[1][1] - s[0][1]);
                if area.abs() < 1e-6 {
                    continue;
                }
                let min_x = s[0][0].min(s[1][0]).min(s[2][0]).max(0.0) as usize;
                let max_x = s[0][0].max(s[1][0]).max(s[2][0]).min(255.0) as usize;
                let min_y = s[0][1].min(s[1][1]).min(s[2][1]).max(0.0) as usize;
                let max_y = s[0][1].max(s[1][1]).max(s[2][1]).min(191.0) as usize;
                if min_x > max_x || min_y > max_y {
                    continue;
                }

                // Resolve texture spec & cache entry lazily only after frustum/bbox survival.
                if textured && !tex_resolved {
                    tex_spec = TexSpec::from_params(t.tex, t.pal);
                    cached_tex = tex_cache.get_or_decode(vram, &tex_spec, t.tex, t.pal);
                    tex_resolved = true;
                }

                let inv_area = 1.0 / area;
                let fx0 = min_x as f32 + 0.5;
                let fy0 = min_y as f32 + 0.5;
                let db0_dx = (s[1][1] - s[2][1]) * inv_area;
                let db0_dy = (s[2][0] - s[1][0]) * inv_area;
                let db1_dx = (s[2][1] - s[0][1]) * inv_area;
                let db1_dy = (s[0][0] - s[2][0]) * inv_area;
                let db2_dx = (s[0][1] - s[1][1]) * inv_area;
                let db2_dy = (s[1][0] - s[0][0]) * inv_area;

                let inv_db_dx = [
                    if db0_dx.abs() > 1e-12 { 1.0 / db0_dx } else { 0.0 },
                    if db1_dx.abs() > 1e-12 { 1.0 / db1_dx } else { 0.0 },
                    if db2_dx.abs() > 1e-12 { 1.0 / db2_dx } else { 0.0 },
                ];

                let mut b0_row = ((s[2][0] - s[1][0]) * (fy0 - s[1][1])
                    - (fx0 - s[1][0]) * (s[2][1] - s[1][1]))
                    * inv_area;
                let mut b1_row = ((s[0][0] - s[2][0]) * (fy0 - s[2][1])
                    - (fx0 - s[2][0]) * (s[0][1] - s[2][1]))
                    * inv_area;
                let mut b2_row = ((s[1][0] - s[0][0]) * (fy0 - s[0][1])
                    - (fx0 - s[0][0]) * (s[1][1] - s[0][1]))
                    * inv_area;

                let cols = [sub[0].col, sub[1].col, sub[2].col];
                let flat_col = cols[0] == cols[1] && cols[1] == cols[2];
                let flat_rgb = (
                    quant5(cols[0][0]) as u32,
                    quant5(cols[0][1]) as u32,
                    quant5(cols[0][2]) as u32,
                );
                let flat_packed = pack_rgb5(flat_rgb.0, flat_rgb.1, flat_rgb.2);
                let flat_white = flat_col && flat_packed == 0xFFFF;
                let affine_uv = (s[0][3] - s[1][3]).abs() <= 1e-6
                    && (s[0][3] - s[2][3]).abs() <= 1e-6;

                let z_src = if wbuf {
                    [s[0][3], s[1][3], s[2][3]]
                } else {
                    [s[0][2], s[1][2], s[2][2]]
                };
                let (mut z_row, dz_dx, dz_dy) =
                    plane_init(b0_row, b1_row, b2_row, db0_dx, db1_dx, db2_dx, db0_dy, db1_dy, db2_dy, z_src);
                let (mut iw_row, diw_dx, diw_dy) = plane_init(
                    b0_row, b1_row, b2_row, db0_dx, db1_dx, db2_dx, db0_dy, db1_dy, db2_dy,
                    [s[0][3], s[1][3], s[2][3]],
                );
                let (mut r_row, dr_dx, dr_dy) = plane_init(
                    b0_row, b1_row, b2_row, db0_dx, db1_dx, db2_dx, db0_dy, db1_dy, db2_dy,
                    [cols[0][0], cols[1][0], cols[2][0]],
                );
                let (mut g_row, dg_dx, dg_dy) = plane_init(
                    b0_row, b1_row, b2_row, db0_dx, db1_dx, db2_dx, db0_dy, db1_dy, db2_dy,
                    [cols[0][1], cols[1][1], cols[2][1]],
                );
                let (mut b_row, db_dx, db_dy) = plane_init(
                    b0_row, b1_row, b2_row, db0_dx, db1_dx, db2_dx, db0_dy, db1_dy, db2_dy,
                    [cols[0][2], cols[1][2], cols[2][2]],
                );

                let (u_src, v_src) = if affine_uv {
                    (
                        [sub[0].uv[0], sub[1].uv[0], sub[2].uv[0]],
                        [sub[0].uv[1], sub[1].uv[1], sub[2].uv[1]],
                    )
                } else {
                    (
                        [sub[0].uv[0] * s[0][3], sub[1].uv[0] * s[1][3], sub[2].uv[0] * s[2][3]],
                        [sub[0].uv[1] * s[0][3], sub[1].uv[1] * s[1][3], sub[2].uv[1] * s[2][3]],
                    )
                };
                let (mut uw_row, duw_dx, duw_dy) = plane_init(
                    b0_row, b1_row, b2_row, db0_dx, db1_dx, db2_dx, db0_dy, db1_dy, db2_dy, u_src,
                );
                let (mut vw_row, dvw_dx, dvw_dy) = plane_init(
                    b0_row, b1_row, b2_row, db0_dx, db1_dx, db2_dx, db0_dy, db1_dy, db2_dy, v_src,
                );

                let min_xi = min_x as i32;
                let max_xi = max_x as i32;
                let mut pal_lut = [u16::MAX; 256];
                let mut blk_cache = CompressedBlockCache::default();
                let mut wrote_px = false;
                let (mut covered, mut zfail, mut clear_texel) = (0u32, 0u32, 0u32);
                let edge_band = if wireframe {
                    1.0 / area.abs().sqrt().max(1.0)
                } else {
                    0.0
                };
                let step = SpanStep {
                    dz_dx, diw_dx, dr_dx, dg_dx, db_dx, duw_dx, dvw_dx,
                    flat_rgb,
                    poly_id: t.poly_id,
                    poly_a,
                    clear,
                    trans_depth_write,
                    decal: poly_mode == 1,
                };
                let fast_opaque = !is_trans_pass && !wireframe && !debug_mode;

                for py in min_y..=max_y {
                    let mut lo = min_xi;
                    let mut hi = max_xi;
                    let inside = clip_edge_span(&mut lo, &mut hi, min_xi, b0_row, db0_dx, inv_db_dx[0])
                        && clip_edge_span(&mut lo, &mut hi, min_xi, b1_row, db1_dx, inv_db_dx[1])
                        && clip_edge_span(&mut lo, &mut hi, min_xi, b2_row, db2_dx, inv_db_dx[2]);
                    if inside {
                        let lx = lo as usize;
                        let rx = hi as usize;
                        let row_off = py * 256;
                        let dx = (lo - min_xi) as f32;
                        let fb_row = &mut fb[row_off + lx..=row_off + rx];
                        let a_row = &mut fb_alpha[row_off + lx..=row_off + rx];
                        let z_row_slice = &mut zbuf[row_off + lx..=row_off + rx];
                        let cur = SpanStart {
                            z: z_row + dz_dx * dx,
                            iw: iw_row + diw_dx * dx,
                            r: r_row + dr_dx * dx,
                            g: g_row + dg_dx * dx,
                            b: b_row + db_dx * dx,
                            uw: uw_row + duw_dx * dx,
                            vw: vw_row + dvw_dx * dx,
                        };
                        if fast_opaque {
                            if !textured {
                                if flat_col {
                                    if wbuf {
                                        draw_span_opaque_solid::<true>(fb_row, a_row, z_row_slice, cur.z, dz_dx, flat_packed);
                                    } else {
                                        draw_span_opaque_solid::<false>(fb_row, a_row, z_row_slice, cur.z, dz_dx, flat_packed);
                                    }
                                } else if wbuf {
                                    draw_span_opaque_gouraud::<true>(fb_row, a_row, z_row_slice, cur, &step);
                                } else {
                                    draw_span_opaque_gouraud::<false>(fb_row, a_row, z_row_slice, cur, &step);
                                }
                            } else if let Some(texels) = cached_tex {
                                if flat_white {
                                    match (wbuf, affine_uv) {
                                        (false, false) => draw_span_tex_white::<false, false>(fb_row, a_row, z_row_slice, cur, &step, &tex_spec, texels),
                                        (false, true) => draw_span_tex_white::<false, true>(fb_row, a_row, z_row_slice, cur, &step, &tex_spec, texels),
                                        (true, false) => draw_span_tex_white::<true, false>(fb_row, a_row, z_row_slice, cur, &step, &tex_spec, texels),
                                        (true, true) => draw_span_tex_white::<true, true>(fb_row, a_row, z_row_slice, cur, &step, &tex_spec, texels),
                                    }
                                } else if poly_mode == 1 {
                                    if wbuf {
                                        draw_span_tex_decal::<true>(fb_row, a_row, z_row_slice, cur, &step, &tex_spec, texels, affine_uv, flat_col);
                                    } else {
                                        draw_span_tex_decal::<false>(fb_row, a_row, z_row_slice, cur, &step, &tex_spec, texels, affine_uv, flat_col);
                                    }
                                } else if wbuf {
                                    draw_span_tex_mod::<true>(fb_row, a_row, z_row_slice, cur, &step, &tex_spec, texels, affine_uv, flat_col);
                                } else {
                                    draw_span_tex_mod::<false>(fb_row, a_row, z_row_slice, cur, &step, &tex_spec, texels, affine_uv, flat_col);
                                }
                            } else {
                                draw_span_tex_uncached(fb_row, a_row, z_row_slice, cur, &step, &tex_spec, vram, wbuf, affine_uv, flat_col, &mut pal_lut, &mut blk_cache);
                            }
                        } else if !wireframe && !debug_mode {
                            let tid_row = &mut trans_id[row_off + lx..=row_off + rx];
                            draw_span_trans(fb_row, a_row, z_row_slice, tid_row, cur, &step, textured.then_some(&tex_spec), cached_tex, vram, wbuf, affine_uv, &mut pal_lut, &mut blk_cache);
                        } else {
                            let tid_row = if has_trans {
                                Some(&mut trans_id[row_off + lx..=row_off + rx])
                            } else {
                                None
                            };
                            let b0_s = b0_row + db0_dx * dx;
                            let b1_s = b1_row + db1_dx * dx;
                            let b2_s = b2_row + db2_dx * dx;
                            draw_span_general(
                                fb_row, a_row, z_row_slice, tid_row, cur, &step,
                                (b0_s, b1_s, b2_s, db0_dx, db1_dx, db2_dx),
                                wireframe, edge_band, no_ztest, wbuf, affine_uv,
                                textured.then_some(&tex_spec), cached_tex, vram,
                                &mut pal_lut, &mut blk_cache,
                                &mut wrote_px, &mut covered, &mut zfail, &mut clear_texel,
                            );
                        }
                    }

                    b0_row += db0_dy;
                    b1_row += db1_dy;
                    b2_row += db2_dy;
                    z_row += dz_dy;
                    iw_row += diw_dy;
                    r_row += dr_dy;
                    g_row += dg_dy;
                    b_row += db_dy;
                    uw_row += duw_dy;
                    vw_row += dvw_dy;
                }
                if !wrote_px && textured && zeropx_log {
                    eprintln!(
                        "    ZEROPX tri={ti} fmt={} addr={:#07x} covered={covered} zfail={zfail} clear={clear_texel}",
                        tex_spec.fmt, tex_spec.base
                    );
                }
            }
        }
        self.prof_raster_ns = self.prof_raster_ns.wrapping_add(prof_t0.elapsed().as_nanos() as u64);
    }

    pub fn present(&mut self) {
        if self.fb_ready {
            std::mem::swap(&mut self.fb, &mut self.fb_back);
            std::mem::swap(&mut self.fb_alpha, &mut self.fb_back_alpha);
            self.front_job = self.back_job.take();
            self.fb_ready = false;
        }
    }
}

#[derive(Clone, Copy)]
struct SpanStep {
    dz_dx: f32,
    diw_dx: f32,
    dr_dx: f32,
    dg_dx: f32,
    db_dx: f32,
    duw_dx: f32,
    dvw_dx: f32,
    flat_rgb: (u32, u32, u32),
    poly_id: u8,
    poly_a: f32,
    clear: u16,
    trans_depth_write: bool,
    decal: bool,
}

#[derive(Clone, Copy)]
struct SpanStart {
    z: f32,
    iw: f32,
    r: f32,
    g: f32,
    b: f32,
    uw: f32,
    vw: f32,
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn plane_init(
    b0: f32,
    b1: f32,
    b2: f32,
    db0_dx: f32,
    db1_dx: f32,
    db2_dx: f32,
    db0_dy: f32,
    db1_dy: f32,
    db2_dy: f32,
    v: [f32; 3],
) -> (f32, f32, f32) {
    (
        b0 * v[0] + b1 * v[1] + b2 * v[2],
        db0_dx * v[0] + db1_dx * v[1] + db2_dx * v[2],
        db0_dy * v[0] + db1_dy * v[1] + db2_dy * v[2],
    )
}

#[inline(always)]
fn clip_edge_span(
    lo: &mut i32,
    hi: &mut i32,
    min_x: i32,
    b_row: f32,
    db_dx: f32,
    inv_db_dx: f32,
) -> bool {
    if db_dx > 1e-12 {
        if b_row + db_dx * ((*hi - min_x) as f32) < -EDGE_EPS {
            return false;
        }
        let max_dx = (*hi - min_x) as f32;
        let t = (-EDGE_EPS - b_row) * inv_db_dx;
        if t.is_finite() {
            let est = min_x + t.floor().clamp(0.0, max_dx) as i32;
            if est > *lo {
                *lo = est;
            }
        }
        while *lo <= *hi && b_row + db_dx * ((*lo - min_x) as f32) < -EDGE_EPS {
            *lo += 1;
        }
        *lo <= *hi
    } else if db_dx < -1e-12 {
        if b_row + db_dx * ((*lo - min_x) as f32) < -EDGE_EPS {
            return false;
        }
        let max_dx = (*hi - min_x) as f32;
        let t = (-EDGE_EPS - b_row) * inv_db_dx;
        if t.is_finite() {
            let est = min_x + t.ceil().clamp(0.0, max_dx) as i32;
            if est < *hi {
                *hi = est;
            }
        }
        while *hi >= *lo && b_row + db_dx * ((*hi - min_x) as f32) < -EDGE_EPS {
            *hi -= 1;
        }
        *lo <= *hi
    } else {
        b_row + db_dx * ((*lo - min_x) as f32) >= -EDGE_EPS
            || b_row + db_dx * ((*hi - min_x) as f32) >= -EDGE_EPS
    }
}

#[inline(always)]
fn depth_pass<const WBUF: bool>(z: f32, dst_z: f32) -> bool {
    if WBUF { z > dst_z } else { z < dst_z }
}

#[inline(always)]
fn quant5_u32(v: f32) -> u32 {
    v.round().clamp(0.0, 31.0) as u32
}

#[inline(always)]
fn sample_cached(spec: &TexSpec, texels: &[u32], u: f32, v: f32) -> u32 {
    let (tx, ty) = spec.wrap_xy(u.floor() as i32, v.floor() as i32);
    texels[((ty << spec.w_shift) | tx) as usize]
}

/// Auto-vectorizable opaque flat-color untextured span kernel.
fn draw_span_opaque_solid<const WBUF: bool>(
    fb_row: &mut [u16],
    a_row: &mut [u8],
    z_row: &mut [f32],
    mut z: f32,
    dz_dx: f32,
    color: u16,
) {
    let mut z_chunks = z_row.chunks_exact_mut(4);
    let mut fb_chunks = fb_row.chunks_exact_mut(4);
    let mut a_chunks = a_row.chunks_exact_mut(4);
    for ((zc, fc), ac) in (&mut z_chunks).zip(&mut fb_chunks).zip(&mut a_chunks) {
        for i in 0..4 {
            let zi = z + dz_dx * (i as f32);
            if depth_pass::<WBUF>(zi, zc[i]) {
                zc[i] = zi;
                fc[i] = color;
                ac[i] = 31;
            }
        }
        z += dz_dx * 4.0;
    }
    for ((zp, fp), ap) in z_chunks
        .into_remainder()
        .iter_mut()
        .zip(fb_chunks.into_remainder().iter_mut())
        .zip(a_chunks.into_remainder().iter_mut())
    {
        if depth_pass::<WBUF>(z, *zp) {
            *zp = z;
            *fp = color;
            *ap = 31;
        }
        z += dz_dx;
    }
}

fn draw_span_opaque_gouraud<const WBUF: bool>(
    fb_row: &mut [u16],
    a_row: &mut [u8],
    z_row: &mut [f32],
    mut cur: SpanStart,
    step: &SpanStep,
) {
    let mut r_fp = (cur.r * 65536.0) as i64;
    let mut g_fp = (cur.g * 65536.0) as i64;
    let mut b_fp = (cur.b * 65536.0) as i64;
    let dr_fp = (step.dr_dx * 65536.0).round() as i64;
    let dg_fp = (step.dg_dx * 65536.0).round() as i64;
    let db_fp = (step.db_dx * 65536.0).round() as i64;

    for i in 0..fb_row.len() {
        if depth_pass::<WBUF>(cur.z, z_row[i]) {
            z_row[i] = cur.z;
            let r = ((r_fp + 0x8000) >> 16).clamp(0, 31) as u32;
            let g = ((g_fp + 0x8000) >> 16).clamp(0, 31) as u32;
            let b = ((b_fp + 0x8000) >> 16).clamp(0, 31) as u32;
            fb_row[i] = pack_rgb5(r, g, b);
            a_row[i] = 31;
        }
        cur.z += step.dz_dx;
        r_fp += dr_fp;
        g_fp += dg_fp;
        b_fp += db_fp;
    }
}

/// Fast path for opaque flat-white (0x7FFF) cached textured triangles (identity modulate).
fn draw_span_tex_white<const WBUF: bool, const AFFINE: bool>(
    fb_row: &mut [u16],
    a_row: &mut [u8],
    z_row: &mut [f32],
    mut cur: SpanStart,
    step: &SpanStep,
    spec: &TexSpec,
    texels: &[u32],
) {
    for i in 0..fb_row.len() {
        if depth_pass::<WBUF>(cur.z, z_row[i]) {
            let (u, v) = if AFFINE {
                (cur.uw, cur.vw)
            } else {
                let inv_iw = 1.0 / cur.iw;
                (cur.uw * inv_iw, cur.vw * inv_iw)
            };
            let packed = sample_cached(spec, texels, u, v);
            if packed != 0 {
                z_row[i] = cur.z;
                fb_row[i] = unpack_texel_color(packed) | 0x8000;
                a_row[i] = 31;
            }
        }
        cur.z += step.dz_dx;
        cur.iw += step.diw_dx;
        cur.uw += step.duw_dx;
        cur.vw += step.dvw_dx;
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_span_tex_mod<const WBUF: bool>(
    fb_row: &mut [u16],
    a_row: &mut [u8],
    z_row: &mut [f32],
    mut cur: SpanStart,
    step: &SpanStep,
    spec: &TexSpec,
    texels: &[u32],
    affine: bool,
    flat_col: bool,
) {
    let mut r_fp = (cur.r * 65536.0) as i64;
    let mut g_fp = (cur.g * 65536.0) as i64;
    let mut b_fp = (cur.b * 65536.0) as i64;
    let dr_fp = (step.dr_dx * 65536.0).round() as i64;
    let dg_fp = (step.dg_dx * 65536.0).round() as i64;
    let db_fp = (step.db_dx * 65536.0).round() as i64;
    let (fr, fg, fb_c) = step.flat_rgb;

    for i in 0..fb_row.len() {
        if depth_pass::<WBUF>(cur.z, z_row[i]) {
            let (u, v) = if affine {
                (cur.uw, cur.vw)
            } else {
                let inv_iw = 1.0 / cur.iw;
                (cur.uw * inv_iw, cur.vw * inv_iw)
            };
            let packed = sample_cached(spec, texels, u, v);
            if packed != 0 {
                let tc = unpack_texel_color(packed) as u32;
                let (vr, vg, vb) = if flat_col {
                    (fr, fg, fb_c)
                } else {
                    (
                        ((r_fp + 0x8000) >> 16).clamp(0, 31) as u32,
                        ((g_fp + 0x8000) >> 16).clamp(0, 31) as u32,
                        ((b_fp + 0x8000) >> 16).clamp(0, 31) as u32,
                    )
                };
                z_row[i] = cur.z;
                fb_row[i] = pack_rgb5(
                    mod5(tc & 0x1F, vr),
                    mod5((tc >> 5) & 0x1F, vg),
                    mod5((tc >> 10) & 0x1F, vb),
                );
                a_row[i] = 31;
            }
        }
        cur.z += step.dz_dx;
        cur.iw += step.diw_dx;
        cur.uw += step.duw_dx;
        cur.vw += step.dvw_dx;
        r_fp += dr_fp;
        g_fp += dg_fp;
        b_fp += db_fp;
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_span_tex_decal<const WBUF: bool>(
    fb_row: &mut [u16],
    a_row: &mut [u8],
    z_row: &mut [f32],
    mut cur: SpanStart,
    step: &SpanStep,
    spec: &TexSpec,
    texels: &[u32],
    affine: bool,
    flat_col: bool,
) {
    let (fr, fg, fb_c) = step.flat_rgb;
    for i in 0..fb_row.len() {
        if depth_pass::<WBUF>(cur.z, z_row[i]) {
            let (u, v) = if affine {
                (cur.uw, cur.vw)
            } else {
                let inv_iw = 1.0 / cur.iw;
                (cur.uw * inv_iw, cur.vw * inv_iw)
            };
            let packed = sample_cached(spec, texels, u, v);
            if packed != 0 {
                let tc = unpack_texel_color(packed) as u32;
                let ta = unpack_texel_alpha(packed);
                z_row[i] = cur.z;
                if ta < 31 {
                    let (vr, vg, vb) = if flat_col {
                        (fr, fg, fb_c)
                    } else {
                        (quant5_u32(cur.r), quant5_u32(cur.g), quant5_u32(cur.b))
                    };
                    let inv_ta = 31 - ta;
                    fb_row[i] = pack_rgb5(
                        ((tc & 0x1F) * ta + vr * inv_ta + 15) / 31,
                        (((tc >> 5) & 0x1F) * ta + vg * inv_ta + 15) / 31,
                        (((tc >> 10) & 0x1F) * ta + vb * inv_ta + 15) / 31,
                    );
                } else {
                    fb_row[i] = (tc as u16) | 0x8000;
                }
                a_row[i] = 31;
            }
        }
        cur.z += step.dz_dx;
        cur.iw += step.diw_dx;
        cur.uw += step.duw_dx;
        cur.vw += step.dvw_dx;
        cur.r += step.dr_dx;
        cur.g += step.dg_dx;
        cur.b += step.db_dx;
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_span_tex_uncached(
    fb_row: &mut [u16],
    a_row: &mut [u8],
    z_row: &mut [f32],
    mut cur: SpanStart,
    step: &SpanStep,
    spec: &TexSpec,
    vram: &TextureView<'_>,
    wbuf: bool,
    affine: bool,
    flat_col: bool,
    pal_lut: &mut [u16; 256],
    blk_cache: &mut CompressedBlockCache,
) {
    let (fr, fg, fb_c) = step.flat_rgb;
    for i in 0..fb_row.len() {
        let pass = if wbuf { cur.z > z_row[i] } else { cur.z < z_row[i] };
        if pass {
            let (u, v) = if affine {
                (cur.uw, cur.vw)
            } else {
                let inv_iw = 1.0 / cur.iw;
                (cur.uw * inv_iw, cur.vw * inv_iw)
            };
            let packed = spec.fetch_packed_uncached(vram, u.floor() as i32, v.floor() as i32, pal_lut, blk_cache);
            if packed != 0 {
                let tc = unpack_texel_color(packed) as u32;
                let ta = unpack_texel_alpha(packed);
                let (vr, vg, vb) = if flat_col {
                    (fr, fg, fb_c)
                } else {
                    (quant5_u32(cur.r), quant5_u32(cur.g), quant5_u32(cur.b))
                };
                z_row[i] = cur.z;
                fb_row[i] = if step.decal && ta < 31 {
                    let inv_ta = 31 - ta;
                    pack_rgb5(
                        ((tc & 0x1F) * ta + vr * inv_ta + 15) / 31,
                        (((tc >> 5) & 0x1F) * ta + vg * inv_ta + 15) / 31,
                        (((tc >> 10) & 0x1F) * ta + vb * inv_ta + 15) / 31,
                    )
                } else if step.decal {
                    (tc as u16) | 0x8000
                } else {
                    pack_rgb5(
                        mod5(tc & 0x1F, vr),
                        mod5((tc >> 5) & 0x1F, vg),
                        mod5((tc >> 10) & 0x1F, vb),
                    )
                };
                a_row[i] = 31;
            }
        }
        cur.z += step.dz_dx;
        cur.iw += step.diw_dx;
        cur.uw += step.duw_dx;
        cur.vw += step.dvw_dx;
        cur.r += step.dr_dx;
        cur.g += step.dg_dx;
        cur.b += step.db_dx;
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_span_trans(
    fb_row: &mut [u16],
    a_row: &mut [u8],
    z_row: &mut [f32],
    tid_row: &mut [u8],
    mut cur: SpanStart,
    step: &SpanStep,
    tex_spec: Option<&TexSpec>,
    cached_tex: Option<&[u32]>,
    vram: &TextureView<'_>,
    wbuf: bool,
    affine: bool,
    pal_lut: &mut [u16; 256],
    blk_cache: &mut CompressedBlockCache,
) {
    for i in 0..fb_row.len() {
        let pass = if wbuf { cur.z > z_row[i] } else { cur.z < z_row[i] };
        if pass {
            let mut r = cur.r;
            let mut g = cur.g;
            let mut b = cur.b;
            let mut alpha = step.poly_a;
            let mut skip = false;
            if let Some(spec) = tex_spec {
                let (u, v) = if affine {
                    (cur.uw, cur.vw)
                } else {
                    let inv_iw = 1.0 / cur.iw;
                    (cur.uw * inv_iw, cur.vw * inv_iw)
                };
                let packed = match cached_tex {
                    Some(texels) => sample_cached(spec, texels, u, v),
                    None => spec.fetch_packed_uncached(vram, u.floor() as i32, v.floor() as i32, pal_lut, blk_cache),
                };
                if packed == 0 {
                    skip = true;
                } else {
                    let tc = unpack_texel_color(packed);
                    let ta = unpack_texel_alpha(packed);
                    let tc5 = rgb5(tc);
                    if step.decal && ta < 31 {
                        let f = ta as f32 * INV_31;
                        r = tc5[0] * f + r * (1.0 - f);
                        g = tc5[1] * f + g * (1.0 - f);
                        b = tc5[2] * f + b * (1.0 - f);
                    } else if step.decal {
                        r = tc5[0];
                        g = tc5[1];
                        b = tc5[2];
                    } else {
                        r = tc5[0] * r * INV_31;
                        g = tc5[1] * g * INV_31;
                        b = tc5[2] * b * INV_31;
                        alpha = alpha * ta as f32 * INV_31;
                    }
                }
            }
            if !skip {
                if alpha >= 30.5 {
                    z_row[i] = cur.z;
                    fb_row[i] = quant5(r) | (quant5(g) << 5) | (quant5(b) << 10) | 0x8000;
                    a_row[i] = 31;
                } else if tid_row[i] != step.poly_id {
                    tid_row[i] = step.poly_id;
                    if step.trans_depth_write {
                        z_row[i] = cur.z;
                    }
                    let dst = if fb_row[i] & 0x8000 != 0 { fb_row[i] } else { step.clear };
                    let a_q = alpha.round().clamp(1.0, 31.0) as u8;
                    if dst & 0x8000 != 0 {
                        let f = alpha * INV_31;
                        let d = rgb5(dst & 0x7FFF);
                        r = r * f + d[0] * (1.0 - f);
                        g = g * f + d[1] * (1.0 - f);
                        b = b * f + d[2] * (1.0 - f);
                        a_row[i] = a_row[i].max(a_q);
                    } else {
                        a_row[i] = a_q;
                    }
                    fb_row[i] = quant5(r) | (quant5(g) << 5) | (quant5(b) << 10) | 0x8000;
                }
            }
        }
        cur.z += step.dz_dx;
        cur.iw += step.diw_dx;
        cur.uw += step.duw_dx;
        cur.vw += step.dvw_dx;
        cur.r += step.dr_dx;
        cur.g += step.dg_dx;
        cur.b += step.db_dx;
    }
}

/// Wireframe / `GX_NO_ZTEST` / `GX_ZEROPX` fallback span kernel.
#[allow(clippy::too_many_arguments)]
fn draw_span_general(
    fb_row: &mut [u16],
    a_row: &mut [u8],
    z_row: &mut [f32],
    mut tid_row: Option<&mut [u8]>,
    mut cur: SpanStart,
    step: &SpanStep,
    bary: (f32, f32, f32, f32, f32, f32),
    wireframe: bool,
    edge_band: f32,
    no_ztest: bool,
    wbuf: bool,
    affine: bool,
    tex_spec: Option<&TexSpec>,
    cached_tex: Option<&[u32]>,
    vram: &TextureView<'_>,
    pal_lut: &mut [u16; 256],
    blk_cache: &mut CompressedBlockCache,
    wrote_px: &mut bool,
    covered: &mut u32,
    zfail: &mut u32,
    clear_texel: &mut u32,
) {
    let (mut b0, mut b1, mut b2, db0_dx, db1_dx, db2_dx) = bary;
    for i in 0..fb_row.len() {
        let skip_interior = wireframe && b0 > edge_band && b1 > edge_band && b2 > edge_band;
        if !skip_interior {
            *covered += 1;
            let pass = no_ztest || if wbuf { cur.z > z_row[i] } else { cur.z < z_row[i] };
            if !pass {
                *zfail += 1;
            } else {
                let mut r = cur.r;
                let mut g = cur.g;
                let mut b = cur.b;
                let mut alpha = step.poly_a;
                let mut skip = false;
                if let Some(spec) = tex_spec {
                    let (u, v) = if affine {
                        (cur.uw, cur.vw)
                    } else {
                        let inv_iw = 1.0 / cur.iw;
                        (cur.uw * inv_iw, cur.vw * inv_iw)
                    };
                    let packed = match cached_tex {
                        Some(texels) => sample_cached(spec, texels, u, v),
                        None => spec.fetch_packed_uncached(vram, u.floor() as i32, v.floor() as i32, pal_lut, blk_cache),
                    };
                    if packed == 0 {
                        *clear_texel += 1;
                        skip = true;
                    } else {
                        let tc = unpack_texel_color(packed);
                        let ta = unpack_texel_alpha(packed);
                        let tc5 = rgb5(tc);
                        if step.decal && ta < 31 {
                            let f = ta as f32 * INV_31;
                            r = tc5[0] * f + r * (1.0 - f);
                            g = tc5[1] * f + g * (1.0 - f);
                            b = tc5[2] * f + b * (1.0 - f);
                        } else if step.decal {
                            r = tc5[0];
                            g = tc5[1];
                            b = tc5[2];
                        } else {
                            r = tc5[0] * r * INV_31;
                            g = tc5[1] * g * INV_31;
                            b = tc5[2] * b * INV_31;
                            alpha = alpha * ta as f32 * INV_31;
                        }
                    }
                }
                if !skip {
                    *wrote_px = true;
                    if alpha >= 30.5 {
                        z_row[i] = cur.z;
                        fb_row[i] = quant5(r) | (quant5(g) << 5) | (quant5(b) << 10) | 0x8000;
                        a_row[i] = 31;
                    } else if let Some(tid) = tid_row.as_deref_mut() {
                        if tid[i] != step.poly_id {
                            tid[i] = step.poly_id;
                            if step.trans_depth_write {
                                z_row[i] = cur.z;
                            }
                            let dst = if fb_row[i] & 0x8000 != 0 { fb_row[i] } else { step.clear };
                            let a_q = alpha.round().clamp(1.0, 31.0) as u8;
                            if dst & 0x8000 != 0 {
                                let f = alpha * INV_31;
                                let d = rgb5(dst & 0x7FFF);
                                r = r * f + d[0] * (1.0 - f);
                                g = g * f + d[1] * (1.0 - f);
                                b = b * f + d[2] * (1.0 - f);
                                a_row[i] = a_row[i].max(a_q);
                            } else {
                                a_row[i] = a_q;
                            }
                            fb_row[i] = quant5(r) | (quant5(g) << 5) | (quant5(b) << 10) | 0x8000;
                        }
                    }
                }
            }
        }
        cur.z += step.dz_dx;
        cur.iw += step.diw_dx;
        cur.uw += step.duw_dx;
        cur.vw += step.dvw_dx;
        cur.r += step.dr_dx;
        cur.g += step.dg_dx;
        cur.b += step.db_dx;
        b0 += db0_dx;
        b1 += db1_dx;
        b2 += db2_dx;
    }
}

/// Zero-allocation GX FIFO + direct-port command decoder.
pub struct GxDecoder {
    pub histo: [u32; 0x80],
    pub unknown_cmds: u32,
    pub tex_fmt_histo: [u32; 8],
    pub begin_histo: [u32; 4],
    pub engine: Gx3d,

    fifo_cmds: [u8; 4],
    fifo_cmd_needs: [u8; 4],
    fifo_head: u8,
    fifo_len: u8,
    fifo_params_left: u8,
    fifo_plen: u8,
    fifo_params: [u32; 32],

    port_cmd: u8,
    port_params_left: u8,
    port_plen: u8,
    port_params: [u32; 32],

    #[cfg(test)]
    pub trace: Vec<(u8, Vec<u32>)>,
    #[cfg(test)]
    pub trace_on: bool,
}

impl Default for GxDecoder {
    fn default() -> Self {
        Self {
            histo: [0; 0x80],
            unknown_cmds: 0,
            tex_fmt_histo: [0; 8],
            begin_histo: [0; 4],
            engine: Gx3d::default(),
            fifo_cmds: [0; 4],
            fifo_cmd_needs: [0; 4],
            fifo_head: 0,
            fifo_len: 0,
            fifo_params_left: 0,
            fifo_plen: 0,
            fifo_params: [0; 32],
            port_cmd: 0,
            port_params_left: 0,
            port_plen: 0,
            port_params: [0; 32],
            #[cfg(test)]
            trace: Vec::new(),
            #[cfg(test)]
            trace_on: false,
        }
    }
}

impl GxDecoder {
    pub fn new() -> Self {
        Self::default()
    }

    /// True when a `SWAP_BUFFERS` command is waiting to be flushed by the MMU.
    #[inline(always)]
    pub fn swap_pending(&self) -> bool {
        self.engine.swap_pending
    }

    pub fn total(&self) -> u64 {
        self.histo.iter().map(|&c| c as u64).sum()
    }

    #[inline(always)]
    fn commit_parts(
        histo: &mut [u32; 0x80],
        tex_fmt_histo: &mut [u32; 8],
        begin_histo: &mut [u32; 4],
        engine: &mut Gx3d,
        #[cfg(test)] trace: &mut Vec<(u8, Vec<u32>)>,
        #[cfg(test)] trace_on: bool,
        cmd: u8,
        params: &[u32],
    ) {
        let idx = (cmd & 0x7F) as usize;
        histo[idx] = histo[idx].wrapping_add(1);
        match cmd {
            0x2A => {
                let fmt = ((params.first().copied().unwrap_or(0) >> 26) & 7) as usize;
                tex_fmt_histo[fmt] = tex_fmt_histo[fmt].wrapping_add(1);
            }
            0x40 => {
                let prim = (params.first().copied().unwrap_or(0) & 3) as usize;
                begin_histo[prim] = begin_histo[prim].wrapping_add(1);
            }
            _ => {}
        }
        #[cfg(test)]
        if trace_on && trace.len() < TRACE_CAP {
            trace.push((cmd, params.to_vec()));
        }
        engine.exec(cmd, params);
    }

    #[inline]
    fn fifo_advance(&mut self) {
        while self.fifo_head < self.fifo_len {
            let head = self.fifo_head as usize;
            let cmd = self.fifo_cmds[head];
            let need = self.fifo_cmd_needs[head];
            if need == 0 {
                self.fifo_head += 1;
                Self::commit_parts(
                    &mut self.histo,
                    &mut self.tex_fmt_histo,
                    &mut self.begin_histo,
                    &mut self.engine,
                    #[cfg(test)] &mut self.trace,
                    #[cfg(test)] self.trace_on,
                    cmd,
                    &[],
                );
            } else {
                self.fifo_params_left = need;
                self.fifo_plen = 0;
                return;
            }
        }
        self.fifo_head = 0;
        self.fifo_len = 0;
        self.fifo_params_left = 0;
    }

    pub fn push_fifo_word(&mut self, val: u32) {
        if self.fifo_params_left > 0 {
            if (self.fifo_plen as usize) < 32 {
                self.fifo_params[self.fifo_plen as usize] = val;
                self.fifo_plen += 1;
            }
            self.fifo_params_left -= 1;
            if self.fifo_params_left == 0 {
                let cmd = self.fifo_cmds[self.fifo_head as usize];
                self.fifo_head += 1;
                let plen = self.fifo_plen as usize;
                self.fifo_plen = 0;
                Self::commit_parts(
                    &mut self.histo,
                    &mut self.tex_fmt_histo,
                    &mut self.begin_histo,
                    &mut self.engine,
                    #[cfg(test)] &mut self.trace,
                    #[cfg(test)] self.trace_on,
                    cmd,
                    &self.fifo_params[..plen],
                );
                self.fifo_advance();
            }
            return;
        }
        if val == 0 {
            Self::commit_parts(
                &mut self.histo,
                &mut self.tex_fmt_histo,
                &mut self.begin_histo,
                &mut self.engine,
                #[cfg(test)] &mut self.trace,
                #[cfg(test)] self.trace_on,
                0x00,
                &[],
            );
            return;
        }
        self.fifo_head = 0;
        self.fifo_len = 0;
        for i in 0..4 {
            let cmd = ((val >> (8 * i)) & 0xFF) as u8;
            if cmd == 0 {
                continue;
            }
            let need = PARAM_COUNT_LUT[cmd as usize];
            if need < 0 {
                self.unknown_cmds = self.unknown_cmds.wrapping_add(1);
                continue;
            }
            let len = self.fifo_len as usize;
            self.fifo_cmds[len] = cmd;
            self.fifo_cmd_needs[len] = need as u8;
            self.fifo_len += 1;
        }
        self.fifo_advance();
    }

    pub fn push_port_word(&mut self, cmd: u8, val: u32) {
        let need_i8 = PARAM_COUNT_LUT[cmd as usize];
        if need_i8 < 0 {
            self.unknown_cmds = self.unknown_cmds.wrapping_add(1);
            return;
        }
        let need = need_i8 as u8;
        if need == 0 {
            Self::commit_parts(
                &mut self.histo,
                &mut self.tex_fmt_histo,
                &mut self.begin_histo,
                &mut self.engine,
                #[cfg(test)] &mut self.trace,
                #[cfg(test)] self.trace_on,
                cmd,
                &[],
            );
            return;
        }
        if self.port_params_left > 0 && self.port_cmd == cmd {
            if (self.port_plen as usize) < 32 {
                self.port_params[self.port_plen as usize] = val;
                self.port_plen += 1;
            }
            self.port_params_left -= 1;
        } else {
            self.port_cmd = cmd;
            self.port_params[0] = val;
            self.port_plen = 1;
            self.port_params_left = need - 1;
        }
        if self.port_params_left == 0 {
            let plen = self.port_plen as usize;
            self.port_plen = 0;
            Self::commit_parts(
                &mut self.histo,
                &mut self.tex_fmt_histo,
                &mut self.begin_histo,
                &mut self.engine,
                #[cfg(test)] &mut self.trace,
                #[cfg(test)] self.trace_on,
                cmd,
                &self.port_params[..plen],
            );
        }
    }
}

impl Snap for Tri {
    fn snap(&mut self, v: &mut dyn Visitor) {
        self.v.snap(v);
        self.col.snap(v);
        self.uv.snap(v);
        self.tex.snap(v);
        self.pal.snap(v);
        self.alpha.snap(v);
        self.raw_alpha.snap(v);
        self.poly_id.snap(v);
        self.attr.snap(v);
    }
}

impl Snap for Gx3d {
    fn snap(&mut self, v: &mut dyn Visitor) {
        if v.loading() {
            self.front_job = None;
            self.back_job = None;
            self.tex_cache.clear();
        } else {
            self.prepare_front();
            if let Some(job) = self.back_job.take() {
                let view = job.tex_snap.view();
                let meta = TexSourceMeta::from_snapshot(&job.tex_snap);
                self.rasterize(&job.tris, &view, &meta, job.state, false);
                self.snap_pool = Some(job.tex_snap);
            }
        }
        self.mtx_mode.snap(v);
        self.proj.snap(v);
        self.pos.snap(v);
        self.vec.snap(v);
        self.tex_mtx.snap(v);
        self.proj_stack.snap(v);
        self.pos_stack.snap(v);
        self.vec_stack.snap(v);
        self.tex_stack.snap(v);
        self.stack_ptr.snap(v);
        self.color.snap(v);
        self.last_vtx.snap(v);
        self.prim.snap(v);
        self.cur_uv.snap(v);
        self.teximage.snap(v);
        self.pltt_base.snap(v);
        self.swap_pending.snap(v);
        self.clip.snap(v);
        self.clip_dirty.snap(v);
        self.viewport.snap(v);
        self.dif_amb.snap(v);
        self.spe_emi.snap(v);
        self.shininess.snap(v);
        self.light_vec.snap(v);
        self.light_color.snap(v);
        self.poly_attr.snap(v);
        self.poly_attr_active.snap(v);
        self.clear_px.snap(v);
        self.clear_alpha.snap(v);
        self.strip_odd.snap(v);
        self.wbuffer.snap(v);
        self.box_test_ok.snap(v);
        self.pos_result.snap(v);
        self.vec_result.snap(v);
        snap_fixed_vec(v, &mut self.fb, FB_PIXELS);
        snap_fixed_vec(v, &mut self.fb_alpha, FB_PIXELS);
        // Preserve savestate v5 wire format: W-buffer zbuf is stored as `w` (closer = smaller).
        let was_inv_w = self.zbuf_is_inv_w;
        if !v.loading() && was_inv_w {
            self.convert_zbuf_wbuf(true);
        }
        snap_fixed_vec(v, &mut self.zbuf, FB_PIXELS);
        if v.loading() {
            self.zbuf_is_inv_w = false;
            self.rebuild_light_cache();
        } else if was_inv_w {
            self.convert_zbuf_wbuf(false);
        }
        if v.version() >= 3 {
            snap_fixed_vec(v, &mut self.fb_back, FB_PIXELS);
            snap_fixed_vec(v, &mut self.fb_back_alpha, FB_PIXELS);
            self.fb_ready.snap(v);
            snap_capped_vec(v, &mut self.verts, 130);
            snap_capped_vec(v, &mut self.tris, TRI_CAP);
        } else if v.loading() {
            self.fb_back.fill(0);
            self.fb_back_alpha.fill(31);
            self.fb_ready = false;
            self.verts.clear();
            self.tris.clear();
        }
    }
}

impl Snap for GxDecoder {
    fn snap(&mut self, v: &mut dyn Visitor) {
        self.engine.snap(v);
        let mut pending: Vec<u8> = if v.loading() {
            Vec::new()
        } else {
            self.fifo_cmds[self.fifo_head as usize..self.fifo_len as usize].to_vec()
        };
        snap_capped_vec(v, &mut pending, 4);
        if v.loading() {
            self.fifo_head = 0;
            self.fifo_len = pending.len().min(4) as u8;
            for (i, &c) in pending.iter().take(4).enumerate() {
                self.fifo_cmds[i] = c;
                self.fifo_cmd_needs[i] = PARAM_COUNT_LUT[c as usize].max(0) as u8;
            }
        }
        self.fifo_params_left.snap(v);
        let mut fp: Vec<u32> = if v.loading() {
            Vec::new()
        } else {
            self.fifo_params[..self.fifo_plen as usize].to_vec()
        };
        snap_capped_vec(v, &mut fp, 32);
        if v.loading() {
            self.fifo_plen = fp.len().min(32) as u8;
            for (i, &w) in fp.iter().take(32).enumerate() {
                self.fifo_params[i] = w;
            }
        }
        self.port_cmd.snap(v);
        self.port_params_left.snap(v);
        let mut pp: Vec<u32> = if v.loading() {
            Vec::new()
        } else {
            self.port_params[..self.port_plen as usize].to_vec()
        };
        snap_capped_vec(v, &mut pp, 32);
        if v.loading() {
            self.port_plen = pp.len().min(32) as u8;
            for (i, &w) in pp.iter().take(32).enumerate() {
                self.port_params[i] = w;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flush(gx: &mut GxDecoder) {
        gx.engine.swap_buffers(&VramManager::new(), true);
        gx.engine.present();
    }

    #[test]
    fn packed_fifo_word_decodes_commands_in_order_with_params() {
        let mut gx = GxDecoder::new();
        gx.trace_on = true;
        gx.push_fifo_word(0x2015_1110);
        gx.push_fifo_word(2);
        gx.push_fifo_word(0x7FFF);
        assert_eq!(
            gx.trace,
            vec![
                (0x10, vec![2]),
                (0x11, vec![]),
                (0x15, vec![]),
                (0x20, vec![0x7FFF]),
            ]
        );
        assert_eq!(gx.histo[0x10], 1);
        assert_eq!(gx.histo[0x11], 1);
        assert_eq!(gx.unknown_cmds, 0);
        gx.push_fifo_word(0x0000_0023);
        gx.push_fifo_word(0x1234_5678);
        gx.push_fifo_word(0x0000_4321);
        assert_eq!(gx.trace[4], (0x23, vec![0x1234_5678, 0x4321]));
    }

    #[test]
    fn shininess_accepts_all_32_params_without_truncation() {
        let mut gx = GxDecoder::new();
        for i in 0..32u32 {
            gx.push_port_word(0x34, i.wrapping_mul(0x0101_0101));
        }
        assert_eq!(gx.engine.shininess[0], 0);
        assert_eq!(gx.engine.shininess[16 * 4], 16);
        assert_eq!(gx.engine.shininess[31 * 4], 31);
        assert_eq!(gx.histo[0x34], 1);
    }

    #[test]
    fn box_pos_vec_tests_compute_results() {
        let mut gx = GxDecoder::new();
        // Inside NDC cube.
        gx.push_port_word(0x70, 0xF800_F800); // x=-0.5, y=-0.5
        gx.push_port_word(0x70, 0x1000_F800); // z=-0.5, w=1.0
        gx.push_port_word(0x70, 0x1000_1000); // h=1.0, d=1.0
        assert!(gx.engine.box_test_ok);
        // Far outside (+x = 10.0..11.0).
        gx.push_port_word(0x70, 0x0000_A000);
        gx.push_port_word(0x70, 0x1000_0000);
        gx.push_port_word(0x70, 0x1000_1000);
        assert!(!gx.engine.box_test_ok);
        // POS_TEST at (1, 2, 3).
        gx.push_port_word(0x71, 0x2000_1000);
        gx.push_port_word(0x71, 0x3000);
        assert_eq!(gx.engine.pos_result, [0x1000, 0x2000, 0x3000, 0x1000]);
    }

    #[test]
    fn port_writes_accumulate_multiword_params_and_track_teximage_formats() {
        let mut gx = GxDecoder::new();
        gx.trace_on = true;
        for v in [1u32, 2, 3] {
            gx.push_port_word(0x1C, v);
        }
        assert_eq!(gx.trace, vec![(0x1C, vec![1, 2, 3])]);
        gx.push_port_word(0x11, 0xDEAD);
        gx.push_port_word(0x11, 0xBEEF);
        assert_eq!(gx.histo[0x11], 2);
        gx.push_port_word(0x2A, 3 << 26);
        assert_eq!(gx.tex_fmt_histo[3], 1);
        gx.push_port_word(0x40, 1);
        assert_eq!(gx.begin_histo[1], 1);
        assert_eq!(gx.total(), 5);
    }

    fn draws_with_cull(cull: u32) -> bool {
        let mut gx = GxDecoder::new();
        gx.push_port_word(0x20, 0x001F);
        gx.push_port_word(0x29, (31 << 16) | (cull << 6));
        gx.push_port_word(0x40, 0);
        for w in [0xF000_F000u32, 0, 0xF000_1000, 0, 0x1000_0000, 0] {
            gx.push_port_word(0x23, w);
        }
        gx.push_port_word(0x50, 0);
        flush(&mut gx);
        gx.engine.fb[96 * 256 + 128] != 0
    }

    #[test]
    fn cull_mode_selects_faces() {
        assert!(!draws_with_cull(0));
        assert!(draws_with_cull(3));
        assert_ne!(draws_with_cull(1), draws_with_cull(2));
    }

    #[test]
    fn triangle_strip_keeps_every_triangle_under_culling() {
        let mut gx = GxDecoder::new();
        gx.push_port_word(0x20, 0x001F);
        gx.push_port_word(0x29, 0xC0);
        gx.push_port_word(0x40, 2);
        for w in [
            0xF000_F000u32, 0, 0xF000_1000, 0, 0x0000_F000, 0, 0x0000_1000, 0, 0x1000_F000, 0,
        ] {
            gx.push_port_word(0x23, w);
        }
        gx.push_port_word(0x50, 0);
        flush(&mut gx);
        assert_eq!(gx.engine.max_tris_per_frame, 3);
        assert_eq!(gx.engine.last_culled, 0);
    }

    #[test]
    fn geometry_flat_triangle_rasterizes_and_translates() {
        let mut gx = GxDecoder::new();
        gx.push_port_word(0x20, 0x001F);
        gx.push_port_word(0x29, (31 << 16) | 0xC0);
        gx.push_port_word(0x40, 0);
        for w in [0xF000_F000u32, 0, 0xF000_1000, 0, 0x1000_0000, 0] {
            gx.push_port_word(0x23, w);
        }
        gx.push_port_word(0x50, 0);
        flush(&mut gx);
        assert_eq!(gx.engine.fb[96 * 256 + 128], 0x8000 | 0x001F);
        assert_eq!(gx.engine.fb[10 * 256 + 4], 0);
        gx.push_port_word(0x1C, 0x1000);
        gx.push_port_word(0x1C, 0);
        gx.push_port_word(0x1C, 0);
        gx.push_port_word(0x20, 0x03E0);
        gx.push_port_word(0x29, (31 << 16) | 0xC0);
        gx.push_port_word(0x40, 0);
        for w in [0xF000_F000u32, 0, 0xF000_1000, 0, 0x1000_0000, 0] {
            gx.push_port_word(0x23, w);
        }
        gx.push_port_word(0x50, 0);
        flush(&mut gx);
        assert_eq!(gx.engine.fb[96 * 256 + 224], 0x8000 | 0x03E0);
        assert_eq!(gx.engine.fb[96 * 256 + 64], 0);
    }

    #[test]
    fn near_plane_clip_splits_straddling_triangles() {
        let v = |w: f32| ClipV { pos: [0.0, 0.0, 0.0, w], col: [0.0; 3], uv: [0.0; 2] };
        assert_eq!(clip_near_tri([v(1.0), v(1.0), v(1.0)]).1, 1);
        assert_eq!(clip_near_tri([v(-1.0), v(-1.0), v(-1.0)]).1, 0);
        let (out, n) = clip_near_tri([v(1.0), v(1.0), v(-1.0)]);
        assert_eq!(n, 2);
        for tri in out.iter().take(2) {
            for cv in tri {
                assert!(cv.pos[3] >= W_NEAR - 1e-6);
            }
        }
        assert_eq!(clip_near_tri([v(1.0), v(-1.0), v(-1.0)]).1, 1);
    }

    #[test]
    fn normal_lighting_diffuse_ambient_and_polygon_attr_gating() {
        let mut gx = GxDecoder::new();
        gx.push_port_word(0x32, 0x200 << 20);
        gx.push_port_word(0x33, 0x7FFF);
        gx.push_port_word(0x30, 0x7FFF);
        gx.push_port_word(0x31, 0);
        gx.push_port_word(0x29, 0xC0);
        gx.push_port_word(0x40, 0);
        gx.push_port_word(0x21, 0x1FF << 20);
        assert_eq!(gx.engine.color, 0);
        gx.push_port_word(0x29, 1);
        gx.push_port_word(0x21, 0x1FF << 20);
        assert_eq!(gx.engine.color, 0);
        gx.push_port_word(0x29, 0xC0 | 1);
        gx.push_port_word(0x40, 0);
        gx.push_port_word(0x21, 0x1FF << 20);
        assert_eq!(gx.engine.color, 0x7FFF);
        gx.push_port_word(0x21, 0x1FF);
        assert_eq!(gx.engine.color, 0);
        gx.push_port_word(0x30, 0x001F << 16);
        gx.push_port_word(0x21, 0x1FF);
        assert_eq!(gx.engine.color, 0x001F);
    }

    #[test]
    fn dif_amb_bit15_sets_vertex_color_and_clear_color_fills_on_swap() {
        let mut gx = GxDecoder::new();
        gx.push_port_word(0x30, 0x8000 | 0x03E0);
        assert_eq!(gx.engine.color, 0x03E0);
        gx.engine.clear_px = 0x8000 | 0x1234;
        gx.push_port_word(0x50, 0);
        assert!(gx.engine.swap_pending);
        flush(&mut gx);
        assert!(!gx.engine.swap_pending);
        assert_eq!(gx.engine.fb[0], 0x9234);
        assert_eq!(gx.engine.fb[191 * 256 + 255], 0x9234);
    }

    #[test]
    fn quad_strip_emits_two_tris_per_pair() {
        let mut gx = GxDecoder::new();
        gx.push_port_word(0x29, 0xC0);
        gx.push_port_word(0x40, 3);
        for i in 0..6u32 {
            let x = (i / 2) * 0x0800;
            let y = if i % 2 == 0 { 0u32 } else { 0x1000 };
            gx.push_port_word(0x23, x | (y << 16));
            gx.push_port_word(0x23, 0);
        }
        gx.push_port_word(0x50, 0);
        flush(&mut gx);
        assert_eq!(gx.engine.max_tris_per_frame, 4);
    }

    fn tex_vram() -> VramManager {
        let mut vram = VramManager::new();
        vram.banks[0].control = 0x83;
        vram.banks[4].control = 0x83;
        vram
    }

    fn fetch_texel(vram: &VramManager, tex: u32, pal: u32, x: i32, y: i32) -> Option<(u16, u16)> {
        TexSpec::from_params(tex, pal).fetch(&TextureView::new(vram), x, y)
    }

    #[test]
    fn texture_view_matches_mmu_slots_overlaps_and_holes() {
        let mut vram = VramManager::new();
        for (i, bank) in vram.banks.iter_mut().enumerate() {
            for (slot, bytes) in bank.data.chunks_mut(0x4000).enumerate() {
                bytes.fill((i * 8 + slot + 1) as u8);
            }
        }
        let check = |vram: &VramManager| {
            let view = TextureView::new(vram);
            for slot in 0..=4 {
                for byte in [0, 1, 0x3FFF, 0x4000, 0x1FFFE, 0x1FFFF] {
                    let addr = slot * 0x20000 + byte;
                    assert_eq!(view.read_tex_image(addr), vram.read_tex_image(addr));
                }
            }
            for slot in 0..=6 {
                for byte in [0, 1, 0x3FFE, 0x3FFF] {
                    let addr = slot * 0x4000 + byte;
                    assert_eq!(view.read_tex_pal(addr), vram.read_tex_pal(addr));
                }
            }
            assert_eq!(view.read_tex_image(u32::MAX), 0);
            assert_eq!(view.read_tex_pal(u32::MAX), 0);
        };
        check(&vram);
        for bank in 0..7 {
            for control in 0..=u8::MAX {
                vram.banks[bank].control = control;
                check(&vram);
            }
            vram.banks[bank].control = 0;
        }
    }

    #[test]
    fn fetch_texel_decodes_pal16_color0_and_a3i5_alpha() {
        let mut vram = tex_vram();
        vram.banks[4].data[2..4].copy_from_slice(&0x03E0u16.to_le_bytes());
        vram.banks[4].data[4..6].copy_from_slice(&0x7C00u16.to_le_bytes());
        vram.banks[4].data[62..64].copy_from_slice(&0x001Fu16.to_le_bytes());
        vram.banks[0].data[0] = 0x21;
        let pal16 = 3 << 26;
        assert_eq!(fetch_texel(&vram, pal16, 0, 0, 0), Some((0x03E0, 31)));
        assert_eq!(fetch_texel(&vram, pal16, 0, 1, 0), Some((0x7C00, 31)));
        assert_eq!(fetch_texel(&vram, pal16, 0, 2, 0), Some((0x0000, 31)));
        assert_eq!(fetch_texel(&vram, pal16 | 1 << 29, 0, 2, 0), None);
        vram.banks[0].data[8] = 0x3F;
        vram.banks[0].data[9] = 0x1F;
        let a3i5 = (1 << 26) | 1;
        assert_eq!(fetch_texel(&vram, a3i5, 0, 0, 0), Some((0x001F, 4)));
        assert_eq!(fetch_texel(&vram, a3i5, 0, 1, 0), None);
        assert_eq!(fetch_texel(&vram, pal16 | 1 << 16, 0, 8, 0), Some((0x03E0, 31)));
    }

    #[test]
    fn fetch_texel_decodes_compressed_blocks_and_direct_color() {
        let mut vram = tex_vram();
        vram.banks[1].control = 0x8B;
        let (c0, c1, c2, c3) = (0x001Fu16, 0x7C00u16, 0x03E0u16, 0x7FFFu16);
        for (i, c) in [c0, c1, c2, c3].iter().enumerate() {
            vram.banks[4].data[i * 2..i * 2 + 2].copy_from_slice(&c.to_le_bytes());
        }
        vram.banks[0].data[0..4].copy_from_slice(&[0xE4, 0x39, 0x4E, 0x93]);
        let tex = 5 << 26;
        let set_mode = |v: &mut VramManager, mode: u16| {
            v.banks[1].data[0..2].copy_from_slice(&(mode << 14).to_le_bytes());
        };
        set_mode(&mut vram, 2);
        for y in 0..4 {
            for x in 0..4 {
                assert_eq!(fetch_texel(&vram, tex, 0, x, y), Some(([c0, c1, c2, c3][((x + y) & 3) as usize], 31)));
            }
        }
        set_mode(&mut vram, 0);
        assert_eq!(fetch_texel(&vram, tex, 0, 2, 0), Some((c2, 31)));
        assert_eq!(fetch_texel(&vram, tex, 0, 3, 0), None);
        set_mode(&mut vram, 1);
        assert_eq!(fetch_texel(&vram, tex, 0, 2, 0), Some((0x3C0F, 31)));
        assert_eq!(fetch_texel(&vram, tex, 0, 3, 0), None);
        set_mode(&mut vram, 3);
        assert_eq!(fetch_texel(&vram, tex, 0, 2, 0), Some((0x2C13, 31)));
        assert_eq!(fetch_texel(&vram, tex, 0, 3, 0), Some((0x4C0B, 31)));
        assert_eq!(fetch_texel(&vram, (5 << 26) | 0x4000, 0, 0, 0), None);
        vram.banks[0].data[0..2].copy_from_slice(&(0x8000u16 | c2).to_le_bytes());
        vram.banks[0].data[2..4].copy_from_slice(&c1.to_le_bytes());
        assert_eq!(fetch_texel(&vram, 7 << 26, 0, 0, 0), Some((c2, 31)));
        assert_eq!(fetch_texel(&vram, 7 << 26, 0, 1, 0), None);
    }

    #[test]
    fn matrix_readback_round_trips_position_and_vector() {
        let mut gx = GxDecoder::new();
        gx.push_port_word(0x10, 0);
        gx.push_port_word(0x15, 0);
        gx.push_port_word(0x10, 2);
        let cells: [i32; 12] = [2 << 12, 0, 0, 0, 3 << 12, 0, 0, 0, 4 << 12, 5 << 12, 6 << 12, 7 << 12];
        for c in cells {
            gx.push_port_word(0x17, c as u32);
        }
        assert_eq!(gx.engine.clipmtx_word(0) as i32, 2 << 12);
        assert_eq!(gx.engine.clipmtx_word(5) as i32, 3 << 12);
        assert_eq!(gx.engine.clipmtx_word(10) as i32, 4 << 12);
        assert_eq!(gx.engine.clipmtx_word(12) as i32, 5 << 12);
        assert_eq!(gx.engine.clipmtx_word(15) as i32, 1 << 12);
        assert_eq!(gx.engine.vecmtx_word(0) as i32, 2 << 12);
        assert_eq!(gx.engine.vecmtx_word(4) as i32, 3 << 12);
        assert_eq!(gx.engine.vecmtx_word(8) as i32, 4 << 12);
    }

    #[test]
    fn texture_matrix_texgen_and_lighting_isolation() {
        let mut gx = GxDecoder::new();
        gx.push_port_word(0x32, 0x200 << 20);
        gx.push_port_word(0x33, 0x7FFF);
        gx.push_port_word(0x30, 0x7FFF);
        gx.push_port_word(0x29, 0xC0 | 1);
        gx.push_port_word(0x40, 0);
        gx.push_port_word(0x21, 0x1FF << 20);
        assert_eq!(gx.engine.color, 0x7FFF);
        gx.push_port_word(0x10, 3);
        for _ in 0..9 {
            gx.push_port_word(0x1A, 0x2000);
        }
        gx.push_port_word(0x21, 0x1FF << 20);
        assert_eq!(gx.engine.color, 0x7FFF);
        gx.push_port_word(0x15, 0);
        gx.push_port_word(0x1C, 0x10000);
        gx.push_port_word(0x1C, 0);
        gx.push_port_word(0x1C, 0);
        gx.push_port_word(0x2A, 1 << 30);
        gx.push_port_word(0x22, 0);
        assert!((gx.engine.cur_uv[0] - 1.0).abs() < 1e-4);
        gx.push_port_word(0x2A, 0);
        gx.push_port_word(0x22, 32 << 4);
        assert!((gx.engine.cur_uv[0] - 32.0).abs() < 1e-4);
    }

    #[test]
    fn translucent_polygon_blends_over_opaque() {
        let mut gx = GxDecoder::new();
        gx.push_port_word(0x20, 0x001F);
        gx.push_port_word(0x29, 0xC0 | (31 << 16));
        gx.push_port_word(0x40, 0);
        for w in [0xF000_F000u32, 0x0800, 0xF000_1000, 0x0800, 0x1000_0000, 0x0800] {
            gx.push_port_word(0x23, w);
        }
        gx.push_port_word(0x20, 0x03E0);
        gx.push_port_word(0x29, 0xC0 | (16 << 16));
        gx.push_port_word(0x40, 0);
        for w in [0xF000_F000u32, 0, 0xF000_1000, 0, 0x1000_0000, 0] {
            gx.push_port_word(0x23, w);
        }
        gx.push_port_word(0x50, 0);
        flush(&mut gx);
        assert_eq!(gx.engine.fb[96 * 256 + 128], 0x8000 | 15 | (16 << 5));
    }

    fn deferred_test_tri() -> Tri {
        Tri {
            v: [[-1.0, -1.0, 0.0, 1.0], [1.0, -1.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0]],
            col: [0x7FFF; 3],
            uv: [[0.0, 0.0]; 3],
            tex: 3 << 26,
            alpha: 31,
            raw_alpha: 31,
            ..Tri::default()
        }
    }

    fn deferred_test_swap(gx: &mut Gx3d, vram: &VramManager, raster: bool) {
        gx.tris.push(deferred_test_tri());
        gx.swap_buffers(vram, raster);
    }

    #[test]
    fn deferred_swap_matches_eager_across_vblank_and_texture_changes() {
        let mut vram = tex_vram();
        vram.banks[0].data[..32].fill(0x11);
        vram.banks[4].data[2..4].copy_from_slice(&0x001Fu16.to_le_bytes());
        let (mut eager, mut deferred) = (Gx3d::default(), Gx3d::default());
        for gx in [&mut eager, &mut deferred] {
            deferred_test_swap(gx, &vram, true);
            gx.present();
        }
        vram.banks[4].data[2..4].copy_from_slice(&0x03E0u16.to_le_bytes());
        vram.banks[4].bump_version_range(2, 2);
        deferred_test_swap(&mut eager, &vram, true);
        deferred_test_swap(&mut deferred, &vram, false);
        vram.banks[0].data[..32].fill(0x22);
        vram.banks[0].bump_version_range(0, 32);
        vram.banks[4].data[4..6].copy_from_slice(&0x03FFu16.to_le_bytes());
        vram.banks[4].bump_version_range(4, 2);
        for gx in [&mut eager, &mut deferred] {
            gx.viewport = (32, 16, 223, 175);
            gx.clear_px = 0x9234;
            gx.wbuffer = true;
            for _ in 0..3 {
                gx.present();
            }
        }
        deferred_test_swap(&mut eager, &vram, true);
        deferred_test_swap(&mut deferred, &vram, false);
        vram.banks[4].data[4..6].copy_from_slice(&0x7C1Fu16.to_le_bytes());
        vram.banks[4].bump_version_range(4, 2);
        deferred.prepare_front();
        assert_eq!(deferred.fb, eager.fb);
        assert_eq!(deferred.fb[96 * 256 + 128], 0x83E0);
        eager.present();
        deferred.present();
        deferred.prepare_front();
        assert_eq!(deferred.fb, eager.fb);
        assert_eq!(deferred.fb[96 * 256 + 128], 0x83FF);
        for gx in [&mut eager, &mut deferred] {
            deferred_test_swap(gx, &vram, true);
            gx.present();
            gx.prepare_front();
        }
        assert_eq!(deferred.fb, eager.fb);
        assert_eq!(deferred.fb[96 * 256 + 128], 0xFC1F);
    }

    #[test]
    fn deferred_swap_snapshot_preserves_both_images_and_partial_geometry() {
        use crate::snapshot::{Reader, Writer};
        let mut vram = tex_vram();
        vram.banks[0].data[..32].fill(0x11);
        vram.banks[4].data[2..4].copy_from_slice(&0x001Fu16.to_le_bytes());
        let mut gx = Gx3d::default();
        deferred_test_swap(&mut gx, &vram, false);
        gx.present();
        vram.banks[4].data[2..4].copy_from_slice(&0x03E0u16.to_le_bytes());
        deferred_test_swap(&mut gx, &vram, false);
        gx.verts.push(([0.0, 0.5, 0.0, 1.0], 0x1234, [2.0, 3.0]));
        gx.tris.push(deferred_test_tri());
        let mut saved = Writer::default();
        gx.snap(&mut saved);
        assert!(gx.front_job.is_none() && gx.back_job.is_none());
        let mut restored = Gx3d::default();
        let mut reader = Reader::new(&saved.out);
        restored.snap(&mut reader);
        reader.finish().unwrap();
        assert_eq!(restored.verts, gx.verts);
        assert_eq!(restored.tris.len(), 1);
        assert!(restored.fb_ready);
        let mut round_trip = Writer::default();
        restored.snap(&mut round_trip);
        assert_eq!(saved.out, round_trip.out);
        gx.present();
        restored.present();
        restored.prepare_front();
        assert_eq!(restored.fb, gx.fb);
    }

    #[test]
    fn textured_triangle_rasterizes_palette_color() {
        let mut vram = tex_vram();
        vram.banks[4].data[2..4].copy_from_slice(&0x7C1Fu16.to_le_bytes());
        vram.banks[0].data[..32].fill(0x11);
        let mut gx = GxDecoder::new();
        gx.push_port_word(0x2A, 3 << 26);
        gx.push_port_word(0x2B, 0);
        gx.push_port_word(0x20, 0x7FFF);
        gx.push_port_word(0x29, (31 << 16) | 0xC0);
        gx.push_port_word(0x40, 0);
        for (uv, w) in [
            (0u32, [0xF000_F000u32, 0]),
            (8 << 4, [0xF000_1000, 0]),
            ((8 << 4) << 16, [0x1000_0000, 0]),
        ] {
            gx.push_port_word(0x22, uv);
            gx.push_port_word(0x23, w[0]);
            gx.push_port_word(0x23, w[1]);
        }
        gx.push_port_word(0x50, 0);
        gx.engine.swap_buffers(&vram, true);
        gx.engine.present();
        assert_eq!(gx.engine.fb[96 * 256 + 128], 0x8000 | 0x7C1F);
    }

    #[test]
    fn wireframe_polygon_draws_edges_only() {
        let mut gx = GxDecoder::new();
        gx.push_port_word(0x20, 0x001F);
        gx.push_port_word(0x29, 0xC0); // alpha = 0 -> hardware wireframe
        gx.push_port_word(0x40, 0);
        for w in [0xF000_F000u32, 0, 0xF000_1000, 0, 0x1000_0000, 0] {
            gx.push_port_word(0x23, w);
        }
        gx.push_port_word(0x50, 0);
        flush(&mut gx);
        assert_eq!(gx.engine.fb[96 * 256 + 128], 0);
        assert_eq!(gx.engine.fb[191 * 256 + 128], 0x8000 | 0x001F);
    }

    #[test]
    fn mtx_scale_trans_tex_dirty_and_cached_lighting_parity() {
        let mut gx = GxDecoder::new();
        gx.push_port_word(0x10, 1); // pos/vec
        gx.push_port_word(0x15, 0); // identity
        // Clear clip_dirty via vertex transform.
        let _ = gx.engine.transform_clip(0.0, 0.0, 0.0);
        assert!(!gx.engine.clip_dirty);
        // Modifying texture matrix must NOT dirty clip matrix.
        gx.push_port_word(0x10, 3);
        for v in [0x2000u32, 0x3000, 0x4000] {
            gx.push_port_word(0x1B, v);
        }
        assert!(!gx.engine.clip_dirty);
        for v in [0x1000u32, 0x2000, 0x3000] {
            gx.push_port_word(0x1C, v);
        }
        assert!(!gx.engine.clip_dirty);

        // Specialized scale + trans must match mtx_mul.
        gx.push_port_word(0x10, 1);
        for v in [0x2000u32, 0x1800, 0x0800] {
            gx.push_port_word(0x1B, v);
        }
        assert!(gx.engine.clip_dirty);
        let mut expected = IDENTITY;
        let mut sm = IDENTITY;
        sm[0][0] = 2.0;
        sm[1][1] = 1.5;
        sm[2][2] = 0.5;
        expected = mtx_mul(&sm, &expected);
        for v in [0x1000u32, 0xF800_u32 as i32 as i16 as u32, 0x0400] {
            gx.push_port_word(0x1C, v);
        }
        let mut tm = IDENTITY;
        tm[3][0] = 1.0;
        tm[3][1] = -0.5;
        tm[3][2] = 0.25;
        expected = mtx_mul(&tm, &expected);
        for r in 0..4 {
            for c in 0..4 {
                assert!((gx.engine.pos[r][c] - expected[r][c]).abs() < 1e-5);
            }
        }

        // Unlit normal fast-path returns emissive only while still running texgen mode 2.
        gx.push_port_word(0x31, (0x03E0u32 << 16) | 0x7FFF);
        gx.push_port_word(0x29, 0xC0); // light mask == 0
        gx.push_port_word(0x40, 0);
        gx.push_port_word(0x2A, 2 << 30); // texgen normal
        gx.push_port_word(0x10, 3);
        gx.push_port_word(0x15, 0);
        gx.push_port_word(0x1C, 0x10000);
        gx.push_port_word(0x1C, 0);
        gx.push_port_word(0x1C, 0);
        gx.push_port_word(0x21, 0x1FF);
        assert_eq!(gx.engine.color, 0x03E0);
        // tex_mtx[3][0]=16.0 -> +1.0, plus ns.x = 511/512 -> 1.998047.
        assert!((gx.engine.cur_uv[0] - (1.0 + 511.0 / 512.0)).abs() < 1e-4);

        // Specular shininess table + multi-light cache matches direct math.
        gx.push_port_word(0x10, 2);
        gx.push_port_word(0x15, 0);
        for i in 0..32u32 {
            gx.push_port_word(0x34, 0x8080_8080u32.wrapping_add(i & 0));
        }
        gx.push_port_word(0x32, 0x200 << 20);
        gx.push_port_word(0x33, 0x7FFF);
        gx.push_port_word(0x30, 0x001F | (0x0000 << 16));
        gx.push_port_word(0x31, 0x8000 | 0x7FFF);
        gx.push_port_word(0x29, 0xC0 | 1);
        gx.push_port_word(0x40, 0);
        gx.push_port_word(0x21, 0x1FF << 20);
        assert_ne!(gx.engine.color, 0);
        assert_eq!(gx.engine.color & 0x1F, 31);
        assert!(gx.engine.color >> 5 > 0);
    }

    #[test]
    fn tex_cache_handles_all_formats_wrap_modes_chunk_invalidation_and_oversized() {
        let mut vram = tex_vram();
        vram.banks[1].control = 0x8B; // compressed index bank (slot 1)
        // Palette: c0=red, c1=green, c2=blue, c3=white.
        let pal = [0x001Fu16, 0x03E0, 0x7C00, 0x7FFF];
        for (i, c) in pal.iter().enumerate() {
            vram.banks[4].data[i * 2..i * 2 + 2].copy_from_slice(&c.to_le_bytes());
        }
        // Chunk 0 (0x0000): fmt 1/2/3/4/5/6/7 test pattern.
        for i in 0..128usize {
            vram.banks[0].data[i] = 0x12;
        }
        // Chunk 1 (0x1000): separate 8x8 fmt-4 texture filled with index 1 (green).
        vram.banks[0].data[0x1000..0x1040].fill(1);
        vram.banks[0].data[0x2000..0x2080].fill(0x80); // fmt-7 direct color
        for px in vram.banks[0].data[0x2000..0x2080].chunks_exact_mut(2) {
            px.copy_from_slice(&(0x8000u16 | 0x7C00).to_le_bytes());
        }
        vram.banks[0].data[0x3000..0x3040].fill(0xE1); // fmt-1 (a3=7, idx=1)
        vram.banks[0].data[0x4000..0x4040].fill(0xF2); // fmt-6 (a5=30, idx=2)
        // fmt-5 compressed block at 0x5000 (index at slot 1 offset 0x5000/2 = 0x2800).
        vram.banks[0].data[0x5000..0x5004].copy_from_slice(&[0xE4, 0xE4, 0xE4, 0xE4]);
        vram.banks[1].data[0x2800..0x2802].copy_from_slice(&(2u16 << 14).to_le_bytes());
        // Oversized 1024x128 (> 256x256) fmt-4 texture at 0x0000 (uses uncached fallback + pal_lut).
        let big_tex = (4 << 26) | (7 << 20) | (4 << 23) | (0x1000 / 8);

        let mut gx = Gx3d::default();
        let view = TextureView::new(&vram);
        let meta = TexSourceMeta::from_vram(&vram);
        gx.tex_cache.sync_source(&meta);

        // Verify decoded cache matches spec.fetch() across all 7 formats & wrap modes.
        let cases = [
            (1u32 << 26 | (0x3000 / 8), 0u32),             // A3I5
            (2u32 << 26 | (1 << 29), 0u32),                // 4-color + color0 clear
            (3u32 << 26 | (1 << 16) | (1 << 18), 0u32),    // 16-color + mirror S
            (4u32 << 26 | (0x1000 / 8) | (1 << 17), 0u32), // 256-color + repeat T
            (5u32 << 26 | (0x5000 / 8), 0u32),             // 4x4 compressed
            (6u32 << 26 | (0x4000 / 8), 0u32),             // A5I3
            (7u32 << 26 | (0x2000 / 8), 0u32),             // Direct color
        ];
        for (tex, pal_b) in cases {
            let spec = TexSpec::from_params(tex, pal_b);
            let cached = gx.tex_cache.get_or_decode(&view, &spec, tex, pal_b).unwrap().to_vec();
            for y in -2..10 {
                for x in -2..10 {
                    let got = sample_cached(&spec, &cached, x as f32, y as f32);
                    let exp = spec.fetch(&view, x, y).map_or(0, |(c, a)| pack_texel(c, a));
                    assert_eq!(got, exp, "fmt={} ({x},{y})", spec.fmt);
                }
            }
        }
        // Oversized texture bypasses full cache and uses uncached path identically.
        let big_spec = TexSpec::from_params(big_tex, 0);
        assert!(gx.tex_cache.get_or_decode(&view, &big_spec, big_tex, 0).is_none());
        let mut pal_lut = [u16::MAX; 256];
        let mut blk = CompressedBlockCache::default();
        assert_eq!(
            big_spec.fetch_packed_uncached(&view, 0, 0, &mut pal_lut, &mut blk),
            pack_texel(0x03E0, 31)
        );

        // Mutating ONLY bank 0 chunk 1 (0x1000) must invalidate chunk-1 entry while keeping chunk-7 direct tex.
        let entries_before = gx.tex_cache.entries.len();
        vram.banks[0].data[0x1000] = 2;
        vram.banks[0].bump_version_at(0x1000);
        let mut snap = TexSnapshot::default();
        snap.capture(&vram);
        let view2 = snap.view();
        let meta2 = TexSourceMeta::from_snapshot(&snap);
        gx.tex_cache.sync_source(&meta2);
        assert!(gx.tex_cache.entries.len() < entries_before);
        let tex_c1 = 4u32 << 26 | (0x1000 / 8);
        let spec_c1 = TexSpec::from_params(tex_c1, 0);
        let redec = gx.tex_cache.get_or_decode(&view2, &spec_c1, tex_c1, 0).unwrap();
        assert_eq!(redec[0], pack_texel(0x7C00, 31));
        // Direct-color texture in chunk 2 remained cached untouched.
        let direct_key = u64::from((7u32 << 26 | (0x2000 / 8)) & 0x3FF0_FFFF);
        assert!(gx.tex_cache.entries.contains_key(&direct_key));
    }

    #[test]
    fn chunk_snapshot_matches_full_copy_after_sparse_writes() {
        let mut vram = tex_vram();
        let mut snap = TexSnapshot::default();
        snap.capture(&vram);
        vram.banks[0].data[0x0010] = 0xAA;
        vram.banks[0].bump_version_at(0x0010);
        vram.banks[0].data[0x17FFF] = 0x55;
        vram.banks[0].bump_version_at(0x17FFF);
        vram.banks[4].data[0x8002] = 0x77;
        vram.banks[4].bump_version_at(0x8002);
        snap.capture(&vram);
        assert_eq!(snap.banks[0], vram.banks[0].data);
        assert_eq!(snap.banks[4], vram.banks[4].data);
    }

    #[test]
    fn span_kernels_cover_flat_gouraud_white_decal_affine_and_wbuffer() {
        let mut vram = tex_vram();
        vram.banks[4].data[2..4].copy_from_slice(&0x03E0u16.to_le_bytes()); // green
        vram.banks[4].data[4..6].copy_from_slice(&0x001Fu16.to_le_bytes()); // red
        vram.banks[0].data[0..64].fill(0x81); // A3I5: a3=4 (18/31), idx=1 (green)
        vram.banks[0].data[0x40..0x80].fill(0x11); // pal16 idx=1 (green)

        let mut gx = GxDecoder::new();
        // Flat opaque solid (left)
        gx.push_port_word(0x20, 0x001F);
        gx.push_port_word(0x29, (31 << 16) | 0xC0);
        gx.push_port_word(0x40, 0);
        for w in [0xF000_F000u32, 0x0800, 0xF000_0000, 0x0800, 0x0000_0000, 0x0800] {
            gx.push_port_word(0x23, w);
        }
        // Gouraud opaque solid (right)
        gx.push_port_word(0x40, 0);
        gx.push_port_word(0x20, 0x001F);
        gx.push_port_word(0x23, 0xF000_0000);
        gx.push_port_word(0x23, 0x0800);
        gx.push_port_word(0x20, 0x03E0);
        gx.push_port_word(0x23, 0xF000_1000);
        gx.push_port_word(0x23, 0x0800);
        gx.push_port_word(0x20, 0x7C00);
        gx.push_port_word(0x23, 0x1000_0800);
        gx.push_port_word(0x23, 0x0800);
        // Flat-white cached textured (identity modulate) closer in front
        gx.push_port_word(0x2A, (3 << 26) | (0x40 / 8));
        gx.push_port_word(0x20, 0x7FFF);
        gx.push_port_word(0x29, (31 << 16) | 0xC0);
        gx.push_port_word(0x40, 0);
        for (uv, xy) in [(0u32, 0xF800_F800u32), (8 << 4, 0xF800_0800), ((8 << 4) << 16, 0x0800_0000)] {
            gx.push_port_word(0x22, uv);
            gx.push_port_word(0x23, xy);
            gx.push_port_word(0x23, 0x0200);
        }
        // Decal A3I5 (poly_mode=1) over blue vertex color
        gx.push_port_word(0x2A, 1 << 26);
        gx.push_port_word(0x20, 0x7C00);
        gx.push_port_word(0x29, (31 << 16) | (1 << 4) | 0xC0);
        gx.push_port_word(0x40, 0);
        for (uv, xy) in [(0u32, 0x0000_F000u32), (8 << 4, 0x0000_1000), ((8 << 4) << 16, 0x1000_0000)] {
            gx.push_port_word(0x22, uv);
            gx.push_port_word(0x23, xy);
            gx.push_port_word(0x23, 0x0400);
        }
        gx.push_port_word(0x50, 0); // Z-buffer
        assert!(gx.swap_pending());
        gx.engine.swap_buffers(&vram, true);
        assert!(!gx.swap_pending());
        gx.engine.present();
        assert_eq!(gx.engine.fb[140 * 256 + 128], 0x8000 | 0x03E0);
        assert!(!gx.engine.zbuf_is_inv_w);
        assert_eq!(gx.engine.fb[180 * 256 + 40], 0x8000 | 0x001F);
        // Decal pixel at (x=128, y=32) is strictly inside the top decal triangle.
        let decal_px = gx.engine.fb[32 * 256 + 128];
        assert!(decal_px & 0x8000 != 0);
        assert!(
            ((decal_px >> 5) & 0x1F) > 10 && ((decal_px >> 10) & 0x1F) > 5,
            "unexpected decal_px={decal_px:#06x}"
        );

        // Distinct-W test: closer w=2.0 (red) must beat farther w=4.0 (blue) even when drawn first.
        gx.engine.tris.push(Tri {
            v: [[-2.0, -2.0, 0.0, 2.0], [2.0, -2.0, 0.0, 2.0], [0.0, 2.0, 0.0, 2.0]],
            col: [0x001F; 3],
            alpha: 31,
            raw_alpha: 31,
            attr: 0xC0 | (31 << 16),
            ..Tri::default()
        });
        gx.engine.tris.push(Tri {
            v: [[-4.0, -4.0, 0.0, 4.0], [4.0, -4.0, 0.0, 4.0], [0.0, 4.0, 0.0, 4.0]],
            col: [0x7C00; 3],
            alpha: 31,
            raw_alpha: 31,
            attr: 0xC0 | (31 << 16),
            ..Tri::default()
        });
        gx.engine.wbuffer = true;
        gx.engine.swap_buffers(&vram, true);
        gx.engine.present();
        assert_eq!(gx.engine.fb[96 * 256 + 128], 0x8000 | 0x001F);
        assert!((gx.engine.zbuf[96 * 256 + 128] - 0.5).abs() < 1e-5);

        // Verify W-buffer snapshot saves `w` (wire format = 2.0) and reloads cleanly.
        use crate::snapshot::{Reader, Writer};
        let mut saved = Writer::default();
        gx.engine.snap(&mut saved);
        assert!(gx.engine.zbuf_is_inv_w);
        assert!((gx.engine.zbuf[96 * 256 + 128] - 0.5).abs() < 1e-5);
        let mut restored = Gx3d::default();
        let mut reader = Reader::new(&saved.out);
        restored.snap(&mut reader);
        reader.finish().unwrap();
        assert!(!restored.zbuf_is_inv_w);
        assert!((restored.zbuf[96 * 256 + 128] - 2.0).abs() < 1e-5);
        assert_eq!(restored.fb, gx.engine.fb);
    }

    #[test]
    fn span_rasterizer_matches_bbox_reference_pixel_for_pixel() {
        let mut vram = tex_vram();
        vram.banks[4].data[2..4].copy_from_slice(&0x03E0u16.to_le_bytes());
        vram.banks[4].data[4..6].copy_from_slice(&0x001Fu16.to_le_bytes());
        vram.banks[0].data[0..64].fill(0x21); // pal16
        vram.banks[0].data[0x100..0x140].fill(0x91); // A3I5 (a3=4 -> 18, idx=1)

        let tris = vec![
            // Flat opaque solid
            Tri {
                v: [[-0.8, -0.7, 0.5, 1.0], [0.2, -0.7, 0.5, 1.0], [-0.3, 0.6, 0.5, 1.0]],
                col: [0x001F; 3],
                alpha: 31,
                raw_alpha: 31,
                attr: 0xC0 | (31 << 16),
                ..Tri::default()
            },
            // Diagonal sliver Gouraud
            Tri {
                v: [[-0.9, -0.9, 0.2, 1.0], [0.9, 0.85, 0.2, 1.0], [0.85, 0.9, 0.2, 1.0]],
                col: [0x001F, 0x03E0, 0x7C00],
                alpha: 31,
                raw_alpha: 31,
                attr: 0xC0 | (31 << 16),
                ..Tri::default()
            },
            // Flat-white cached pal16 textured with perspective W (non-integer UVs avoid exact 6.0 tie)
            Tri {
                v: [[-0.5, -0.5, 0.1, 1.0], [0.5, -0.5, 0.1, 1.5], [0.0, 0.5, 0.1, 2.0]],
                col: [0x7FFF; 3],
                uv: [[0.13, 0.17], [8.13, 0.17], [4.13, 8.17]],
                tex: 3 << 26,
                alpha: 31,
                raw_alpha: 31,
                attr: 0xC0 | (31 << 16),
                ..Tri::default()
            },
            // Modulated cached pal16 textured
            Tri {
                v: [[0.0, -0.6, 0.3, 1.0], [0.8, -0.6, 0.3, 1.0], [0.4, 0.4, 0.3, 1.0]],
                col: [0x7C1F; 3],
                uv: [[0.13, 0.17], [8.13, 0.17], [4.13, 8.17]],
                tex: (3 << 26) | (1 << 16) | (1 << 17),
                alpha: 31,
                raw_alpha: 31,
                attr: 0xC0 | (31 << 16),
                ..Tri::default()
            },
            // Translucent polygon with poly_id dedup
            Tri {
                v: [[-0.6, -0.6, 0.0, 1.0], [0.6, -0.6, 0.0, 1.0], [0.0, 0.6, 0.0, 1.0]],
                col: [0x7FE0; 3],
                alpha: 16,
                raw_alpha: 16,
                poly_id: 7,
                attr: 0xC0 | (16 << 16) | (7 << 24),
                ..Tri::default()
            },
            // Second translucent polygon with SAME poly_id (must be skipped on overlap)
            Tri {
                v: [[-0.5, -0.5, 0.0, 1.0], [0.5, -0.5, 0.0, 1.0], [0.0, 0.5, 0.0, 1.0]],
                col: [0x001F; 3],
                alpha: 16,
                raw_alpha: 16,
                poly_id: 7,
                attr: 0xC0 | (16 << 16) | (7 << 24),
                ..Tri::default()
            },
        ];

        // Reference bbox rasterizer (unoptimized ground truth, matching opaque + Y-sorted trans order).
        let view = TextureView::new(&vram);
        let mut ref_fb = vec![0x8421u16; FB_PIXELS];
        let mut ref_alpha = vec![31u8; FB_PIXELS];
        let mut ref_z = vec![f32::INFINITY; FB_PIXELS];
        let mut ref_tid = vec![NO_TRANS_ID; FB_PIXELS];
        let mut ref_order: Vec<usize> = tris.iter().enumerate().filter(|(_, t)| t.alpha == 31).map(|(i, _)| i).collect();
        let mut ref_trans: Vec<(f32, usize)> = tris.iter().enumerate().filter(|(_, t)| t.alpha < 31).map(|(i, t)| (-(t.v[0][1] + t.v[1][1] + t.v[2][1]) * (1.0 / 3.0), i)).collect();
        ref_trans.sort_by(|a, b| a.0.total_cmp(&b.0));
        ref_order.extend(ref_trans.into_iter().map(|(_, i)| i));
        for ti in ref_order {
            let t = &tris[ti];
            let spec = TexSpec::from_params(t.tex, t.pal);
            let s: [[f32; 4]; 3] = std::array::from_fn(|i| {
                let iw = 1.0 / t.v[i][3];
                [(t.v[i][0] * iw + 1.0) * 128.0, (1.0 - t.v[i][1] * iw) * 96.0, t.v[i][2] * iw, iw]
            });
            let area = (s[1][0] - s[0][0]) * (s[2][1] - s[0][1]) - (s[2][0] - s[0][0]) * (s[1][1] - s[0][1]);
            if area.abs() < 1e-6 { continue; }
            let inv_area = 1.0 / area;
            let min_x = s[0][0].min(s[1][0]).min(s[2][0]).max(0.0) as usize;
            let max_x = s[0][0].max(s[1][0]).max(s[2][0]).min(255.0) as usize;
            let min_y = s[0][1].min(s[1][1]).min(s[2][1]).max(0.0) as usize;
            let max_y = s[0][1].max(s[1][1]).max(s[2][1]).min(191.0) as usize;
            let cols = [rgb5(t.col[0]), rgb5(t.col[1]), rgb5(t.col[2])];
            for py in min_y..=max_y {
                for px in min_x..=max_x {
                    let fx = px as f32 + 0.5;
                    let fy = py as f32 + 0.5;
                    let b0 = ((s[2][0] - s[1][0]) * (fy - s[1][1]) - (fx - s[1][0]) * (s[2][1] - s[1][1])) * inv_area;
                    let b1 = ((s[0][0] - s[2][0]) * (fy - s[2][1]) - (fx - s[2][0]) * (s[0][1] - s[2][1])) * inv_area;
                    let b2 = ((s[1][0] - s[0][0]) * (fy - s[0][1]) - (fx - s[0][0]) * (s[1][1] - s[0][1])) * inv_area;
                    if b0 < -EDGE_EPS || b1 < -EDGE_EPS || b2 < -EDGE_EPS { continue; }
                    let z = b0 * s[0][2] + b1 * s[1][2] + b2 * s[2][2];
                    let o = py * 256 + px;
                    if z >= ref_z[o] { continue; }
                    let iw = b0 * s[0][3] + b1 * s[1][3] + b2 * s[2][3];
                    let mut r = b0 * cols[0][0] + b1 * cols[1][0] + b2 * cols[2][0];
                    let mut g = b0 * cols[0][1] + b1 * cols[1][1] + b2 * cols[2][1];
                    let mut b = b0 * cols[0][2] + b1 * cols[1][2] + b2 * cols[2][2];
                    let mut a = t.alpha as f32;
                    if spec.fmt != 0 {
                        let u = (b0 * t.uv[0][0] * s[0][3] + b1 * t.uv[1][0] * s[1][3] + b2 * t.uv[2][0] * s[2][3]) / iw;
                        let v = (b0 * t.uv[0][1] * s[0][3] + b1 * t.uv[1][1] * s[1][3] + b2 * t.uv[2][1] * s[2][3]) / iw;
                        let (tc, ta) = spec.fetch(&view, u.floor() as i32, v.floor() as i32).unwrap();
                        let tc5 = rgb5(tc);
                        r = tc5[0] * r * INV_31;
                        g = tc5[1] * g * INV_31;
                        b = tc5[2] * b * INV_31;
                        a = a * ta as f32 * INV_31;
                    }
                    if a >= 30.5 {
                        ref_z[o] = z;
                        ref_fb[o] = quant5(r) | (quant5(g) << 5) | (quant5(b) << 10) | 0x8000;
                        ref_alpha[o] = 31;
                    } else if ref_tid[o] != t.poly_id {
                        ref_tid[o] = t.poly_id;
                        let d = rgb5(ref_fb[o] & 0x7FFF);
                        let f = a * INV_31;
                        ref_fb[o] = quant5(r * f + d[0] * (1.0 - f))
                            | (quant5(g * f + d[1] * (1.0 - f)) << 5)
                            | (quant5(b * f + d[2] * (1.0 - f)) << 10)
                            | 0x8000;
                        ref_alpha[o] = ref_alpha[o].max(a.round() as u8);
                    }
                }
            }
        }

        let mut gx = Gx3d::default();
        gx.clear_px = 0x8421;
        gx.clear_alpha = 31;
        gx.tris = tris;
        gx.swap_buffers(&vram, true);
        gx.present();
        assert_eq!(gx.fb_alpha, ref_alpha);
        let mut diffs = 0usize;
        for (i, (&got, &exp)) in gx.fb.iter().zip(ref_fb.iter()).enumerate() {
            if got != exp {
                // Allow at most 1-LSB rounding on float-plane Gouraud vs direct barycentric; exact coverage & non-Gouraud.
                let dr = (got & 0x1F).abs_diff(exp & 0x1F);
                let dg = ((got >> 5) & 0x1F).abs_diff((exp >> 5) & 0x1F);
                let db = ((got >> 10) & 0x1F).abs_diff((exp >> 10) & 0x1F);
                assert!(dr <= 1 && dg <= 1 && db <= 1 && (got & 0x8000) == (exp & 0x8000),
                    "px {i} ({},{}) got={got:#06x} exp={exp:#06x}", i % 256, i / 256);
                diffs += 1;
            }
        }
        assert!(diffs <= 4, "unexpectedly many 1-LSB diffs: {diffs}");
    }
}
