// core/src/nds/gx.rs
//
// NDS 3D geometry engine, command decoder, and software rasterizer.

use crate::nds::mmu::VramManager;
use crate::snapshot::{snap_capped_vec, snap_fixed_vec, Snap, Visitor};

/// Parameter word count for a geometry command, or `None` if unknown.
pub const fn param_count(cmd: u8) -> Option<u32> {
    Some(match cmd {
        0x00 | 0x11 | 0x15 | 0x41 => 0,
        0x10 | 0x12..=0x14 | 0x20..=0x22 | 0x24..=0x2B | 0x30..=0x33 | 0x40 | 0x50 | 0x60 | 0x72 => 1,
        0x23 | 0x71 => 2,
        0x1B | 0x1C | 0x70 => 3,
        0x1A => 9,
        0x17 | 0x19 => 12,
        0x16 | 0x18 => 16,
        0x34 => 32,
        _ => return None,
    })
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

#[cfg(test)]
#[inline(always)]
fn matrix_is_degenerate(m: &Mtx) -> bool {
    m[0][0] == 0.0
        && m[0][1] == 0.0
        && m[0][2] == 0.0
        && m[1][0] == 0.0
        && m[1][1] == 0.0
        && m[1][2] == 0.0
        && m[2][0] == 0.0
        && m[2][1] == 0.0
        && m[2][2] == 0.0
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
    swap_id: u32,
}

/// Compact snapshot of only the active texture VRAM banks (A-G with MST == 3).
#[derive(Default)]
struct TexSnapshot {
    controls: [u8; 7],
    banks: [Vec<u8>; 7],
}

impl TexSnapshot {
    fn capture(&mut self, vram: &VramManager) {
        for i in 0..7 {
            let ctl = vram.banks[i].control;
            self.controls[i] = ctl;
            if ctl & 0x87 == 0x83 {
                let src = &vram.banks[i].data;
                if self.banks[i].len() != src.len() {
                    self.banks[i].resize(src.len(), 0);
                }
                self.banks[i].copy_from_slice(src);
            } else {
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

/// Hoisted per-triangle texture parameters (avoids recomputing shifts/masks per pixel).
#[derive(Clone, Copy)]
struct TexSpec {
    w: i32,
    h: i32,
    w_mask: i32,
    h_mask: i32,
    base: u32,
    pal_addr_base: u32,
    fmt: u32,
    repeat_s: bool,
    repeat_t: bool,
    flip_s: bool,
    flip_t: bool,
    color0_clear: bool,
    blocks_per_row: u32,
}

impl TexSpec {
    #[inline]
    fn from_params(tex: u32, pal_base: u32) -> Self {
        let w = 8i32 << ((tex >> 20) & 7);
        let h = 8i32 << ((tex >> 23) & 7);
        let fmt = (tex >> 26) & 7;
        Self {
            w,
            h,
            w_mask: w - 1,
            h_mask: h - 1,
            base: (tex & 0xFFFF) * 8,
            pal_addr_base: if fmt == 2 { pal_base * 8 } else { pal_base * 16 },
            fmt,
            repeat_s: tex & (1 << 16) != 0,
            repeat_t: tex & (1 << 17) != 0,
            flip_s: tex & (1 << 18) != 0,
            flip_t: tex & (1 << 19) != 0,
            color0_clear: tex & (1 << 29) != 0,
            blocks_per_row: ((w as u32) / 4).max(1),
        }
    }

    #[inline(always)]
    fn wrap_coord(c: i32, n: i32, mask: i32, repeat: bool, flip: bool) -> u32 {
        if repeat {
            if flip {
                let m = c & (2 * n - 1);
                (if m >= n { 2 * n - 1 - m } else { m }) as u32
            } else {
                (c & mask) as u32
            }
        } else {
            c.clamp(0, mask) as u32
        }
    }

    #[inline]
    fn fetch(&self, vram: &TextureView<'_>, x: i32, y: i32) -> Option<(u16, u16)> {
        let tx = Self::wrap_coord(x, self.w, self.w_mask, self.repeat_s, self.flip_s);
        let ty = Self::wrap_coord(y, self.h, self.h_mask, self.repeat_t, self.flip_t);
        let wu = self.w as u32;
        match self.fmt {
            1 => {
                let b = vram.read_tex_image(self.base + ty * wu + tx);
                let a3 = (b >> 5) as u16;
                if a3 == 0 {
                    return None;
                }
                let alpha = a3 * 4 + a3 / 2;
                Some((read_pal_u16(vram, self.pal_addr_base + u32::from(b & 0x1F) * 2), alpha))
            }
            2 => {
                let b = vram.read_tex_image(self.base + (ty * wu + tx) / 4);
                let i = u32::from((b >> ((tx & 3) * 2)) & 3);
                if i == 0 && self.color0_clear {
                    return None;
                }
                Some((read_pal_u16(vram, self.pal_addr_base + i * 2), 31))
            }
            3 => {
                let b = vram.read_tex_image(self.base + (ty * wu + tx) / 2);
                let i = u32::from((b >> ((tx & 1) * 4)) & 0xF);
                if i == 0 && self.color0_clear {
                    return None;
                }
                Some((read_pal_u16(vram, self.pal_addr_base + i * 2), 31))
            }
            4 => {
                let i = u32::from(vram.read_tex_image(self.base + ty * wu + tx));
                if i == 0 && self.color0_clear {
                    return None;
                }
                Some((read_pal_u16(vram, self.pal_addr_base + i * 2), 31))
            }
            5 => self.fetch_compressed(vram, tx, ty),
            6 => {
                let b = vram.read_tex_image(self.base + ty * wu + tx);
                let alpha = (b >> 3) as u16;
                if alpha == 0 {
                    return None;
                }
                Some((read_pal_u16(vram, self.pal_addr_base + u32::from(b & 7) * 2), alpha))
            }
            7 => {
                let c = read_img_u16(vram, self.base + (ty * wu + tx) * 2);
                (c & 0x8000 != 0).then_some((c & 0x7FFF, 31))
            }
            _ => None,
        }
    }

    #[inline]
    fn fetch_compressed(&self, vram: &TextureView<'_>, tx: u32, ty: u32) -> Option<(u16, u16)> {
        let texel_addr = self.base + ((ty / 4) * self.blocks_per_row + tx / 4) * 4;
        let index_addr = if texel_addr < 0x20000 {
            0x20000 + texel_addr / 2
        } else if (0x40000..0x60000).contains(&texel_addr) {
            0x30000 + (texel_addr - 0x40000) / 2
        } else {
            return None;
        };
        let bits = vram.read_tex_image(texel_addr + (ty & 3));
        let sel = (bits >> ((tx & 3) * 2)) & 3;
        let index = read_img_u16(vram, index_addr);
        let pal = self.pal_addr_base + (u32::from(index) & 0x3FFF) * 4;
        let c = |k: u32| read_pal_u16(vram, pal + k * 2);
        let color = match (index >> 14, sel) {
            (_, 0) => c(0),
            (_, 1) => c(1),
            (0 | 2, 2) => c(2),
            (1, 2) => blend555(c(0), c(1), 1, 1, 2),
            (3, 2) => blend555(c(0), c(1), 5, 3, 8),
            (0 | 1, _) => return None,
            (2, _) => c(3),
            (3, _) => blend555(c(0), c(1), 3, 5, 8),
            _ => return None,
        };
        Some((color, 31))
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
    pub clear_px: u16,
    clear_alpha: u8,
    viewport: (u32, u32, u32, u32),
    dif_amb: u32,
    spe_emi: u32,
    shininess: [u8; 128],
    light_vec: [[f32; 3]; 4],
    light_color: [u16; 4],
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
    #[cfg(test)]
    pub last_near_rejected: usize,
    #[cfg(test)]
    pub last_zero_px: usize,
    #[cfg(test)]
    pub last_tex_degenerate: usize,
    #[cfg(test)]
    pub last_tex_zero_px: usize,
    #[cfg(test)]
    pub tex_pairs: Vec<(u32, u32)>,
    #[cfg(test)]
    pub tex_stats_on: bool,
    #[cfg(test)]
    pub tex_stats: Vec<(u32, u32, u32, u32)>,
    #[cfg(test)]
    pub attr_mode: [u32; 4],
    #[cfg(test)]
    pub attr_cull: [u32; 4],
    #[cfg(test)]
    pub fmt_tris: [u32; 8],
    #[cfg(test)]
    pub attr_alpha_histo: [u32; 32],
    #[cfg(test)]
    pub probe_px: Option<(usize, usize)>,
    #[cfg(test)]
    pub tex_focus: Option<u32>,
    #[cfg(test)]
    pub focus_submitted: u32,
    #[cfg(test)]
    pub focus_culled: u32,
    #[cfg(test)]
    pub focus_pushed: u32,
    #[cfg(test)]
    pub focus_dropped_cap: u32,
    #[cfg(test)]
    pub zero_mtx_loads: u32,
    #[cfg(test)]
    pub last_mtx_cmd: u8,
    #[cfg(test)]
    pub last_mtx_params: u8,
    #[cfg(test)]
    pub last_mtx_words: [u32; 3],
    #[cfg(test)]
    pub zeroing_cmd: u8,
    #[cfg(test)]
    pub zeroing_words: [u32; 3],
    #[cfg(test)]
    pub zeroing_mode: u8,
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
            clear_px: 0,
            clear_alpha: 31,
            viewport: (0, 0, 255, 191),
            dif_amb: 0,
            spe_emi: 0,
            shininess: [0; 128],
            light_vec: [[0.0; 3]; 4],
            light_color: [0; 4],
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
            #[cfg(test)]
            last_near_rejected: 0,
            #[cfg(test)]
            last_zero_px: 0,
            #[cfg(test)]
            last_tex_degenerate: 0,
            #[cfg(test)]
            last_tex_zero_px: 0,
            #[cfg(test)]
            tex_pairs: Vec::new(),
            #[cfg(test)]
            tex_stats_on: false,
            #[cfg(test)]
            tex_stats: Vec::new(),
            #[cfg(test)]
            attr_mode: [0; 4],
            #[cfg(test)]
            attr_cull: [0; 4],
            #[cfg(test)]
            fmt_tris: [0; 8],
            #[cfg(test)]
            attr_alpha_histo: [0; 32],
            #[cfg(test)]
            probe_px: std::env::var("GX_PROBE_PX").ok().and_then(|s| {
                let (a, b) = s.split_once(',')?;
                Some((a.trim().parse().ok()?, b.trim().parse().ok()?))
            }),
            #[cfg(test)]
            tex_focus: std::env::var("GX_TEX_FOCUS")
                .ok()
                .and_then(|s| u32::from_str_radix(s.trim_start_matches("0x"), 16).ok()),
            #[cfg(test)]
            focus_submitted: 0,
            #[cfg(test)]
            focus_culled: 0,
            #[cfg(test)]
            focus_pushed: 0,
            #[cfg(test)]
            focus_dropped_cap: 0,
            #[cfg(test)]
            zero_mtx_loads: 0,
            #[cfg(test)]
            last_mtx_cmd: 0,
            #[cfg(test)]
            last_mtx_params: 0,
            #[cfg(test)]
            last_mtx_words: [0; 3],
            #[cfg(test)]
            zeroing_cmd: 0,
            #[cfg(test)]
            zeroing_words: [0; 3],
            #[cfg(test)]
            zeroing_mode: 0,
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
        self.clip_dirty = true;
        match self.mtx_mode {
            0 => &mut self.proj,
            3 => &mut self.tex_mtx,
            _ => &mut self.pos,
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
        #[cfg(test)]
        let is_mtx = (0x11..=0x1C).contains(&cmd);
        #[cfg(test)]
        let dead_before = is_mtx && matrix_is_degenerate(&self.pos);
        #[cfg(test)]
        if is_mtx {
            self.last_mtx_cmd = cmd;
            self.last_mtx_params = p.len() as u8;
            for (i, slot) in self.last_mtx_words.iter_mut().enumerate() {
                *slot = p.get(i).copied().unwrap_or(0);
            }
        }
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
                self.clip_dirty = true;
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
                self.clip_dirty = true;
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
                #[cfg(test)]
                if p.len() >= 12 && p[..12].iter().all(|&w| w == 0) {
                    self.zero_mtx_loads = self.zero_mtx_loads.wrapping_add(1);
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
                let mut m = IDENTITY;
                for i in 0..3 {
                    m[i][i] = fx32(p.get(i).copied().unwrap_or(0x1000));
                }
                if p.len() >= 3 && p[..3].iter().all(|&w| w == 0) {
                    self.zero_scale_count = self.zero_scale_count.wrapping_add(1);
                }
                let mode = self.mtx_mode;
                self.mtx_mode = if mode == 2 { 1 } else { mode };
                self.mult(m);
                self.mtx_mode = mode;
            }
            0x1C => {
                let mut m = IDENTITY;
                for i in 0..3 {
                    m[3][i] = fx32(p.get(i).copied().unwrap_or(0));
                }
                self.mult(m);
            }
            0x20 => self.color = (p.first().copied().unwrap_or(0) as u16) & 0x7FFF,
            0x21 => {
                let w = p.first().copied().unwrap_or(0);
                if self.flat_light {
                    self.color = self.dif_amb as u16 & 0x7FFF;
                } else {
                    let n = self.vec_dir([s10n(w, 0), s10n(w, 10), s10n(w, 20)]);
                    let dif = rgb5(self.dif_amb as u16 & 0x7FFF);
                    let amb = rgb5((self.dif_amb >> 16) as u16 & 0x7FFF);
                    let spe = rgb5(self.spe_emi as u16 & 0x7FFF);
                    let use_shiny = self.spe_emi & 0x8000 != 0;
                    let mut acc = rgb5((self.spe_emi >> 16) as u16 & 0x7FFF);
                    for l in 0..4 {
                        if self.poly_attr_active & (1 << l) == 0 {
                            continue;
                        }
                        let lc = rgb5(self.light_color[l]);
                        let lv = self.light_vec[l];
                        let dl = (-(lv[0] * n[0] + lv[1] * n[1] + lv[2] * n[2])).max(0.0);
                        let h = [lv[0], lv[1], lv[2] - 1.0];
                        let hm = (h[0] * h[0] + h[1] * h[1] + h[2] * h[2]).sqrt().max(1e-6);
                        let hd = (-(h[0] * n[0] + h[1] * n[1] + h[2] * n[2]) / hm).max(0.0);
                        let mut sl = (2.0 * hd * hd - 1.0).max(0.0);
                        if use_shiny {
                            let idx = (sl * 127.0).clamp(0.0, 127.0) as usize;
                            sl = self.shininess[idx] as f32 / 255.0;
                        }
                        for c in 0..3 {
                            acc[c] += (dif[c] * dl + amb[c] + spe[c] * sl) * lc[c] * (1.0 / 31.0);
                        }
                    }
                    self.color = quant5(acc[0]) | (quant5(acc[1]) << 5) | (quant5(acc[2]) << 10);
                    // Texgen mode 2: normal source.
                    if (self.teximage >> 30) & 3 == 2 && !self.texgen_off {
                        let m = &self.tex_mtx;
                        let ns = [s10n(w, 0), s10n(w, 10), s10n(w, 20)];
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
                if w & 0x8000 != 0 {
                    self.color = w as u16 & 0x7FFF;
                }
            }
            0x31 => self.spe_emi = p.first().copied().unwrap_or(0),
            0x32 => {
                let w = p.first().copied().unwrap_or(0);
                self.light_vec[((w >> 30) & 3) as usize] =
                    self.vec_dir([s10n(w, 0), s10n(w, 10), s10n(w, 20)]);
            }
            0x33 => {
                let w = p.first().copied().unwrap_or(0);
                self.light_color[((w >> 30) & 3) as usize] = w as u16 & 0x7FFF;
            }
            0x34 => {
                for (i, &w) in p.iter().take(32).enumerate() {
                    self.shininess[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
                }
            }
            0x40 => {
                self.prim = p.first().copied().unwrap_or(0) & 3;
                self.poly_attr_active = self.poly_attr;
                #[cfg(test)]
                if self.teximage != 0
                    && self.tex_pairs.len() < 64
                    && !self.tex_pairs.contains(&(self.teximage, self.pltt_base))
                {
                    self.tex_pairs.push((self.teximage, self.pltt_base));
                }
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
        #[cfg(test)]
        if is_mtx && !dead_before && self.zeroing_cmd == 0 && matrix_is_degenerate(&self.pos) {
            self.zeroing_cmd = cmd;
            self.zeroing_words = self.last_mtx_words;
            self.zeroing_mode = self.mtx_mode as u8;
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
        #[cfg(test)]
        let focused = self.tex_focus.is_some_and(|w| self.teximage & 0xFFFF == w & 0xFFFF);
        #[cfg(test)]
        if focused {
            self.focus_submitted += 1;
        }
        if self.tris.len() >= TRI_CAP {
            self.tris_dropped += 1;
            #[cfg(test)]
            if focused {
                self.focus_dropped_cap += 1;
            }
            return;
        }
        #[cfg(test)]
        {
            self.attr_mode[((self.poly_attr_active >> 4) & 3) as usize] += 1;
            self.attr_cull[((self.poly_attr_active >> 6) & 3) as usize] += 1;
            self.fmt_tris[((self.teximage >> 26) & 7) as usize] += 1;
            self.attr_alpha_histo[((self.poly_attr_active >> 16) & 0x1F) as usize] += 1;
        }
        let cull = (self.poly_attr_active >> 6) & 3;
        if !self.cull_off {
            let [pa, pb, pc] = idx.map(|i| self.verts[i].0);
            let e1 = [pb[0] - pa[0], pb[1] - pa[1], pb[3] - pa[3]];
            let e2 = [pc[0] - pa[0], pc[1] - pa[1], pc[3] - pa[3]];
            let n = [
                e1[1] * e2[2] - e1[2] * e2[1],
                e1[2] * e2[0] - e1[0] * e2[2],
                e1[0] * e2[1] - e1[1] * e2[0],
            ];
            let front = pa[0] * n[0] + pa[1] * n[1] + pa[3] * n[2] > 0.0;
            let draw = match cull {
                0 => false,
                1 => !front,
                2 => front,
                _ => true,
            };
            if !draw {
                self.last_culled += 1;
                #[cfg(test)]
                if focused {
                    self.focus_culled += 1;
                }
                return;
            }
        }
        #[cfg(test)]
        if focused {
            self.focus_pushed += 1;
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
            swap_id: self.swap_count,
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
            self.rasterize(&tris, &view, state, false);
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
            self.rasterize(&job.tris, &view, job.state, true);
            self.prof_deferred_ns =
                self.prof_deferred_ns.wrapping_add(self.prof_raster_ns.wrapping_sub(before));
            self.snap_pool = Some(job.tex_snap);
            if self.tris_pool.capacity() < job.tris.capacity() {
                self.tris_pool = job.tris;
                self.tris_pool.clear();
            }
        }
    }

    fn rasterize(&mut self, tris: &[Tri], vram: &TextureView<'_>, state: RasterState, front: bool) {
        let prof_t0 = std::time::Instant::now();
        let (x1, y1, x2, y2) = state.viewport;
        let vw = (x2.wrapping_sub(x1) & 0xFF) as f32 + 1.0;
        let vh = (y2.wrapping_sub(y1) & 0xFF) as f32 + 1.0;
        let clear = state.clear;
        let clear_alpha = state.clear_alpha;
        let wbuf = state.wbuffer;
        let no_ztest = self.no_ztest;
        let zeropx_log = self.zeropx_log;
        #[cfg(test)]
        let probe_px = self.probe_px;
        #[cfg(test)]
        let stats_on = self.tex_stats_on;
        let _swap_id = state.swap_id;

        let (fb, fb_alpha) = if front {
            (&mut self.fb, &mut self.fb_alpha)
        } else {
            (&mut self.fb_back, &mut self.fb_back_alpha)
        };
        fb.fill(clear);
        fb_alpha.fill(if clear & 0x8000 != 0 { clear_alpha } else { 0 });
        self.zbuf.fill(f32::INFINITY);
        self.trans_id.fill(NO_TRANS_ID);

        // Single-pass partition into reusable opaque + Y-sorted translucent lists.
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

        let total_draws = self.opaque_order.len() + self.trans_order.len();
        #[cfg(test)]
        let (mut near_rejected, mut tex_degenerate, mut tex_zero_px, mut zero_px) = (0usize, 0usize, 0usize, 0usize);
        let mut poly_a_buf = [ClipV { pos: [0.0; 4], col: [0.0; 3], uv: [0.0; 2] }; 8];
        let mut poly_b_buf = [ClipV { pos: [0.0; 4], col: [0.0; 3], uv: [0.0; 2] }; 8];

        for draw_idx in 0..total_draws {
            let ti = if draw_idx < self.opaque_order.len() {
                self.opaque_order[draw_idx]
            } else {
                self.trans_order[draw_idx - self.opaque_order.len()].1
            };
            let t = &tris[ti];
            let tex_spec = TexSpec::from_params(t.tex, t.pal);
            let textured = tex_spec.fmt != 0;
            let poly_mode = (t.attr >> 4) & 3;
            let trans_depth_write = t.attr & (1 << 11) != 0;
            let wireframe = t.raw_alpha == 0;
            let poly_a = t.alpha as f32;

            // Fast path: skip clipping when all 3 vertices sit inside near plane.
            let need_w_clip = t.v[0][3] < W_NEAR || t.v[1][3] < W_NEAR || t.v[2][3] < W_NEAR;
            let need_z_clip = (t.v[0][2] < -t.v[0][3] || t.v[1][2] < -t.v[1][3] || t.v[2][2] < -t.v[2][3])
                && (t.v[0][2] != t.v[0][3] || t.v[1][2] != t.v[1][3] || t.v[2][2] != t.v[2][3]);
            #[cfg(test)]
            if need_w_clip {
                near_rejected += 1;
            }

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
                    #[cfg(test)]
                    if textured {
                        tex_degenerate += 1;
                    }
                    continue;
                }
                let inv_area = 1.0 / area;

                let min_x = s[0][0].min(s[1][0]).min(s[2][0]).max(0.0) as usize;
                let max_x = s[0][0].max(s[1][0]).max(s[2][0]).min(255.0) as usize;
                let min_y = s[0][1].min(s[1][1]).min(s[2][1]).max(0.0) as usize;
                let max_y = s[0][1].max(s[1][1]).max(s[2][1]).min(191.0) as usize;
                if min_x > max_x || min_y > max_y {
                    #[cfg(test)]
                    {
                        zero_px += 1;
                        if textured {
                            tex_zero_px += 1;
                        }
                    }
                    continue;
                }

                // Precompute incremental edge-function derivatives (0 divides per pixel).
                let fx0 = min_x as f32 + 0.5;
                let fy0 = min_y as f32 + 0.5;
                let db0_dx = (s[1][1] - s[2][1]) * inv_area;
                let db0_dy = (s[2][0] - s[1][0]) * inv_area;
                let db1_dx = (s[2][1] - s[0][1]) * inv_area;
                let db1_dy = (s[0][0] - s[2][0]) * inv_area;
                let db2_dx = (s[0][1] - s[1][1]) * inv_area;
                let db2_dy = (s[1][0] - s[0][0]) * inv_area;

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
                let uw = [
                    sub[0].uv[0] * s[0][3],
                    sub[1].uv[0] * s[1][3],
                    sub[2].uv[0] * s[2][3],
                ];
                let vw_uv = [
                    sub[0].uv[1] * s[0][3],
                    sub[1].uv[1] * s[1][3],
                    sub[2].uv[1] * s[2][3],
                ];
                let mut wrote_px = false;
                let (mut covered, mut zfail, mut clear_texel) = (0u32, 0u32, 0u32);
                const EDGE_EPS: f32 = 1e-4;
                let edge_band = if wireframe {
                    1.0 / area.abs().sqrt().max(1.0)
                } else {
                    0.0
                };

                for py in min_y..=max_y {
                    let (mut b0, mut b1, mut b2) = (b0_row, b1_row, b2_row);
                    let row_off = py * 256;
                    for px in min_x..=max_x {
                        if b0 >= -EDGE_EPS && b1 >= -EDGE_EPS && b2 >= -EDGE_EPS {
                            if wireframe && b0 > edge_band && b1 > edge_band && b2 > edge_band {
                                b0 += db0_dx;
                                b1 += db1_dx;
                                b2 += db2_dx;
                                continue;
                            }
                            covered += 1;
                            let iw = b0 * s[0][3] + b1 * s[1][3] + b2 * s[2][3];
                            let inv_iw = 1.0 / iw;
                            let z = if wbuf {
                                inv_iw
                            } else {
                                b0 * s[0][2] + b1 * s[1][2] + b2 * s[2][2]
                            };
                            let o = row_off + px;
                            if z >= self.zbuf[o] && !no_ztest {
                                zfail += 1;
                            } else {
                                let mut r = b0 * cols[0][0] + b1 * cols[1][0] + b2 * cols[2][0];
                                let mut g = b0 * cols[0][1] + b1 * cols[1][1] + b2 * cols[2][1];
                                let mut b = b0 * cols[0][2] + b1 * cols[1][2] + b2 * cols[2][2];
                                let mut alpha = poly_a;
                                let mut skip = false;
                                if textured {
                                    let u = (b0 * uw[0] + b1 * uw[1] + b2 * uw[2]) * inv_iw;
                                    let v = (b0 * vw_uv[0] + b1 * vw_uv[1] + b2 * vw_uv[2]) * inv_iw;
                                    match tex_spec.fetch(vram, u.floor() as i32, v.floor() as i32) {
                                        Some((tc, ta)) => {
                                            let tc5 = rgb5(tc);
                                            if poly_mode == 1 && ta < 31 {
                                                // Decal mode: blend texel over vertex color by texel alpha.
                                                let f = ta as f32 * (1.0 / 31.0);
                                                r = tc5[0] * f + r * (1.0 - f);
                                                g = tc5[1] * f + g * (1.0 - f);
                                                b = tc5[2] * f + b * (1.0 - f);
                                            } else if poly_mode == 1 {
                                                r = tc5[0];
                                                g = tc5[1];
                                                b = tc5[2];
                                            } else {
                                                r = tc5[0] * r * (1.0 / 31.0);
                                                g = tc5[1] * g * (1.0 / 31.0);
                                                b = tc5[2] * b * (1.0 / 31.0);
                                                alpha = alpha * ta as f32 * (1.0 / 31.0);
                                            }
                                            #[cfg(test)]
                                            if stats_on {
                                                bump_tex_stat(&mut self.tex_stats, t.tex, t.pal, true);
                                            }
                                        }
                                        None => {
                                            #[cfg(test)]
                                            if stats_on {
                                                bump_tex_stat(&mut self.tex_stats, t.tex, t.pal, false);
                                            }
                                            clear_texel += 1;
                                            skip = true;
                                        }
                                    }
                                }
                                if !skip {
                                    #[cfg(test)]
                                    if probe_px == Some((px, py)) {
                                        eprintln!(
                                            "    GXPX swap={_swap_id} ({px},{py}) tri={ti} fmt={} z={z:.4} alpha={alpha:.1}",
                                            tex_spec.fmt
                                        );
                                    }
                                    wrote_px = true;
                                    if alpha >= 30.5 {
                                        self.zbuf[o] = z;
                                        fb[o] = quant5(r) | (quant5(g) << 5) | (quant5(b) << 10) | 0x8000;
                                        fb_alpha[o] = 31;
                                    } else if self.trans_id[o] != t.poly_id {
                                        self.trans_id[o] = t.poly_id;
                                        if trans_depth_write {
                                            self.zbuf[o] = z;
                                        }
                                        let dst = if fb[o] & 0x8000 != 0 { fb[o] } else { clear };
                                        let f = alpha * (1.0 / 31.0);
                                        if dst & 0x8000 != 0 {
                                            let d = rgb5(dst & 0x7FFF);
                                            r = r * f + d[0] * (1.0 - f);
                                            g = g * f + d[1] * (1.0 - f);
                                            b = b * f + d[2] * (1.0 - f);
                                            fb_alpha[o] = fb_alpha[o].max(alpha.round().clamp(1.0, 31.0) as u8);
                                        } else {
                                            fb_alpha[o] = alpha.round().clamp(1.0, 31.0) as u8;
                                        }
                                        fb[o] = quant5(r) | (quant5(g) << 5) | (quant5(b) << 10) | 0x8000;
                                    }
                                }
                            }
                        }
                        b0 += db0_dx;
                        b1 += db1_dx;
                        b2 += db2_dx;
                    }
                    b0_row += db0_dy;
                    b1_row += db1_dy;
                    b2_row += db2_dy;
                }
                if !wrote_px {
                    #[cfg(test)]
                    {
                        zero_px += 1;
                        if textured {
                            tex_zero_px += 1;
                        }
                    }
                    if textured && zeropx_log {
                        eprintln!(
                            "    ZEROPX tri={ti} fmt={} addr={:#07x} covered={covered} zfail={zfail} clear={clear_texel}",
                            tex_spec.fmt, tex_spec.base
                        );
                    }
                }
            }
        }
        #[cfg(test)]
        {
            self.last_near_rejected = near_rejected;
            self.last_tex_degenerate = tex_degenerate;
            self.last_tex_zero_px = tex_zero_px;
            self.last_zero_px = zero_px;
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

#[cfg(test)]
fn bump_tex_stat(stats: &mut Vec<(u32, u32, u32, u32)>, tex: u32, pal: u32, opaque: bool) {
    if let Some(e) = stats.iter_mut().find(|e| e.0 == tex && e.1 == pal) {
        if opaque { e.2 += 1; } else { e.3 += 1; }
    } else if stats.len() < 32 {
        stats.push((tex, pal, opaque as u32, !opaque as u32));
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
    #[cfg(test)]
    pub trace_trigger: Option<u8>,
    #[cfg(test)]
    pub boxtest_total: u32,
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
            #[cfg(test)]
            trace_trigger: None,
            #[cfg(test)]
            boxtest_total: 0,
        }
    }
}

impl GxDecoder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn total(&self) -> u64 {
        self.histo.iter().map(|&c| c as u64).sum()
    }

    #[inline]
    fn commit(&mut self, cmd: u8, params: &[u32]) {
        self.histo[(cmd & 0x7F) as usize] = self.histo[(cmd & 0x7F) as usize].wrapping_add(1);
        match cmd {
            0x2A => {
                let fmt = ((params.first().copied().unwrap_or(0) >> 26) & 7) as usize;
                self.tex_fmt_histo[fmt] = self.tex_fmt_histo[fmt].wrapping_add(1);
            }
            0x40 => {
                let prim = (params.first().copied().unwrap_or(0) & 3) as usize;
                self.begin_histo[prim] = self.begin_histo[prim].wrapping_add(1);
            }
            _ => {}
        }
        #[cfg(test)]
        {
            if cmd == 0x70 {
                self.boxtest_total = self.boxtest_total.wrapping_add(1);
            }
            if self.trace_on && self.trace.len() < TRACE_CAP {
                match self.trace_trigger {
                    Some(want) if cmd == want => {
                        self.trace_trigger = None;
                        self.trace.push((cmd, params.to_vec()));
                    }
                    Some(_) => {}
                    None => self.trace.push((cmd, params.to_vec())),
                }
            }
        }
        self.engine.exec(cmd, params);
    }

    #[inline]
    fn fifo_advance(&mut self) {
        while self.fifo_head < self.fifo_len {
            let cmd = self.fifo_cmds[self.fifo_head as usize];
            let need = param_count(cmd).unwrap_or(0) as u8;
            if need == 0 {
                self.fifo_head += 1;
                self.commit(cmd, &[]);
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
                let buf = self.fifo_params;
                self.fifo_plen = 0;
                self.commit(cmd, &buf[..plen]);
                self.fifo_advance();
            }
            return;
        }
        if val == 0 {
            self.commit(0x00, &[]);
            return;
        }
        self.fifo_head = 0;
        self.fifo_len = 0;
        for i in 0..4 {
            let cmd = ((val >> (8 * i)) & 0xFF) as u8;
            if cmd == 0 {
                continue;
            }
            if param_count(cmd).is_none() {
                self.unknown_cmds = self.unknown_cmds.wrapping_add(1);
                continue;
            }
            self.fifo_cmds[self.fifo_len as usize] = cmd;
            self.fifo_len += 1;
        }
        self.fifo_advance();
    }

    pub fn push_port_word(&mut self, cmd: u8, val: u32) {
        let need = match param_count(cmd) {
            Some(n) => n as u8,
            None => {
                self.unknown_cmds = self.unknown_cmds.wrapping_add(1);
                return;
            }
        };
        if need == 0 {
            self.commit(cmd, &[]);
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
            let buf = self.port_params;
            self.port_plen = 0;
            self.commit(cmd, &buf[..plen]);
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
        } else {
            self.prepare_front();
            if let Some(job) = self.back_job.take() {
                let view = job.tex_snap.view();
                self.rasterize(&job.tris, &view, job.state, false);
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
        snap_fixed_vec(v, &mut self.zbuf, FB_PIXELS);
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
        deferred_test_swap(&mut eager, &vram, true);
        deferred_test_swap(&mut deferred, &vram, false);
        vram.banks[0].data[..32].fill(0x22);
        vram.banks[4].data[4..6].copy_from_slice(&0x03FFu16.to_le_bytes());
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
}
