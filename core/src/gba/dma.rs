#[inline]
fn write_u32_byte(dst: &mut u32, byte_offset: u32, value: u8) {
    let shift = (byte_offset & 3) * 8;
    *dst = (*dst & !(0xFF << shift)) | ((value as u32) << shift);
}

#[derive(Clone, Copy, Debug)]
pub struct DmaChannel {
    pub sad: u32,
    pub dad: u32,
    pub count: u32,
    pub control: u16,

    pub cur_src: u32,
    pub cur_dest: u32,
    pub cur_count: u32,
    pub active: bool,
}

impl Default for DmaChannel {
    fn default() -> Self {
        Self::new()
    }
}

impl DmaChannel {
    pub fn new() -> Self {
        Self {
            sad: 0,
            dad: 0,
            count: 0,
            control: 0,
            cur_src: 0,
            cur_dest: 0,
            cur_count: 0,
            active: false,
        }
    }

    /// Resolve hardware word/halfword count (`0` means `0x10000` on DMA3, `0x4000` on DMA0..2).
    #[inline]
    pub fn effective_count(&self, ch: usize) -> u32 {
        let mask = if ch == 3 { 0xFFFF } else { 0x3FFF };
        let masked = self.count & mask;
        if masked == 0 {
            mask + 1
        } else {
            masked
        }
    }

    #[inline]
    pub fn write_sad(&mut self, byte_offset: u32, value: u8) {
        write_u32_byte(&mut self.sad, byte_offset, value);
    }

    #[inline]
    pub fn write_dad(&mut self, byte_offset: u32, value: u8) {
        write_u32_byte(&mut self.dad, byte_offset, value);
    }

    #[inline]
    pub fn write_count(&mut self, byte_offset: u32, value: u8) {
        write_u32_byte(&mut self.count, byte_offset, value);
    }

    pub fn write_control(&mut self, byte_offset: u32, value: u8) {
        self.write_control_for(0, byte_offset, value);
    }

    /// Write DMAxCNT_H with channel-specific width/count masking.
    pub fn write_control_for(&mut self, ch: usize, byte_offset: u32, value: u8) {
        let shift = (byte_offset & 1) * 8;
        let new_ctrl = (self.control & !(0xFF << shift)) | ((value as u16) << shift);
        let was_enabled = (self.control & 0x8000) != 0;
        let is_enabled = (new_ctrl & 0x8000) != 0;
        self.control = new_ctrl;

        if is_enabled && !was_enabled {
            let src_mask = if ch == 0 { 0x07FF_FFFF } else { 0x0FFF_FFFF };
            let dst_mask = if ch == 3 { 0x0FFF_FFFF } else { 0x07FF_FFFF };
            self.cur_src = self.sad & src_mask;
            self.cur_dest = self.dad & dst_mask;
            self.cur_count = self.effective_count(ch);
            self.active = true;
        } else if !is_enabled {
            self.active = false;
        }
    }
}

pub struct GbaDma {
    pub channels: [DmaChannel; 4],
}

impl Default for GbaDma {
    fn default() -> Self {
        Self::new()
    }
}

impl GbaDma {
    pub fn new() -> Self {
        Self {
            channels: [DmaChannel::new(); 4],
        }
    }
}
