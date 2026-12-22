//! Nintendo DS cartridge backup chip (AUXSPI bus, 0x040001A0/0x040001A2).
//! Supports SPI FLASH (M45PE20/40/80), SPI EEPROM (512B/8KB/64KB/128KB), and FRAM (32KB).

use crate::snapshot::{snap_bytes, snap_enum, Snap, Visitor};
use std::path::Path;

/// Hard ceiling on any backup allocation (independent of ROM / disk size).
pub const MAX_BACKUP_BYTES: usize = 1024 * 1024;

const PAGE_BYTES: u32 = 256;
const SECTOR_BYTES: u32 = 64 * 1024;
const WIP_POLLS: u8 = 2;

/// Cartridge save chip variant on the AUXSPI bus.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum BackupKind {
    #[default]
    None,
    Flash256K,
    Flash512K,
    Flash1M,
    Eeprom512B,
    Eeprom8K,
    Eeprom64K,
    Eeprom128K,
    Fram32K,
}

impl BackupKind {
    pub const fn size_bytes(self) -> usize {
        match self {
            BackupKind::None => 0,
            BackupKind::Eeprom512B => 512,
            BackupKind::Eeprom8K => 8 * 1024,
            BackupKind::Fram32K => 32 * 1024,
            BackupKind::Eeprom64K => 64 * 1024,
            BackupKind::Eeprom128K => 128 * 1024,
            BackupKind::Flash256K => 256 * 1024,
            BackupKind::Flash512K => 512 * 1024,
            BackupKind::Flash1M => 1024 * 1024,
        }
    }

    const fn is_flash(self) -> bool {
        matches!(self, BackupKind::Flash256K | BackupKind::Flash512K | BackupKind::Flash1M)
    }

    const fn addr_bytes(self) -> u32 {
        match self {
            BackupKind::Eeprom512B => 1,
            BackupKind::Eeprom8K | BackupKind::Eeprom64K | BackupKind::Fram32K => 2,
            _ => 3,
        }
    }

    const fn page_bytes(self) -> u32 {
        match self {
            BackupKind::Eeprom512B => 16,
            BackupKind::Eeprom8K => 32,
            BackupKind::Eeprom64K => 128,
            BackupKind::Fram32K => 32 * 1024,
            _ => PAGE_BYTES,
        }
    }

    const fn jedec_capacity(self) -> u8 {
        match self {
            BackupKind::Flash256K => 0x12,
            BackupKind::Flash512K => 0x13,
            BackupKind::Flash1M => 0x14,
            _ => 0x00,
        }
    }

    fn to_u8(self) -> u8 {
        match self {
            BackupKind::None => 0,
            BackupKind::Flash256K => 1,
            BackupKind::Flash512K => 2,
            BackupKind::Flash1M => 3,
            BackupKind::Eeprom512B => 4,
            BackupKind::Eeprom8K => 5,
            BackupKind::Eeprom64K => 6,
            BackupKind::Eeprom128K => 7,
            BackupKind::Fram32K => 8,
        }
    }

    fn from_u8(v: u8) -> Option<Self> {
        Some(match v {
            0 => BackupKind::None,
            1 => BackupKind::Flash256K,
            2 => BackupKind::Flash512K,
            3 => BackupKind::Flash1M,
            4 => BackupKind::Eeprom512B,
            5 => BackupKind::Eeprom8K,
            6 => BackupKind::Eeprom64K,
            7 => BackupKind::Eeprom128K,
            8 => BackupKind::Fram32K,
            _ => return None,
        })
    }
}

/// Select the backup device from the 4-byte cartridge gamecode at header 0x0C.
/// Defaults to `Flash512K` for unknown titles so saves never silently truncate.
pub fn backup_kind_for_gamecode(gamecode: &[u8]) -> BackupKind {
    if gamecode.len() < 3 {
        return BackupKind::Flash512K;
    }
    match &gamecode[..3] {
        // Common 64 KB EEPROM titles (NSMB, Mario Kart DS, Kirby, Zelda PH/ST, etc.).
        b"A2D" | b"AMC" | b"AKW" | b"AZE" | b"BKI" | b"A2Y" | b"YR9" => BackupKind::Eeprom64K,
        // Common 8 KB EEPROM titles (Super Mario 64 DS, Meteos, Yoshi Touch & Go).
        b"ASM" | b"AYI" | b"AMQ" => BackupKind::Eeprom8K,
        // Common 512 B EEPROM titles (Polarium, Zoo Keeper).
        b"APT" | b"AZK" => BackupKind::Eeprom512B,
        // Common 256 KB Flash titles (Animal Crossing WW, Castlevania DoS/PoR).
        b"ADM" | b"ACV" | b"ACB" => BackupKind::Flash256K,
        // Common 1 MB Flash titles (Pokemon B/W/B2/W2, WarioWare DIY, Art Academy).
        b"IRB" | b"IRA" | b"IRE" | b"IRD" | b"UOR" => BackupKind::Flash1M,
        _ => BackupKind::Flash512K,
    }
}

/// Census slot names, parallel to [`NdsBackup::cmd_counts`].
pub const CMD_LABELS: [&str; 8] = ["READ", "RDSR", "WREN", "WRDI", "PP", "PW", "SE", "other"];

fn cmd_slot(cmd: u8) -> usize {
    match cmd {
        0x03 | 0x0B => 0,
        0x05 => 1,
        0x06 => 2,
        0x04 => 3,
        0x02 => 4,
        0x0A => 5,
        0xD8 | 0xDB => 6,
        _ => 7,
    }
}

/// Unified SPI save chip (FLASH / EEPROM / FRAM) on the AUXSPI bus.
#[derive(Clone, Default)]
pub struct NdsBackup {
    kind: BackupKind,
    data: Vec<u8>,
    dirty: bool,
    cmd: Option<u8>,
    idx: u32,
    addr: u32,
    wel: bool,
    wip_polls: u8,
    deep_sleep: bool,
    /// Pending erase `(start, span)` executed on `deselect()` only when `idx == 3`.
    pending_erase: Option<(u32, u32)>,
    launched: bool,
    pub last_out: u8,
    pub cmd_counts: [u32; 8],
}

impl NdsBackup {
    pub fn new(kind: BackupKind) -> Self {
        let size = kind.size_bytes().min(MAX_BACKUP_BYTES);
        Self {
            kind,
            data: vec![0xFF; size],
            ..Default::default()
        }
    }

    pub fn kind(&self) -> BackupKind {
        self.kind
    }

    pub fn is_present(&self) -> bool {
        !self.data.is_empty()
    }

    pub fn is_dirty(&self) -> bool {
        self.dirty
    }

    pub(crate) fn mark_dirty(&mut self) {
        self.dirty = self.is_present();
    }

    pub fn data(&self) -> &[u8] {
        &self.data
    }

    pub fn deselect(&mut self) {
        if let Some((start, span)) = self.pending_erase.take() {
            if self.idx == 3 && self.wel {
                self.erase_range(start, span);
                self.launched = true;
            }
        }
        if self.launched {
            self.wip_polls = if self.kind == BackupKind::Fram32K { 0 } else { WIP_POLLS };
            self.wel = false;
        }
        self.cmd = None;
        self.idx = 0;
        self.addr = 0;
        self.launched = false;
    }

    pub fn transfer(&mut self, val: u8) -> u8 {
        if self.data.is_empty() {
            self.last_out = 0xFF;
            return 0xFF;
        }
        let addr_len = self.kind.addr_bytes();
        let out = match self.cmd {
            // Wake from deep power-down only on RES (0xAB).
            None if self.deep_sleep => {
                if val == 0xAB {
                    self.cmd = Some(0xAB);
                    self.deep_sleep = false;
                    self.idx = 0;
                }
                0x00
            }
            // Ignore settling 0x00 prefix byte before a real command.
            None if val == 0x00 => 0x00,
            None => {
                self.cmd = Some(val);
                let slot = cmd_slot(val);
                self.cmd_counts[slot] = self.cmd_counts[slot].saturating_add(1);
                self.idx = 0;
                self.addr = 0;
                self.pending_erase = None;
                match val {
                    0x06 => self.wel = true,
                    0x04 => self.wel = false,
                    0xB9 if self.kind.is_flash() => self.deep_sleep = true,
                    // 512B EEPROM carries A8 in command bit 3 (0x0B = read upper, 0x0A = write upper).
                    0x0B | 0x0A if self.kind == BackupKind::Eeprom512B => self.addr = 1,
                    _ => {}
                }
                0x00
            }
            // RDSR: bit 0 = WIP, bit 1 = WEL.
            Some(0x05) => {
                let mut status = 0u8;
                if self.wip_polls > 0 {
                    status |= 0x01;
                    self.wip_polls -= 1;
                }
                if self.wel {
                    status |= 0x02;
                }
                status
            }
            Some(0x01) => 0x00, // WRSR (accepted)
            // RDID (JEDEC): ST M45PExx flash only; EEPROM/FRAM float high.
            Some(0x9F) => {
                if !self.kind.is_flash() {
                    0xFF
                } else {
                    self.idx += 1;
                    match self.idx {
                        1 => 0x20,
                        2 => 0x40,
                        3 => self.kind.jedec_capacity(),
                        _ => 0x00,
                    }
                }
            }
            // RES: 3 dummy bytes then electronic signature (flash only).
            Some(0xAB) => {
                if !self.kind.is_flash() {
                    0xFF
                } else {
                    self.idx += 1;
                    if self.idx <= 3 { 0x00 } else { self.kind.jedec_capacity() }
                }
            }
            // READ (0x03) and EEPROM-512B upper-half READ (0x0B).
            Some(0x03) => self.handle_read(val, addr_len, false),
            Some(0x0B) if self.kind == BackupKind::Eeprom512B => self.handle_read(val, 1, false),
            // FAST_READ (0x0B on Flash): 3 addr bytes + 1 dummy byte + data stream.
            Some(0x0B) => self.handle_read(val, addr_len, true),
            // PW (0x0A) / PP (0x02) on Flash; WRITE (0x02 / 0x0A) on EEPROM/FRAM.
            Some(cmd @ (0x0A | 0x02)) => {
                self.idx += 1;
                if self.idx <= addr_len {
                    self.addr = (self.addr << 8) | u32::from(val);
                } else if self.wel {
                    let overwrite = !self.kind.is_flash() || cmd == 0x0A;
                    self.program_at(self.addr, val, overwrite);
                    self.launched = true;
                    let page = self.kind.page_bytes();
                    let page_base = self.addr - self.addr % page;
                    self.addr = page_base + (self.addr + 1) % page;
                }
                0x00
            }
            // PE (0xDB, 256 B) / SE (0xD8, 64 KiB): latch on byte 3, execute in `deselect()`.
            Some(cmd @ (0xDB | 0xD8)) if self.kind.is_flash() => {
                self.idx += 1;
                if self.idx <= 3 {
                    self.addr = (self.addr << 8) | u32::from(val);
                    if self.idx == 3 && self.wel {
                        let span = if cmd == 0xDB { PAGE_BYTES } else { SECTOR_BYTES };
                        self.pending_erase = Some((self.addr - self.addr % span, span));
                    } else {
                        self.pending_erase = None;
                    }
                } else {
                    self.pending_erase = None;
                }
                0x00
            }
            Some(_) => 0x00,
        };
        self.last_out = out;
        out
    }

    #[inline]
    fn handle_read(&mut self, val: u8, addr_len: u32, dummy_byte: bool) -> u8 {
        self.idx += 1;
        if self.idx <= addr_len {
            self.addr = (self.addr << 8) | u32::from(val);
            0x00
        } else if dummy_byte && self.idx == addr_len + 1 {
            0x00
        } else {
            let b = self.read_at(self.addr);
            self.addr = self.addr.wrapping_add(1);
            b
        }
    }

    #[inline]
    fn read_at(&self, addr: u32) -> u8 {
        self.data[(addr as usize) % self.data.len()]
    }

    fn program_at(&mut self, addr: u32, val: u8, overwrite: bool) {
        let len = self.data.len();
        let i = (addr as usize) % len;
        let new = if overwrite { val } else { self.data[i] & val };
        if self.data[i] != new {
            self.data[i] = new;
            self.dirty = true;
        }
    }

    fn erase_range(&mut self, start: u32, len: u32) {
        let size = self.data.len();
        for i in 0..len as usize {
            let idx = (start as usize + i) % size;
            if self.data[idx] != 0xFF {
                self.data[idx] = 0xFF;
                self.dirty = true;
            }
        }
    }

    pub fn save_to_disk(&mut self, rom_path: &Path, base_dir: &Path) -> Result<(), String> {
        if self.data.is_empty() {
            return Ok(());
        }
        crate::rom::write_battery_file(rom_path, base_dir, &self.data)?;
        self.dirty = false;
        Ok(())
    }

    pub fn load_from_disk(&mut self, rom_path: &Path, base_dir: &Path) -> Result<(), String> {
        if self.data.is_empty() {
            return Ok(());
        }
        if crate::rom::read_battery_file(rom_path, base_dir, &mut self.data)? {
            self.dirty = false;
        }
        Ok(())
    }
}

impl Snap for NdsBackup {
    fn snap(&mut self, v: &mut dyn Visitor) {
        let live = self.kind;
        snap_enum(v, &mut self.kind, BackupKind::to_u8, BackupKind::from_u8);
        if v.loading() && self.kind != live {
            self.kind = live;
            v.fail("snapshot names a different backup device");
            return;
        }
        snap_bytes(v, &mut self.data, self.kind.size_bytes(), "backup chip size mismatch");
        self.dirty.snap(v);
        self.cmd.snap(v);
        self.idx.snap(v);
        self.addr.snap(v);
        self.wel.snap(v);
        self.wip_polls.snap(v);
        self.deep_sleep.snap(v);
        self.pending_erase.snap(v);
        self.launched.snap(v);
        self.last_out.snap(v);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn txn(chip: &mut NdsBackup, cmd: u8, rest: &[u8]) -> Vec<u8> {
        chip.transfer(cmd);
        let out = rest.iter().map(|&b| chip.transfer(b)).collect();
        chip.deselect();
        out
    }

    fn chip() -> NdsBackup {
        NdsBackup::new(BackupKind::Flash512K)
    }

    #[test]
    fn flash_core_ops_and_deselect_erase() {
        let mut c = chip();
        assert_eq!(c.data().len(), 512 * 1024);
        assert!(c.data().iter().all(|&b| b == 0xFF));
        // WREN/WRDI
        txn(&mut c, 0x06, &[]);
        assert_eq!(txn(&mut c, 0x05, &[0])[0] & 0x02, 0x02);
        txn(&mut c, 0x04, &[]);
        assert_eq!(txn(&mut c, 0x05, &[0])[0] & 0x02, 0x00);
        // PW stores verbatim and preserves rest of page; sets WIP then clears WEL.
        txn(&mut c, 0x06, &[]);
        txn(&mut c, 0x0A, &[0x00, 0x12, 0x34, 0xDE, 0xAD, 0xBE, 0xEF]);
        let s: Vec<u8> = (0..(WIP_POLLS as usize + 1)).map(|_| txn(&mut c, 0x05, &[0])[0]).collect();
        assert_eq!(s[0] & 0x01, 0x01);
        assert_eq!(s[WIP_POLLS as usize] & 0x03, 0x00);
        assert_eq!(&txn(&mut c, 0x03, &[0x00, 0x12, 0x34, 0, 0, 0, 0])[3..], &[0xDE, 0xAD, 0xBE, 0xEF]);
        // FAST_READ (0x0B) uses 1 dummy byte after 3 addr bytes.
        assert_eq!(&txn(&mut c, 0x0B, &[0x00, 0x12, 0x34, 0, 0, 0])[4..], &[0xDE, 0xAD]);
        // PP only clears bits and wraps within 256-byte page.
        txn(&mut c, 0x06, &[]);
        txn(&mut c, 0x02, &[0x00, 0x00, 0x00, 0xF0]);
        txn(&mut c, 0x06, &[]);
        txn(&mut c, 0x02, &[0x00, 0x00, 0x00, 0x3C]);
        assert_eq!(c.data()[0], 0x30);
        txn(&mut c, 0x06, &[]);
        txn(&mut c, 0x0A, &[0x00, 0x00, 0xFF, 0x11, 0x22]);
        assert_eq!(c.data()[0xFF], 0x11);
        assert_eq!(c.data()[0x00], 0x22);
        // Trailing byte rejects erase on deselect.
        txn(&mut c, 0x06, &[]);
        txn(&mut c, 0xDB, &[0x00, 0x00, 0x00, 0x00]);
        assert_eq!(c.data()[0x00], 0x22, "extra byte must abort PE");
        // Exact 3-byte SE clears 64 KB sector on deselect.
        txn(&mut c, 0x06, &[]);
        txn(&mut c, 0xD8, &[0x00, 0x00, 0x00]);
        assert_eq!(c.data()[0x00], 0xFF);
        assert_eq!(c.data()[0x001234], 0xFF);
        // RDID + RES + deep power-down.
        assert_eq!(txn(&mut c, 0x9F, &[0, 0, 0]), vec![0x20, 0x40, 0x13]);
        txn(&mut c, 0xB9, &[]);
        assert_eq!(txn(&mut c, 0x9F, &[0, 0, 0]), vec![0, 0, 0], "asleep");
        assert_eq!(txn(&mut c, 0xAB, &[0, 0, 0, 0])[3], 0x13, "RES wakes & returns ID");
        assert_eq!(txn(&mut c, 0x9F, &[0, 0, 0]), vec![0x20, 0x40, 0x13]);
    }

    #[test]
    fn eeprom_512b_64k_128k_and_fram_round_trip() {
        // 512B EEPROM: A8 in command bit 3.
        let mut e512 = NdsBackup::new(BackupKind::Eeprom512B);
        txn(&mut e512, 0x06, &[]);
        txn(&mut e512, 0x0A, &[0x10, 0xCA, 0xFE]); // addr 0x110
        assert_eq!(&txn(&mut e512, 0x0B, &[0x10, 0, 0])[1..], &[0xCA, 0xFE]);
        assert_eq!(e512.data()[0x10], 0xFF);
        // 64K EEPROM: 2-byte address, 128-byte page wrap.
        let mut e64 = NdsBackup::new(BackupKind::Eeprom64K);
        txn(&mut e64, 0x06, &[]);
        txn(&mut e64, 0x02, &[0x01, 0x7F, 0xAA, 0xBB]);
        assert_eq!(e64.data()[0x017F], 0xAA);
        assert_eq!(e64.data()[0x0100], 0xBB);
        assert_eq!(&txn(&mut e64, 0x03, &[0x01, 0x7F, 0])[2..], &[0xAA]);
        // 128K EEPROM: 3-byte address.
        let mut e128 = NdsBackup::new(BackupKind::Eeprom128K);
        txn(&mut e128, 0x06, &[]);
        txn(&mut e128, 0x02, &[0x01, 0x20, 0x00, 0x42]);
        assert_eq!(&txn(&mut e128, 0x03, &[0x01, 0x20, 0x00, 0])[3..], &[0x42]);
        // FRAM: instant write (no WIP).
        let mut fram = NdsBackup::new(BackupKind::Fram32K);
        txn(&mut fram, 0x06, &[]);
        txn(&mut fram, 0x02, &[0x00, 0x10, 0x99]);
        assert_eq!(txn(&mut fram, 0x05, &[0])[0] & 0x01, 0x00);
        assert_eq!(fram.data()[0x10], 0x99);
    }

    #[test]
    fn leading_zero_wrap_absent_disk_and_gamecode() {
        let mut c = chip();
        txn(&mut c, 0x06, &[]);
        let plain = txn(&mut c, 0x05, &[0]);
        let prefixed = txn(&mut c, 0x00, &[0x05, 0]);
        assert_eq!(prefixed[1], plain[0]);
        // Refused write without WEL does not arm WIP.
        let mut c2 = chip();
        txn(&mut c2, 0x0A, &[0, 0, 0, 0x42]);
        assert_eq!(c2.data()[0], 0xFF);
        assert_eq!(txn(&mut c2, 0x05, &[0])[0] & 1, 0);
        // Wrap at end of chip.
        let mut c256 = NdsBackup::new(BackupKind::Flash256K);
        txn(&mut c256, 0x06, &[]);
        txn(&mut c256, 0x0A, &[0, 0, 0, 0x7E]);
        assert_eq!(txn(&mut c256, 0x03, &[0x03, 0xFF, 0xFF, 0, 0])[4], 0x7E);
        // Absent chip floats high.
        let mut absent = NdsBackup::new(BackupKind::None);
        assert_eq!(txn(&mut absent, 0x9F, &[0, 0, 0]), vec![0xFF, 0xFF, 0xFF]);
        // Disk round-trip.
        let dir = std::env::temp_dir().join("emu_nds_backup_disk_test");
        let _ = std::fs::create_dir_all(&dir);
        let rom = dir.join("Cartridge.nds");
        let sav = dir.join("Cartridge.sav");
        let _ = std::fs::remove_file(&sav);
        txn(&mut c, 0x06, &[]);
        txn(&mut c, 0x0A, &[0x01, 0x23, 0x45, 0xC0, 0xFF, 0xEE]);
        c.save_to_disk(&rom, &dir).unwrap();
        assert!(!c.is_dirty());
        let mut restored = chip();
        restored.load_from_disk(&rom, &dir).unwrap();
        assert_eq!(&txn(&mut restored, 0x03, &[0x01, 0x23, 0x45, 0, 0, 0])[3..], &[0xC0, 0xFF, 0xEE]);
        let _ = std::fs::remove_file(&sav);
        // Gamecode lookup.
        assert_eq!(backup_kind_for_gamecode(b"IPGE"), BackupKind::Flash512K);
        assert_eq!(backup_kind_for_gamecode(b"A2DE"), BackupKind::Eeprom64K);
        assert_eq!(backup_kind_for_gamecode(b"ASME"), BackupKind::Eeprom8K);
        assert_eq!(backup_kind_for_gamecode(b"IRBO"), BackupKind::Flash1M);
    }
}
