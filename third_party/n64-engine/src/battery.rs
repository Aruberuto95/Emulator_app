//! A single atomic cartridge file includes EEPROM, SRAM/Flash and controller
//! paks. Legacy N64SAVE1 containers and raw cartridge saves remain readable.
use crate::{
    snapshot::validate_saves,
    storage::{Save, SaveTypes, Saves},
    Engine, MAX_BATTERY_BYTES,
};
use sha2::{Digest, Sha256};

const MAGIC: &[u8; 8] = b"N64SAVE1";

// Previous N64SAVE1 layout retained only for backward-compatible loading.
#[derive(serde::Deserialize)]
struct LegacyRomSave {
    _data: std::collections::HashMap<u32, u8>,
    _written: bool,
}
#[derive(serde::Deserialize)]
struct LegacySaves {
    eeprom: Save,
    sram: Save,
    flash: Save,
    mempak: Save,
    _sdcard: Save,
    _romsave: LegacyRomSave,
    _write_to_disk: bool,
}

impl Engine {
    pub fn battery_data(&self) -> Result<Vec<u8>, String> {
        let payload =
            postcard::to_stdvec(&self.device.ui.storage.saves).map_err(|e| e.to_string())?;
        if payload.len() > MAX_BATTERY_BYTES - 40 {
            return Err("N64 battery exceeds size limit".into());
        }
        let mut data = Vec::with_capacity(40 + payload.len());
        data.extend_from_slice(MAGIC);
        data.extend_from_slice(&Sha256::digest(&payload));
        data.extend_from_slice(&payload);
        Ok(data)
    }
    pub fn battery_dirty(&self) -> bool {
        let s = &self.device.ui.storage.saves;
        s.eeprom.written || s.sram.written || s.flash.written || s.mempak.written
    }
    pub fn battery_clean(&mut self) {
        let s = &mut self.device.ui.storage.saves;
        for save in [&mut s.eeprom, &mut s.sram, &mut s.flash, &mut s.mempak] {
            save.written = false;
        }
    }
    pub fn load_battery(&mut self, bytes: &[u8]) -> Result<(), String> {
        let mut next = Saves::default();
        if bytes.len() >= 40 && bytes.len() <= MAX_BATTERY_BYTES && &bytes[..8] == MAGIC {
            let payload = &bytes[40..];
            if bytes[8..40] != Sha256::digest(payload)[..] {
                return Err("Corrupt N64 battery checksum".into());
            }
            if let Ok((saved, tail)) = postcard::take_from_bytes::<Saves>(payload)
                && tail.is_empty()
            {
                next = saved;
            } else {
                let (legacy, tail) =
                    postcard::take_from_bytes::<LegacySaves>(payload).map_err(|e| e.to_string())?;
                if !tail.is_empty() {
                    return Err("Trailing N64 battery data".into());
                }
                if legacy._sdcard.data.len() > 64 * 1024 * 1024 {
                    return Err("Invalid N64 save-memory size".into());
                }
                next = Saves {
                    eeprom: legacy.eeprom,
                    sram: legacy.sram,
                    flash: legacy.flash,
                    mempak: legacy.mempak,
                };
            }
        } else {
            let types = &self.device.ui.storage.save_type;
            if (bytes.len() == 512 && types.contains(&SaveTypes::Eeprom4k))
                || (bytes.len() == 2048
                    && (types.contains(&SaveTypes::Eeprom4k)
                        || types.contains(&SaveTypes::Eeprom16k)))
            {
                next.eeprom.data = bytes.to_vec();
                next.eeprom.data.resize(2048, 0xff);
            } else if bytes.len() == 32768 && types.contains(&SaveTypes::Sram) {
                next.sram.data = bytes.to_vec();
            } else if bytes.len() == 131072 && types.contains(&SaveTypes::Flash) {
                next.flash.data = bytes.to_vec();
            } else {
                return Err("Invalid N64 battery format or size".into());
            }
        }
        validate_saves(&next)?;
        self.device.ui.storage.saves = next;
        self.battery_clean();
        Ok(())
    }
}
