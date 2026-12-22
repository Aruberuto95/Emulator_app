#[derive(PartialEq, Copy, Clone)]
pub enum SaveTypes {
    Eeprom4k,
    Eeprom16k,
    Sram,
    Flash,
}

#[derive(Default, serde::Serialize, serde::Deserialize)]
pub struct Save {
    pub data: Vec<u8>,
    pub written: bool,
}

#[derive(Default, serde::Serialize, serde::Deserialize)]
pub struct Saves {
    pub eeprom: Save,
    pub sram: Save,
    pub flash: Save,
    pub mempak: Save,
}

pub fn get_save_type(rom: &[u8], game_id: &str) -> Result<Vec<SaveTypes>, String> {
    if rom.len() >= 0x40 && rom[0x3C..0x3E] == *b"ED" {
        return match rom[0x3F] >> 4 {
            0 => Ok(vec![]),
            1 => Ok(vec![SaveTypes::Eeprom4k]),
            2 => Ok(vec![SaveTypes::Eeprom16k]),
            3 => Ok(vec![SaveTypes::Sram]),
            5 => Ok(vec![SaveTypes::Flash]),
            kind => Err(format!("Unsupported ROM header save type: {kind}")),
        };
    }
    Ok(match game_id {
        "NB7" | "NGT" | "NFU" | "NCW" | "NCZ" | "ND6" | "NDO" | "ND2" | "N3D" | "NMX" | "NGC"
        | "NIM" | "NNB" | "NMV" | "NM8" | "NEV" | "NPP" | "NUB" | "NPD" | "NRZ" | "NR7" | "NEP"
        | "NYS" => vec![SaveTypes::Eeprom16k],
        "NCC" | "NDA" | "NAF" | "NJF" | "NKJ" | "NZS" | "NM6" | "NCK" | "NMQ" | "NPN" | "NPF"
        | "NPO" | "CP2" | "NP3" | "NRH" | "NSQ" | "NT9" | "NW4" | "NDP" => vec![SaveTypes::Flash],
        "NPQ" => vec![],
        _ => vec![SaveTypes::Eeprom4k, SaveTypes::Sram, SaveTypes::Flash],
    })
}
