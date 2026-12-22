use crate::device;
use serde::de::{Deserialize, Deserializer, SeqAccess, Visitor};
use serde::ser::{Serialize, SerializeSeq, Serializer};
use std::arch::x86_64::*;

struct M128iArrayVisitor<const N: usize>;

impl<'de, const N: usize> Visitor<'de> for M128iArrayVisitor<N> {
    type Value = [__m128i; N];
    fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(formatter, "an array of {N} 128-bit integers")
    }
    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        let mut arr = [device::zero_m128i(); N];
        for (index, item) in arr.iter_mut().enumerate() {
            let value = seq
                .next_element::<u128>()?
                .ok_or_else(|| serde::de::Error::invalid_length(index, &self))?;
            *item = unsafe { std::mem::transmute::<u128, __m128i>(value) };
        }
        Ok(arr)
    }
}

pub fn deserialize_m128i_array<'de, D: Deserializer<'de>, const N: usize>(
    deserializer: D,
) -> Result<[__m128i; N], D::Error> {
    deserializer.deserialize_seq(M128iArrayVisitor)
}

pub fn serialize_m128i<S: Serializer>(data: &__m128i, serializer: S) -> Result<S::Ok, S::Error> {
    unsafe { std::mem::transmute::<__m128i, u128>(*data) }.serialize(serializer)
}

pub fn deserialize_m128i<'de, D: Deserializer<'de>>(deserializer: D) -> Result<__m128i, D::Error> {
    let bytes = u128::deserialize(deserializer)?;
    Ok(unsafe { std::mem::transmute::<u128, __m128i>(bytes) })
}

pub fn serialize_m128i_array<S: Serializer>(
    value: &[__m128i],
    serializer: S,
) -> Result<S::Ok, S::Error> {
    let mut seq = serializer.serialize_seq(Some(value.len()))?;
    for item in value {
        seq.serialize_element(&unsafe { std::mem::transmute::<__m128i, u128>(*item) })?;
    }
    seq.end()
}

pub fn default_pak_handler() -> fn(&mut device::Device, usize, u16, usize, usize) {
    device::controller::mempak::read
}

pub fn default_instructions<const N: usize>() -> [fn(&mut device::Device, u32); N] {
    [device::cop0::reserved; N]
}

fn boxed_array<T: Copy, const N: usize>(value: T) -> Box<[T; N]> {
    vec![value; N]
        .into_boxed_slice()
        .try_into()
        .unwrap_or_else(|_| unreachable!())
}

pub fn default_memory_read_fast(
) -> Box<[fn(&device::Device, u64, device::memory::AccessSize) -> u32; 0x2000]> {
    boxed_array(device::unmapped::read_mem_fast)
}

pub fn default_memory_read(
) -> Box<[fn(&mut device::Device, u64, device::memory::AccessSize) -> u32; 0x2000]> {
    boxed_array(device::unmapped::read_mem)
}

pub fn default_memory_write() -> Box<[fn(&mut device::Device, u64, u32, u32); 0x2000]> {
    boxed_array(device::unmapped::write_mem)
}

pub fn default_tlb_lut() -> Box<[device::tlb::TlbLut; 0x100000]> {
    boxed_array(device::tlb::TlbLut(0))
}

pub fn default_rsp_instructions_fn() -> [unsafe fn(&mut device::Device, u32); 64] {
    [device::rsp_su_instructions::reserved; 64]
}

pub fn default_rsp_regimm_fn() -> [unsafe fn(&mut device::Device, u32); 32] {
    [device::rsp_su_instructions::reserved; 32]
}

pub fn default_rsp_instructions() -> [device::rsp_cpu::Instructions; 0x1000 / 4] {
    [device::rsp_cpu::Instructions {
        func: device::rsp_su_instructions::reserved,
        opcode: 0,
        is_vu: false,
    }; 0x1000 / 4]
}
