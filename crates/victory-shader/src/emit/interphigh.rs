//! `VICTORY_INTERP_HIGH_HALF`: 16-bit pixel interpolation (`v_interp_p2_f16`)
//! into the HIGH half (`op_sel[3]`) with `omod` and `clamp`.

use crate::emit::bitcode::Attr;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InterpHigh {
    Off,
    Live,
}

pub fn interp_high_half() -> InterpHigh {
    static MODE: std::sync::OnceLock<InterpHigh> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_INTERP_HIGH_HALF").as_deref() {
        Ok("0") | Ok("off") => InterpHigh::Off,
        _ => InterpHigh::Live,
    })
}

pub(super) fn f16_clamp_f32(
    s: &mut super::shader::Shader,
    block: usize,
    f: super::bitcode::V,
) -> super::bitcode::V {
    let f32t = s.t.f32;
    let zero = s.m.f32(0.0f32.to_bits());
    let one = s.m.f32(1.0f32.to_bits());
    let f = s.op(block, "fmax", Attr::ReadNone, f32t, 35, &[f, zero]);
    s.op(block, "fmin", Attr::ReadNone, f32t, 36, &[f, one])
}
