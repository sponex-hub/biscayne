//! DXR 1.1 inline RayQuery lowering (`VICTORY_DXR=1`).
//!
//! Provides the DXIL `dx.op.*` emitters for `allocateRayQuery`,
//! `rayQuery_TraceRayInline`, `rayQuery_Proceed`, `rayQuery_Abort`,
//! `CommittedStatus`, `CommittedRayT`, `CommittedTriangleFrontFace`,
//! `CommittedBarycentrics` / `CandidateBarycentrics`, and `committed_corners`.

#![allow(dead_code)]

use super::{Attr, Bin, Lower, V, flags};

/// Skip procedural primitives on `TraceRayInline` when translating triangle-only
/// console BVH traversals.
pub const RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES: u32 = 0x200;
/// Maximum `rayQuery_Proceed` iterations before calling `rayQuery_Abort`.
pub const RAY_QUERY_PROCEED_CAP: u32 = 4095;
/// `COMMITTED_TRIANGLE_HIT` status returned by `CommittedStatus`.
pub const COMMITTED_TRIANGLE_HIT: u32 = 1;
/// Vertex corner order matching `(v1 - v0) x (v2 - v0)`.
pub const CORNERS: [u32; 3] = [1, 0, 2];

/// Whether DXR 1.1 inline RayQuery lowering is enabled (`VICTORY_DXR=1`).
pub fn dxr_enabled() -> bool {
    std::env::var_os("VICTORY_DXR").is_some_and(|v| v == "1")
}

impl<'a> Lower<'a> {
    /// `dx.op.allocateRayQuery` (op 178): allocates an inline `RayQuery` object
    /// with compile-time constant ray flags.
    pub(super) fn allocate_ray_query(&mut self, block: usize, const_flags: u32) -> V {
        self.s.flags |= flags::RAYTRACING_TIER_1_1;
        let i32t = self.s.t.i32;
        let cflags = self.s.m.i32(const_flags);
        self.s
            .op(block, "allocateRayQuery", Attr::NoUnwind, i32t, 178, &[cflags])
    }

    /// `dx.op.rayQuery_TraceRayInline` (op 179): initializes a `RayQuery` trace
    /// against `tlas` (an `RTAccelerationStructure` handle).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn trace_ray_inline(
        &mut self,
        block: usize,
        rq: V,
        tlas: V,
        ray_flags: V,
        mask: V,
        origin: [V; 3],
        tmin: V,
        dir: [V; 3],
        tmax: V,
    ) {
        self.s.flags |= flags::RAYTRACING_TIER_1_1;
        let void = self.s.t.void;
        self.s.op(
            block,
            "rayQuery_TraceRayInline",
            Attr::NoUnwind,
            void,
            179,
            &[
                rq, tlas, ray_flags, mask, origin[0], origin[1], origin[2], tmin, dir[0], dir[1],
                dir[2], tmax,
            ],
        );
    }

    /// `dx.op.rayQuery_Proceed.i1` (op 180): advances traversal, returning `i1`.
    pub(super) fn ray_query_proceed(&mut self, block: usize, rq: V) -> V {
        self.s.flags |= flags::RAYTRACING_TIER_1_1;
        let i1t = self.s.t.i1;
        self.s
            .op(block, "rayQuery_Proceed.i1", Attr::NoUnwind, i1t, 180, &[rq])
    }

    /// `dx.op.rayQuery_Abort` (op 181): aborts traversal (used at `RAY_QUERY_PROCEED_CAP`).
    pub(super) fn ray_query_abort(&mut self, block: usize, rq: V) {
        self.s.flags |= flags::RAYTRACING_TIER_1_1;
        let void = self.s.t.void;
        self.s
            .op(block, "rayQuery_Abort", Attr::NoUnwind, void, 181, &[rq]);
    }

    /// `dx.op.rayQuery_StateScalar.i32` (op 184): `CommittedStatus`.
    pub(super) fn committed_status(&mut self, block: usize, rq: V) -> V {
        self.s.flags |= flags::RAYTRACING_TIER_1_1;
        let i32t = self.s.t.i32;
        self.s.op(
            block,
            "rayQuery_StateScalar.i32",
            Attr::ReadOnly,
            i32t,
            184,
            &[rq],
        )
    }

    /// `dx.op.rayQuery_StateScalar.f32` (op 200): `CommittedRayT`.
    pub(super) fn committed_ray_t(&mut self, block: usize, rq: V) -> V {
        self.s.flags |= flags::RAYTRACING_TIER_1_1;
        let f32t = self.s.t.f32;
        self.s.op(
            block,
            "rayQuery_StateScalar.f32",
            Attr::ReadOnly,
            f32t,
            200,
            &[rq],
        )
    }

    /// `dx.op.rayQuery_StateScalar.i1` (op 192): `CommittedTriangleFrontFace`.
    pub(super) fn committed_front_face(&mut self, block: usize, rq: V) -> V {
        self.s.flags |= flags::RAYTRACING_TIER_1_1;
        let i1t = self.s.t.i1;
        self.s.op(
            block,
            "rayQuery_StateScalar.i1",
            Attr::ReadOnly,
            i1t,
            192,
            &[rq],
        )
    }

    /// `dx.op.rayQuery_StateVector.f32` (op 193 candidate / 194 committed):
    /// returns `[i, j]` triangle barycentrics.
    pub(super) fn ray_query_barycentrics(
        &mut self,
        block: usize,
        rq: V,
        committed: bool,
    ) -> [V; 2] {
        self.s.flags |= flags::RAYTRACING_TIER_1_1;
        let f32t = self.s.t.f32;
        let op = if committed { 194 } else { 193 };
        let c0 = self.s.m.i8(0);
        let c1 = self.s.m.i8(1);
        let i = self.s.op(
            block,
            "rayQuery_StateVector.f32",
            Attr::ReadOnly,
            f32t,
            op,
            &[rq, c0],
        );
        let j = self.s.op(
            block,
            "rayQuery_StateVector.f32",
            Attr::ReadOnly,
            f32t,
            op,
            &[rq, c1],
        );
        [i, j]
    }

    /// Loads the three triangle corner positions (`CORNERS = [1, 0, 2]`) from
    /// a raw `TRIANGLES` pool buffer starting at `base_byte`.
    pub(super) fn committed_corners(
        &mut self,
        block: usize,
        pool: V,
        base_byte: V,
    ) -> [[V; 3]; 3] {
        let mask = self.s.m.i8(7);
        let align = self.s.m.i32(4);
        let u = self.s.m.undef(self.s.t.i32);
        let mut out = [[u; 3]; 3];
        for (slot, &corner) in CORNERS.iter().enumerate() {
            let off = self.s.m.i32(corner * 12);
            let addr = self.s.m.bin(block, Bin::Add, base_byte, off);
            let r = self.s.op(
                block,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                self.s.t.res_ret,
                139,
                &[pool, addr, u, mask, align],
            );
            out[slot] = [
                self.s.m.extract(block, r, 0),
                self.s.m.extract(block, r, 1),
                self.s.m.extract(block, r, 2),
            ];
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::bitcode::Term;
    use crate::emit::shader::{Shader, flags};
    use crate::{Container, FourCC};

    #[test]
    fn rayquery_ops_emit_dxr11_flag_and_container() {
        let mut s = Shader::new(false);
        s.threads = Some([1, 1, 1]);
        let b = s.entry;
        s.flags |= flags::RAYTRACING_TIER_1_1;
        let c0_i32 = s.m.i32(0);
        let rq = s.op(b, "allocateRayQuery", Attr::NoUnwind, s.t.i32, 178, &[c0_i32]);
        let tlas_idx = s.m.i32(0);
        let tlas = s.heap_handle(b, tlas_idx, false, false, (16, 0));
        let zero_i = s.m.i32(0);
        let mask = s.m.i32(0xff);
        let zero_f = s.m.f32(0);
        let one_f = s.m.f32(1f32.to_bits());
        s.op(
            b,
            "rayQuery_TraceRayInline",
            Attr::NoUnwind,
            s.t.void,
            179,
            &[
                rq, tlas, zero_i, mask, zero_f, zero_f, zero_f, zero_f, zero_f, zero_f, one_f,
                one_f,
            ],
        );
        let _proceed = s.op(b, "rayQuery_Proceed.i1", Attr::NoUnwind, s.t.i1, 180, &[rq]);
        let _status = s.op(b, "rayQuery_StateScalar.i32", Attr::ReadOnly, s.t.i32, 184, &[rq]);
        let _ray_t = s.op(b, "rayQuery_StateScalar.f32", Attr::ReadOnly, s.t.f32, 200, &[rq]);
        let c0_i8 = s.m.i8(0);
        let _bary = s.op(
            b,
            "rayQuery_StateVector.f32",
            Attr::ReadOnly,
            s.t.f32,
            194,
            &[rq, c0_i8],
        );
        s.m.terminate(b, Term::Ret);
        let dxil = s.finish();
        let c = Container::parse(&dxil).unwrap();
        let sfi0 = c.part(FourCC::SFI0).expect("SFI0 part present").data;
        let features = u64::from_le_bytes(sfi0.try_into().unwrap());
        assert_ne!(features & 0x20_0000, 0, "RAYTRACING_TIER_1_1 SFI0 bit");
    }
}
