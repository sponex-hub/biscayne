//! `XboxBvhBuilder.dll`: the console's hardware/compute BVH builder.
//!
//! Exports the 7 mangled C++ `XboxBvhBuilder` entry points and forwards
//! prebuild, build, rehydrate, and copy calls to `victory_gpu::rt` (which
//! is gated behind `VICTORY_DXR=1`).
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;

use victory_gpu::object::{HRESULT, Object, S_OK};

use crate::{HleExport, HleModule};

extern "system" fn host_bvh_ctor(
    this: *mut c_void,
    _device: *const c_void,
    _morton_64bit: u8,
) -> *mut c_void {
    #[cfg(windows)]
    let _ = victory_gpu::rt::ready();
    this
}

extern "system" fn host_bvh_dtor(_this: *mut c_void) {}

extern "system" fn host_bvh_build_batched_2x(
    _this: *mut c_void,
    list: *const Object,
    count: u32,
    descs: *const u8,
) {
    #[cfg(windows)]
    victory_gpu::rt::build(list, count, descs);
    #[cfg(not(windows))]
    let _ = (list, count, descs);
}

extern "system" fn host_bvh_copy(
    _this: *mut c_void,
    list: *const Object,
    dst: u64,
    src: u64,
    mode: u32,
) {
    #[cfg(windows)]
    victory_gpu::rt::copy(list, dst, src, mode);
    #[cfg(not(windows))]
    let _ = (list, dst, src, mode);
}

extern "system" fn host_bvh_prebuild_info(
    _this: *mut c_void,
    inputs: *const u8,
    stream: *const u8,
    out: *mut [u64; 3],
) {
    #[cfg(windows)]
    let info = victory_gpu::rt::prebuild(inputs, stream).unwrap_or([0; 3]);
    #[cfg(not(windows))]
    let info = {
        let _ = (inputs, stream);
        [0; 3]
    };
    if !out.is_null() {
        // SAFETY: `out` is a non-null `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO` (`[u64; 3]`).
        unsafe { *out = info };
    }
}

extern "system" fn host_bvh_rehydrate_batched_2x(
    _this: *mut c_void,
    list: *const Object,
    count: u32,
    descs: *const u8,
    cpu: *const u64,
) -> HRESULT {
    #[cfg(windows)]
    victory_gpu::rt::rehydrate(list, count, descs, cpu);
    #[cfg(not(windows))]
    let _ = (list, count, descs, cpu);
    S_OK
}

extern "system" fn host_bvh_set_64bit_morton_codes(_this: *mut c_void, _enable: u8) {}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "bvh",
        dlls: &["xboxbvhbuilder.dll"],
        exports: vec![
            HleExport {
                name: "??0XboxBvhBuilder@@QEAA@PEAUID3D12Device11@@_N@Z",
                address: host_bvh_ctor as *const () as usize,
            },
            HleExport {
                name: "??1XboxBvhBuilder@@QEAA@XZ",
                address: host_bvh_dtor as *const () as usize,
            },
            HleExport {
                name: "?BuildRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList6@@IPEBUD3D12XBOX_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_BATCHED_DESC2@@@Z",
                address: host_bvh_build_batched_2x as *const () as usize,
            },
            HleExport {
                name: "?CopyRaytracingAccelerationStructure@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList4@@_K1W4D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE@@@Z",
                address: host_bvh_copy as *const () as usize,
            },
            HleExport {
                name: "?GetRaytracingAccelerationStructurePrebuildInfo@XboxBvhBuilder@@QEAAXPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS@@PEBUD3D12XBOX_XDXR_STREAM_DESC@@PEAUD3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO@@@Z",
                address: host_bvh_prebuild_info as *const () as usize,
            },
            HleExport {
                name: "?RehydrateRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAJPEAUID3D12GraphicsCommandList8@@IPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC@@PEB_K@Z",
                address: host_bvh_rehydrate_batched_2x as *const () as usize,
            },
            HleExport {
                name: "?Set64BitMortonCodes@XboxBvhBuilder@@QEAAX_N@Z",
                address: host_bvh_set_64bit_morton_codes as *const () as usize,
            },
        ],
    }
}
