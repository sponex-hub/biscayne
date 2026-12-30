//! Host D3D12 raytracing acceleration structure (BVH) support.
//!
//! Gated behind `VICTORY_DXR=1` so existing non-DXR runs are unaffected.
//! Translates console `XboxBvhBuilder.dll` prebuild, build, rehydrate, and
//! copy operations onto `ID3D12Device5` and `ID3D12GraphicsCommandList4`.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

use crate::host::{Host, HostList, host};
use crate::list::host_list;
use crate::object::This;

/// Console `D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC` vertex format for
/// unorm/packed 3x32-bit float positions used by `XboxBvhBuilder`.
const CONSOLE_VERTEX_FORMAT_R32G32B32: u32 = 16;
/// Console `DXGI_FORMAT` for 16-bit indices in `XboxBvhBuilder`.
const CONSOLE_INDEX_FORMAT_R16: u32 = 53;

/// Size of `D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS` in bytes.
const INPUTS_SIZE: usize = 0x18;
/// Size of `D3D12_RAYTRACING_GEOMETRY_DESC` in bytes.
const GEOMETRY_DESC_SIZE: usize = 0x38;
/// Size of `D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC` in bytes.
const REHYDRATE_DESC_SIZE: usize = 0x30;
/// Size of `D3D12XBOX_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_BATCHED_DESC2`.
const BATCHED_DESC2_SIZE: usize = 0x50;
/// Size of `D3D12_RAYTRACING_INSTANCE_DESC` in bytes.
const INSTANCE_DESC_SIZE: usize = 0x40;

fn dxr_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_DXR").is_some_and(|v| v == "1"))
}

struct RtState {
    device5: ID3D12Device5,
    empty_tlas: Structure,
}

// SAFETY: `ID3D12Device5` and `ID3D12Resource` are free-threaded COM objects.
unsafe impl Send for RtState {}
// SAFETY: as above.
unsafe impl Sync for RtState {}

#[derive(Clone)]
struct Structure {
    resource: ID3D12Resource,
    gpu: u64,
    size: u64,
}

// SAFETY: `ID3D12Resource` is free-threaded.
unsafe impl Send for Structure {}
// SAFETY: as above.
unsafe impl Sync for Structure {}

static STATE: OnceLock<Option<RtState>> = OnceLock::new();
static STRUCTURES: OnceLock<Mutex<HashMap<u64, Structure>>> = OnceLock::new();

fn structures() -> &'static Mutex<HashMap<u64, Structure>> {
    STRUCTURES.get_or_init(|| Mutex::new(HashMap::new()))
}

fn state() -> Option<&'static RtState> {
    if !dxr_enabled() {
        return None;
    }
    STATE
        .get_or_init(|| {
            let host = host()?;
            let mut opts = D3D12_FEATURE_DATA_D3D12_OPTIONS5::default();
            // SAFETY: `opts` is a valid out-pointer of the exact feature struct size.
            let supported = unsafe {
                host.device.CheckFeatureSupport(
                    D3D12_FEATURE_D3D12_OPTIONS5,
                    (&raw mut opts).cast(),
                    size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS5>() as u32,
                )
            };
            if supported.is_err() || opts.RaytracingTier.0 < D3D12_RAYTRACING_TIER_1_1.0 {
                tracing::warn!(
                    tier = opts.RaytracingTier.0,
                    "VICTORY_DXR=1 set, but host GPU lacks D3D12_RAYTRACING_TIER_1_1"
                );
                return None;
            }
            let device5: ID3D12Device5 = host.device.cast().ok()?;
            let empty_tlas = alloc_as_buffer(host, 256)?;
            crate::host::name(&empty_tlas.resource, || "rt: empty TLAS".into());
            tracing::info!(
                tier = opts.RaytracingTier.0,
                "DXR raytracing acceleration structure support ready"
            );
            Some(RtState {
                device5,
                empty_tlas,
            })
        })
        .as_ref()
}

/// Returns `true` when `VICTORY_DXR=1` is set and the host device supports
/// `D3D12_RAYTRACING_TIER_1_1` (`ID3D12Device5`).
pub fn ready() -> bool {
    state().is_some()
}

fn alloc_as_buffer(host: &Host, size: u64) -> Option<Structure> {
    let size = size.max(256);
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let mut resource: Option<ID3D12Resource> = None;
    // SAFETY: valid heap and buffer description on a live device.
    unsafe {
        host.device
            .CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
                None,
                &mut resource,
            )
            .ok()?;
    }
    let resource = resource?;
    // SAFETY: `resource` is a valid buffer.
    let gpu = unsafe { resource.GetGPUVirtualAddress() };
    Some(Structure {
        resource,
        gpu,
        size,
    })
}

fn ensure_structure(host: &Host, title_dest: u64, size: u64) -> Option<Structure> {
    let mut map = structures().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(existing) = map.get(&title_dest)
        && existing.size >= size
    {
        return Some(existing.clone());
    }
    let fresh = alloc_as_buffer(host, size)?;
    crate::host::name(&fresh.resource, || format!("rt: AS {title_dest:#x}"));
    if let Some(old) = map.insert(title_dest, fresh.clone()) {
        crate::host::retire(old.resource);
    }
    Some(fresh)
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ConsoleInputsHeader {
    ty: u32,
    flags: u32,
    num_descs: u32,
    descs_layout: u32,
    ptr: u64,
}
const _: () = assert!(size_of::<ConsoleInputsHeader>() == INPUTS_SIZE);

#[repr(C)]
#[derive(Clone, Copy)]
struct ConsoleGeometryTriangles {
    ty: u32,
    flags: u32,
    transform_3x4: u64,
    index_format: u32,
    vertex_format: u32,
    index_count: u32,
    vertex_count: u32,
    index_buffer: u64,
    vertex_start: u64,
    vertex_stride: u64,
}
const _: () = assert!(size_of::<ConsoleGeometryTriangles>() == GEOMETRY_DESC_SIZE);

fn map_vertex_format(fmt: u32, stride: u64) -> (DXGI_FORMAT, u64) {
    if fmt == CONSOLE_VERTEX_FORMAT_R32G32B32 {
        (DXGI_FORMAT_R32G32B32_FLOAT, if stride == 0 { 12 } else { stride })
    } else {
        (DXGI_FORMAT(fmt as i32), stride)
    }
}

fn map_index_format(fmt: u32) -> DXGI_FORMAT {
    if fmt == CONSOLE_INDEX_FORMAT_R16 {
        DXGI_FORMAT_R16_UINT
    } else {
        DXGI_FORMAT(fmt as i32)
    }
}

fn read_geometry_descs(
    hdr: &ConsoleInputsHeader,
    host_list: Option<&HostList>,
) -> Option<Vec<D3D12_RAYTRACING_GEOMETRY_DESC>> {
    let count = hdr.num_descs as usize;
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let ptr = if hdr.descs_layout == 1 {
            // Array of pointers.
            let arr = hdr.ptr as *const u64;
            if arr.is_null() {
                return None;
            }
            // SAFETY: caller provides `num_descs` pointers when `descs_layout == 1`.
            unsafe { *arr.add(i) as *const ConsoleGeometryTriangles }
        } else {
            // Contiguous array.
            let base = hdr.ptr as *const ConsoleGeometryTriangles;
            if base.is_null() {
                return None;
            }
            // SAFETY: caller provides `num_descs` elements when `descs_layout == 0`.
            unsafe { base.add(i) }
        };
        if ptr.is_null() {
            return None;
        }
        // SAFETY: validated non-null console geometry descriptor.
        let g = unsafe { *ptr };
        if g.ty != 0 {
            // Procedural AABB geometries are not supported yet.
            return None;
        }
        let (vfmt, vstride) = map_vertex_format(g.vertex_format, g.vertex_stride);
        let ifmt = map_index_format(g.index_format);

        let (mut transform_3x4, mut index_buffer, mut vertex_start) =
            (g.transform_3x4, g.index_buffer, g.vertex_start);
        if let Some(list) = host_list {
            if transform_3x4 != 0
                && let Some(s) = crate::shadow::find(transform_3x4, 48)
            {
                s.refresh(list, transform_3x4, 48);
                transform_3x4 = s.gpu(transform_3x4);
            }
            if index_buffer != 0 {
                let ib_bytes = u64::from(g.index_count) * if ifmt == DXGI_FORMAT_R16_UINT { 2 } else { 4 };
                if ib_bytes > 0
                    && let Some(s) = crate::shadow::find(index_buffer, ib_bytes)
                {
                    s.refresh(list, index_buffer, ib_bytes);
                    index_buffer = s.gpu(index_buffer);
                }
            }
            if vertex_start != 0 {
                let vb_bytes = u64::from(g.vertex_count) * vstride.max(12);
                if vb_bytes > 0
                    && let Some(s) = crate::shadow::find(vertex_start, vb_bytes)
                {
                    s.refresh(list, vertex_start, vb_bytes);
                    vertex_start = s.gpu(vertex_start);
                }
            }
        }

        out.push(D3D12_RAYTRACING_GEOMETRY_DESC {
            Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
            Flags: D3D12_RAYTRACING_GEOMETRY_FLAGS(g.flags as i32),
            Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                    Transform3x4: transform_3x4,
                    IndexFormat: ifmt,
                    VertexFormat: vfmt,
                    IndexCount: g.index_count,
                    VertexCount: g.vertex_count,
                    IndexBuffer: index_buffer,
                    VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                        StartAddress: vertex_start,
                        StrideInBytes: vstride,
                    },
                },
            },
        });
    }
    Some(out)
}

fn build_d3d_inputs(
    hdr: &ConsoleInputsHeader,
    geoms: &[D3D12_RAYTRACING_GEOMETRY_DESC],
    instance_descs_gpu: u64,
) -> D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
    let ty = if hdr.ty == 0 {
        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL
    } else {
        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL
    };
    let anon = if hdr.ty == 0 {
        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
            InstanceDescs: instance_descs_gpu,
        }
    } else {
        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
            pGeometryDescs: geoms.as_ptr(),
        }
    };
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
        Type: ty,
        Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS(hdr.flags as i32),
        NumDescs: hdr.num_descs,
        DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
        Anonymous: anon,
    }
}

/// Queries `ID3D12Device5::GetRaytracingAccelerationStructurePrebuildInfo` for
/// the console `inputs`, returning `[ResultDataMaxSizeInBytes,
/// ScratchDataSizeInBytes, UpdateScratchDataSizeInBytes]`.
pub fn prebuild(inputs: *const u8, _stream: *const u8) -> Option<[u64; 3]> {
    let rt = state()?;
    if inputs.is_null() {
        return None;
    }
    // SAFETY: `inputs` is a non-null `ConsoleInputsHeader`.
    let hdr = unsafe { *inputs.cast::<ConsoleInputsHeader>() };
    let geoms = if hdr.ty != 0 && hdr.num_descs > 0 {
        read_geometry_descs(&hdr, None)?
    } else {
        Vec::new()
    };
    let d3d_inputs = build_d3d_inputs(&hdr, &geoms, hdr.ptr);
    let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
    // SAFETY: `d3d_inputs` and `info` are valid for the duration of the call.
    unsafe {
        rt.device5
            .GetRaytracingAccelerationStructurePrebuildInfo(&d3d_inputs, &mut info);
    }
    Some([
        info.ResultDataMaxSizeInBytes,
        info.ScratchDataSizeInBytes,
        info.UpdateScratchDataSizeInBytes,
    ])
}

fn prepare_instance_descs(
    host: &Host,
    list: &HostList,
    title_ptr: u64,
    count: u32,
) -> Option<u64> {
    if count == 0 {
        return Some(0);
    }
    let bytes = u64::from(count) * INSTANCE_DESC_SIZE as u64;
    let (buf, mapped) = host.shared_buffer(bytes)?;
    crate::host::name(&buf, || format!("rt: TLAS instances ({count})"));

    let src = title_ptr as *const u8;
    if src.is_null() {
        return None;
    }
    let map = structures().lock().unwrap_or_else(|e| e.into_inner());
    for i in 0..count as usize {
        let off = i * INSTANCE_DESC_SIZE;
        // SAFETY: `src` points to `count` 64-byte instance descriptors; `mapped` has `bytes`.
        unsafe {
            std::ptr::copy_nonoverlapping(src.add(off), mapped.add(off), INSTANCE_DESC_SIZE);
            let blas_ptr = mapped.add(off + 0x38).cast::<u64>();
            let title_blas = *blas_ptr;
            if let Some(s) = map.get(&title_blas) {
                *blas_ptr = s.gpu;
                list.keep(&s.resource);
            } else {
                // Unbuilt BLAS: mask out the instance so DXR skips it safely.
                *blas_ptr = 0;
                *mapped.add(off + 0x23) = 0;
            }
        }
    }
    drop(map);
    // SAFETY: `buf` is a valid buffer.
    let gpu = unsafe { buf.GetGPUVirtualAddress() };
    list.keep(&buf);
    Some(gpu)
}

fn build_one(rt: &RtState, host: &Host, list: &HostList, l4: &ID3D12GraphicsCommandList4, entry: *const u8) {
    // SAFETY: `entry` points to at least `REHYDRATE_DESC_SIZE` (0x30) bytes.
    let dest_title = unsafe { *entry.cast::<u64>() };
    // SAFETY: offset +0x08 holds `ConsoleInputsHeader`.
    let hdr = unsafe { *entry.add(0x08).cast::<ConsoleInputsHeader>() };
    // SAFETY: offset +0x20 holds `SourceAccelerationStructureData`.
    let src_title = unsafe { *entry.add(0x20).cast::<u64>() };

    let geoms = if hdr.ty != 0 && hdr.num_descs > 0 {
        match read_geometry_descs(&hdr, Some(list)) {
            Some(g) => g,
            None => return,
        }
    } else {
        Vec::new()
    };

    let instance_gpu = if hdr.ty == 0 {
        match prepare_instance_descs(host, list, hdr.ptr, hdr.num_descs) {
            Some(g) => g,
            None => return,
        }
    } else {
        0
    };

    let d3d_inputs = build_d3d_inputs(&hdr, &geoms, instance_gpu);
    let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
    // SAFETY: `d3d_inputs` and `info` are valid.
    unsafe {
        rt.device5
            .GetRaytracingAccelerationStructurePrebuildInfo(&d3d_inputs, &mut info);
    }

    let Some(dest) = ensure_structure(host, dest_title, info.ResultDataMaxSizeInBytes) else {
        return;
    };
    let scratch_size = info
        .ScratchDataSizeInBytes
        .max(info.UpdateScratchDataSizeInBytes)
        .max(256);
    let Some(scratch) = host.uav_buffer(scratch_size) else {
        return;
    };
    // SAFETY: `scratch` is a valid buffer.
    let scratch_gpu = unsafe { scratch.GetGPUVirtualAddress() };

    let src_gpu = if src_title != 0 {
        structures()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&src_title)
            .map(|s| {
                list.keep(&s.resource);
                s.gpu
            })
            .unwrap_or(0)
    } else {
        0
    };

    let desc = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
        DestAccelerationStructureData: dest.gpu,
        Inputs: d3d_inputs,
        SourceAccelerationStructureData: src_gpu,
        ScratchAccelerationStructureData: scratch_gpu,
    };

    // SAFETY: `l4`, `dest`, and `scratch` are valid and kept alive on `list`.
    unsafe {
        l4.BuildRaytracingAccelerationStructure(&desc, None);
    }
    list.keep(&dest.resource);
    list.keep(&scratch);
}

fn emit_uav_barrier(list: &HostList) {
    let barrier = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                pResource: std::mem::ManuallyDrop::new(None),
            }),
        },
    };
    // SAFETY: global UAV barrier on a live command list.
    unsafe {
        list.list.ResourceBarrier(&[barrier]);
    }
}

/// Records `BuildRaytracingAccelerationStructureBatched2X` onto `list`.
pub fn build(list: This, count: u32, descs: *const u8) {
    let Some(rt) = state() else { return };
    if count == 0 || descs.is_null() {
        return;
    }
    let Some(host) = host() else { return };
    let Some(host_list) = host_list(list) else { return };
    let Ok(l4) = host_list.list.cast::<ID3D12GraphicsCommandList4>() else {
        return;
    };
    let _ = rt.empty_tlas.gpu;
    for i in 0..count as usize {
        // SAFETY: `descs` points to `count` 80-byte batched descs.
        let entry = unsafe { descs.add(i * BATCHED_DESC2_SIZE) };
        build_one(rt, host, host_list, &l4, entry);
    }
    emit_uav_barrier(host_list);
}

/// Records `RehydrateRaytracingAccelerationStructureBatched2X` onto `list`
/// by performing a full host rebuild for each descriptor.
pub fn rehydrate(list: This, count: u32, descs: *const u8, _cpu: *const u64) {
    let Some(rt) = state() else { return };
    if count == 0 || descs.is_null() {
        return;
    }
    let Some(host) = host() else { return };
    let Some(host_list) = host_list(list) else { return };
    let Ok(l4) = host_list.list.cast::<ID3D12GraphicsCommandList4>() else {
        return;
    };
    for i in 0..count as usize {
        // SAFETY: `descs` points to `count` 48-byte descs.
        let entry = unsafe { descs.add(i * REHYDRATE_DESC_SIZE) };
        build_one(rt, host, host_list, &l4, entry);
    }
    emit_uav_barrier(host_list);
}

/// Records `CopyRaytracingAccelerationStructure` onto `list`.
pub fn copy(list: This, dst: u64, src: u64, mode: u32) {
    let Some(_rt) = state() else { return };
    let Some(host) = host() else { return };
    let Some(host_list) = host_list(list) else { return };
    let Ok(l4) = host_list.list.cast::<ID3D12GraphicsCommandList4>() else {
        return;
    };
    let src_struct = {
        let map = structures().lock().unwrap_or_else(|e| e.into_inner());
        map.get(&src).cloned()
    };
    let Some(src_struct) = src_struct else {
        return;
    };
    let Some(dst_struct) = ensure_structure(host, dst, src_struct.size) else {
        return;
    };
    // SAFETY: both acceleration structures and `l4` are live.
    unsafe {
        l4.CopyRaytracingAccelerationStructure(
            dst_struct.gpu,
            src_struct.gpu,
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE(mode as i32),
        );
    }
    host_list.keep(&src_struct.resource);
    host_list.keep(&dst_struct.resource);
    emit_uav_barrier(host_list);
}
