//! GPU optical-flow frame generation (`VICTORY_FRAME_GEN`).
//!
//! Paces interpolated frames between consecutive real frames on a dedicated
//! background presenter thread while keeping the title's overlay crisp on top.
//! - `VICTORY_FRAME_GEN=0`: disabled.
//! - `VICTORY_FRAME_GEN=1` (or unset): adaptive 2x..=8x targeting ~24 FPS.
//! - `VICTORY_FRAME_GEN=2..=8`: fixed multiplier.

use std::ffi::CStr;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::{DXGI_PRESENT, IDXGISwapChain3};
use windows::core::{Interface, PCSTR};

use crate::host::{Barred, Host, compile as compile_hlsl, record_overlay, transition};

static FG_PRESENTED: AtomicU64 = AtomicU64::new(0);

/// Returns the total number of frames presented to the swap chain (real + generated).
pub(crate) fn presented_count() -> u64 {
    FG_PRESENTED.load(Ordering::Relaxed)
}

/// Configured mode: `0` = off (default), `1` = adaptive, `2..=8` = fixed multiplier.
pub(crate) fn mode() -> u32 {
    static MODE: OnceLock<u32> = OnceLock::new();
    *MODE.get_or_init(|| {
        match std::env::var("VICTORY_FRAME_GEN").ok().and_then(|v| v.trim().parse::<u32>().ok()) {
            Some(0) | None => 0,
            Some(1) => 1,
            Some(n) => n.clamp(2, 8),
        }
    })
}

pub(crate) fn enabled() -> bool {
    mode() != 0
}

const FRAME_GEN_VS: &str = r#"
float4 main(uint id : SV_VertexID) : SV_Position {
    float2 uv = float2((id << 1) & 2, id & 2);
    return float4(uv * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
}
"#;

const FRAME_GEN_PS: &str = r#"
Texture2D prevTex : register(t0);
Texture2D currTex : register(t1);
SamplerState linearSamp : register(s0);

cbuffer Params : register(b0) {
    float alpha;
    float invW;
    float invH;
    float cutThresh;
};

float luma(float3 c) {
    return dot(c, float3(0.299, 0.587, 0.114));
}

float4 safeSample(Texture2D tex, float2 uv) {
    float4 c = tex.SampleLevel(linearSamp, saturate(uv), 0);
    return any(isnan(c) || isinf(c)) ? float4(0.0, 0.0, 0.0, 1.0) : c;
}

float sadAt(float2 uv, float2 halfMv) {
    float2 d = float2(invW, invH) * 2.0;
    float s = 0.0;
    s += abs(luma(safeSample(prevTex, uv - halfMv).rgb) - luma(safeSample(currTex, uv + halfMv).rgb));
    s += abs(luma(safeSample(prevTex, uv - halfMv + float2(d.x, 0)).rgb) - luma(safeSample(currTex, uv + halfMv + float2(d.x, 0)).rgb));
    s += abs(luma(safeSample(prevTex, uv - halfMv - float2(d.x, 0)).rgb) - luma(safeSample(currTex, uv + halfMv - float2(d.x, 0)).rgb));
    s += abs(luma(safeSample(prevTex, uv - halfMv + float2(0, d.y)).rgb) - luma(safeSample(currTex, uv + halfMv + float2(0, d.y)).rgb));
    s += abs(luma(safeSample(prevTex, uv - halfMv - float2(0, d.y)).rgb) - luma(safeSample(currTex, uv + halfMv - float2(0, d.y)).rgb));
    return s * 0.2;
}

float4 main(float4 pos : SV_Position) : SV_Target {
    float2 texel = float2(invW, invH);
    float2 uv = pos.xy * texel;

    float2 bestMv = float2(0.0, 0.0);
    float zeroSad = sadAt(uv, bestMv);
    float bestSad = zeroSad;

    // Coarse 3x3 bilateral motion search (+/- 4 texels half-motion).
    if (zeroSad > 0.004) {
        float2 coarse = texel * 4.0;
        [unroll]
        for (int dy = -1; dy <= 1; ++dy) {
            [unroll]
            for (int dx = -1; dx <= 1; ++dx) {
                if (dx == 0 && dy == 0) continue;
                float2 cand = float2(dx, dy) * coarse;
                float s = sadAt(uv, cand);
                if (s + 0.002 < bestSad) {
                    bestSad = s;
                    bestMv = cand;
                }
            }
        }
        // Fine 3x3 refinement (+/- 1.5 texels around best coarse).
        float2 fine = texel * 1.5;
        float2 center = bestMv;
        [unroll]
        for (int fy = -1; fy <= 1; ++fy) {
            [unroll]
            for (int fx = -1; fx <= 1; ++fx) {
                if (fx == 0 && fy == 0) continue;
                float2 cand = center + float2(fx, fy) * fine;
                float s = sadAt(uv, cand);
                if (s + 0.001 < bestSad) {
                    bestSad = s;
                    bestMv = cand;
                }
            }
        }
    }

    // Scene cut or disocclusion fallback: blend without warping.
    float2 fullMv = bestMv * 2.0;
    if (bestSad > cutThresh || bestSad > zeroSad * 0.92) {
        fullMv = float2(0.0, 0.0);
    }

    float4 pCol = safeSample(prevTex, uv - alpha * fullMv);
    float4 cCol = safeSample(currTex, uv + (1.0 - alpha) * fullMv);
    return lerp(pCol, cCol, alpha);
}
"#;

struct FgPipeline {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

unsafe impl Send for FgPipeline {}
unsafe impl Sync for FgPipeline {}

fn fg_pipeline(device: &ID3D12Device, format: DXGI_FORMAT) -> Option<(ID3D12RootSignature, ID3D12PipelineState)> {
    static MADE: Mutex<Vec<(i32, Option<FgPipeline>)>> = Mutex::new(Vec::new());
    let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, cached)) = made.iter().find(|(f, _)| *f == format.0) {
        return cached.as_ref().map(|p| (p.root.clone(), p.pso.clone()));
    }
    let created = build_fg_pipeline(device, format);
    let out = created.as_ref().map(|p| (p.root.clone(), p.pso.clone()));
    made.push((format.0, created));
    out
}

fn build_fg_pipeline(device: &ID3D12Device, format: DXGI_FORMAT) -> Option<FgPipeline> {
    let vs = compile_hlsl(FRAME_GEN_VS, cstr(c"main"), cstr(c"vs_5_1")).ok()?;
    let ps = compile_hlsl(FRAME_GEN_PS, cstr(c"main"), cstr(c"ps_5_1")).ok()?;
    let range = D3D12_DESCRIPTOR_RANGE {
        RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
        NumDescriptors: 2,
        BaseShaderRegister: 0,
        RegisterSpace: 0,
        OffsetInDescriptorsFromTableStart: 0,
    };
    let params = [
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                    NumDescriptorRanges: 1,
                    pDescriptorRanges: &range,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
        },
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Constants: D3D12_ROOT_CONSTANTS {
                    ShaderRegister: 0,
                    RegisterSpace: 0,
                    Num32BitValues: 4,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
        },
    ];
    let sampler = D3D12_STATIC_SAMPLER_DESC {
        Filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
        AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        MaxLOD: f32::MAX,
        ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
        ..Default::default()
    };
    let root_desc = D3D12_ROOT_SIGNATURE_DESC {
        NumParameters: params.len() as u32,
        pParameters: params.as_ptr(),
        NumStaticSamplers: 1,
        pStaticSamplers: &sampler,
        Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
    };
    // SAFETY: valid root signature description and device.
    unsafe {
        let mut blob = None;
        let mut err = None;
        if D3D12SerializeRootSignature(&root_desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, Some(&mut err)).is_err() {
            return None;
        }
        let blob = blob?;
        let slice = std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
        let root: ID3D12RootSignature = device.CreateRootSignature(0, slice).ok()?;
        let mut pso_desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            VS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: vs.as_ptr().cast(),
                BytecodeLength: vs.len(),
            },
            PS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: ps.as_ptr().cast(),
                BytecodeLength: ps.len(),
            },
            BlendState: D3D12_BLEND_DESC {
                RenderTarget: [
                    D3D12_RENDER_TARGET_BLEND_DESC {
                        RenderTargetWriteMask: D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8,
                        ..Default::default()
                    },
                    Default::default(),
                    Default::default(),
                    Default::default(),
                    Default::default(),
                    Default::default(),
                    Default::default(),
                    Default::default(),
                ],
                ..Default::default()
            },
            SampleMask: u32::MAX,
            RasterizerState: D3D12_RASTERIZER_DESC {
                FillMode: D3D12_FILL_MODE_SOLID,
                CullMode: D3D12_CULL_MODE_NONE,
                ..Default::default()
            },
            PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            NumRenderTargets: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        pso_desc.RTVFormats[0] = format;
        let pso: ID3D12PipelineState = device.CreateGraphicsPipelineState(&pso_desc).ok()?;
        Some(FgPipeline { root, pso })
    }
}

fn cstr(s: &CStr) -> PCSTR {
    PCSTR(s.as_ptr().cast())
}

pub(crate) struct Shared {
    pub(crate) generation: u64,
    pub(crate) prev_idx: usize,
    pub(crate) curr_idx: usize,
    pub(crate) write_idx: usize,
    pub(crate) has_prev: bool,
    pub(crate) has_overlay: bool,
    pub(crate) ema_dt_ms: f64,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) format: DXGI_FORMAT,
    pub(crate) paused: bool,
    pub(crate) idle: bool,
}

pub(crate) struct FgContext {
    pub(crate) textures: [ID3D12Resource; 3],
    pub(crate) overlay: Arc<Mutex<Option<(ID3D12Resource, u64, u32, DXGI_FORMAT)>>>,
    pub(crate) srv_heap: ID3D12DescriptorHeap,
    pub(crate) rtv_heap: ID3D12DescriptorHeap,
    pub(crate) srv_step: u32,
    pub(crate) shared: Arc<(Mutex<Shared>, Condvar)>,
    pub(crate) swap_lock: Arc<Mutex<()>>,
    pub(crate) last_real_at: Instant,
    pub(crate) fg_fence: ID3D12Fence,
    pub(crate) fg_fence_val: Arc<AtomicU64>,
    pub(crate) alive: Arc<AtomicBool>,
}

unsafe impl Send for FgContext {}

impl FgContext {
    pub(crate) fn new(
        host: &Host,
        swap_chain: &IDXGISwapChain3,
        width: u32,
        height: u32,
        format: DXGI_FORMAT,
    ) -> Option<Self> {
        let textures = create_textures(&host.device, width, height, format)?;
        let overlay = Arc::new(Mutex::new(None));
        let srv_heap = create_heap(&host.device, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 2, true)?;
        let rtv_heap = create_heap(&host.device, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 1, false)?;
        // SAFETY: live device.
        let srv_step = unsafe { host.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) };
        let fg_fence: ID3D12Fence = unsafe { host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.ok()?;

        let shared = Arc::new((
            Mutex::new(Shared {
                generation: 0,
                prev_idx: 0,
                curr_idx: 1,
                write_idx: 2,
                has_prev: false,
                has_overlay: false,
                ema_dt_ms: 250.0,
                width,
                height,
                format,
                paused: false,
                idle: true,
            }),
            Condvar::new(),
        ));
        let swap_lock = Arc::new(Mutex::new(()));
        let fg_fence_val = Arc::new(AtomicU64::new(0));
        let alive = Arc::new(AtomicBool::new(true));

        let ctx = FgContext {
            textures,
            overlay,
            srv_heap,
            rtv_heap,
            srv_step,
            shared: shared.clone(),
            swap_lock: swap_lock.clone(),
            last_real_at: Instant::now(),
            fg_fence: fg_fence.clone(),
            fg_fence_val: fg_fence_val.clone(),
            alive: alive.clone(),
        };

        // Spawn the dedicated frame-gen presenter thread.
        let device = host.device.clone();
        let queue = host.queue.clone();
        let swap_chain = swap_chain.clone();
        let tex_clones = ctx.textures.clone();
        let overlay_clone = ctx.overlay.clone();
        let srv_heap_clone = ctx.srv_heap.clone();
        let rtv_heap_clone = ctx.rtv_heap.clone();

        let _ = std::thread::Builder::new()
            .name("victory-fg".into())
            .spawn(move || {
                fg_worker(
                    device,
                    queue,
                    swap_chain,
                    tex_clones,
                    overlay_clone,
                    srv_heap_clone,
                    rtv_heap_clone,
                    srv_step,
                    fg_fence,
                    fg_fence_val,
                    shared,
                    swap_lock,
                    alive,
                );
            });

        Some(ctx)
    }

    pub(crate) fn pause_and_wait(&self) {
        let (lock, cv) = &*self.shared;
        let mut s = lock.lock().unwrap_or_else(|e| e.into_inner());
        s.paused = true;
        cv.notify_all();
        while !s.idle {
            s = cv.wait(s).unwrap_or_else(|e| e.into_inner());
        }
        let val = self.fg_fence_val.load(Ordering::Acquire);
        // SAFETY: live fence.
        unsafe {
            while self.fg_fence.GetCompletedValue() < val {
                std::thread::yield_now();
            }
        }
    }

    pub(crate) fn ensure_overlay(&self, device: &ID3D12Device, plane: &ID3D12Resource) -> Option<ID3D12Resource> {
        // SAFETY: live resource.
        let desc = unsafe { plane.GetDesc() };
        let mut guard = self.overlay.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((res, w, h, f)) = guard.as_ref()
            && *w == desc.Width
            && *h == desc.Height
            && *f == desc.Format
        {
            return Some(res.clone());
        }
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let ov_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: desc.Width.max(1),
            Height: desc.Height.max(1),
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: desc.Format,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            ..Default::default()
        };
        let mut res: Option<ID3D12Resource> = None;
        // SAFETY: live device and valid texture desc.
        unsafe {
            device
                .CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &ov_desc,
                    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                    None,
                    &mut res,
                )
                .ok()?;
        }
        let res = res?;
        *guard = Some((res.clone(), desc.Width, desc.Height, desc.Format));
        Some(res)
    }

    pub(crate) fn resize(
        &mut self,
        device: &ID3D12Device,
        width: u32,
        height: u32,
        format: DXGI_FORMAT,
    ) -> bool {
        let Some(textures) = create_textures(device, width, height, format) else {
            return false;
        };
        self.textures = textures;
        *self.overlay.lock().unwrap_or_else(|e| e.into_inner()) = None;
        let (lock, cv) = &*self.shared;
        let mut s = lock.lock().unwrap_or_else(|e| e.into_inner());
        s.has_prev = false;
        s.has_overlay = false;
        s.width = width;
        s.height = height;
        s.format = format;
        s.paused = false;
        cv.notify_all();
        true
    }
}

impl Drop for FgContext {
    fn drop(&mut self) {
        self.alive.store(false, Ordering::Release);
        let (lock, cv) = &*self.shared;
        let _g = lock.lock().unwrap_or_else(|e| e.into_inner());
        cv.notify_all();
    }
}

fn create_heap(
    device: &ID3D12Device,
    kind: D3D12_DESCRIPTOR_HEAP_TYPE,
    count: u32,
    shader_visible: bool,
) -> Option<ID3D12DescriptorHeap> {
    let desc = D3D12_DESCRIPTOR_HEAP_DESC {
        Type: kind,
        NumDescriptors: count,
        Flags: if shader_visible {
            D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE
        } else {
            D3D12_DESCRIPTOR_HEAP_FLAG_NONE
        },
        NodeMask: 0,
    };
    // SAFETY: live device.
    unsafe { device.CreateDescriptorHeap(&desc) }.ok()
}

fn create_textures(
    device: &ID3D12Device,
    width: u32,
    height: u32,
    format: DXGI_FORMAT,
) -> Option<[ID3D12Resource; 3]> {
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(width.max(1)),
        Height: height.max(1),
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        ..Default::default()
    };
    let make = || -> Option<ID3D12Resource> {
        let mut res: Option<ID3D12Resource> = None;
        // SAFETY: live device and valid texture description.
        unsafe {
            device
                .CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                    None,
                    &mut res,
                )
                .ok()?;
        }
        res
    };
    let t0 = make()?;
    let t1 = make()?;
    let t2 = make()?;
    Some([t0, t1, t2])
}

#[allow(clippy::too_many_arguments)]
fn fg_worker(
    device: ID3D12Device,
    queue: ID3D12CommandQueue,
    swap_chain: IDXGISwapChain3,
    textures: [ID3D12Resource; 3],
    overlay: Arc<Mutex<Option<(ID3D12Resource, u64, u32, DXGI_FORMAT)>>>,
    srv_heap: ID3D12DescriptorHeap,
    rtv_heap: ID3D12DescriptorHeap,
    srv_step: u32,
    fence: ID3D12Fence,
    fence_val: Arc<AtomicU64>,
    shared: Arc<(Mutex<Shared>, Condvar)>,
    swap_lock: Arc<Mutex<()>>,
    alive: Arc<AtomicBool>,
) {
    // SAFETY: live device.
    let Ok(alloc0) = (unsafe { device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }) else {
        return;
    };
    let Ok(alloc1) = (unsafe { device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }) else {
        return;
    };
    let Ok(list) = (unsafe {
        device.CreateCommandList::<_, _, ID3D12GraphicsCommandList>(
            0,
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            &alloc0,
            None,
        )
    }) else {
        return;
    };
    let _ = unsafe { list.Close() };
    let allocs: [ID3D12CommandAllocator; 2] = [alloc0, alloc1];
    let mut frame_idx: u64 = 0;
    let mut last_gen: u64 = 0;

    while alive.load(Ordering::Acquire) {
        let (gen_now, prev_idx, curr_idx, has_prev, has_overlay, ema_dt_ms, width, height, format) = {
            let (lock, cv) = &*shared;
            let mut s = lock.lock().unwrap_or_else(|e| e.into_inner());
            s.idle = true;
            cv.notify_all();
            while alive.load(Ordering::Acquire) && (s.paused || s.generation == last_gen) {
                s = cv.wait(s).unwrap_or_else(|e| e.into_inner());
            }
            if !alive.load(Ordering::Acquire) {
                break;
            }
            s.idle = false;
            (
                s.generation,
                s.prev_idx,
                s.curr_idx,
                s.has_prev,
                s.has_overlay,
                s.ema_dt_ms,
                s.width,
                s.height,
                s.format,
            )
        };
        last_gen = gen_now;

        let mult = match mode() {
            0 => 1,
            1 => {
                if !has_prev {
                    1
                } else {
                    ((ema_dt_ms / 41.6).round() as u32).clamp(2, 8)
                }
            }
            n => {
                if has_prev { n } else { 1 }
            }
        };

        let start = Instant::now();
        let step_ms = (ema_dt_ms / f64::from(mult)).clamp(8.0, 200.0);

        for step in 1..=mult {
            if !alive.load(Ordering::Acquire) {
                break;
            }
            if step > 1 {
                let target = start + Duration::from_secs_f64((f64::from(step - 1) * step_ms) / 1000.0);
                let now = Instant::now();
                if target > now {
                    let (lock, cv) = &*shared;
                    let s = lock.lock().unwrap_or_else(|e| e.into_inner());
                    let (_guard, _) = cv.wait_timeout(s, target - now).unwrap_or_else(|e| e.into_inner());
                }
            }

            // Check if paused or a newer real frame already arrived.
            let aborted = {
                let (lock, _) = &*shared;
                let s = lock.lock().unwrap_or_else(|e| e.into_inner());
                s.paused || (s.generation != gen_now && step < mult)
            };
            if aborted {
                break;
            }

            let alpha = step as f32 / mult as f32;
            let _swap_guard = swap_lock.lock().unwrap_or_else(|e| e.into_inner());
            let (paused, cur_w, cur_h, cur_fmt) = {
                let (lock, _) = &*shared;
                let s = lock.lock().unwrap_or_else(|e| e.into_inner());
                (s.paused, s.width, s.height, s.format)
            };
            if paused || (cur_w, cur_h, cur_fmt) != (width, height, format) {
                break;
            }

            let slot = (frame_idx & 1) as usize;
            let wait_val = frame_idx.saturating_sub(1);
            // SAFETY: live D3D12 objects under swap_lock.
            unsafe {
                if wait_val > 0 {
                    while fence.GetCompletedValue() < wait_val {
                        std::thread::yield_now();
                    }
                }
                if allocs[slot].Reset().is_err() || list.Reset(&allocs[slot], None).is_err() {
                    continue;
                }
                let bb_idx = swap_chain.GetCurrentBackBufferIndex();
                let Ok(back) = swap_chain.GetBuffer::<ID3D12Resource>(bb_idx) else {
                    continue;
                };

                let use_interp = step < mult && has_prev;
                let mut back_state = D3D12_RESOURCE_STATE_PRESENT;

                if use_interp {
                    if let Some((root, pso)) = fg_pipeline(&device, format) {
                        let cpu0 = srv_heap.GetCPUDescriptorHandleForHeapStart();
                        let cpu1 = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu0.ptr + srv_step as usize };
                        let srv_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                            Format: format,
                            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                                Texture2D: D3D12_TEX2D_SRV {
                                    MipLevels: 1,
                                    ..Default::default()
                                },
                            },
                        };
                        device.CreateShaderResourceView(&textures[prev_idx], Some(&srv_desc), cpu0);
                        device.CreateShaderResourceView(&textures[curr_idx], Some(&srv_desc), cpu1);

                        let rtv = rtv_heap.GetCPUDescriptorHandleForHeapStart();
                        device.CreateRenderTargetView(&back, None, rtv);

                        list.Barred(&[transition(
                            &back,
                            D3D12_RESOURCE_STATE_PRESENT,
                            D3D12_RESOURCE_STATE_RENDER_TARGET,
                        )]);
                        back_state = D3D12_RESOURCE_STATE_RENDER_TARGET;

                        let heaps = [Some(srv_heap.clone())];
                        list.SetDescriptorHeaps(&heaps);
                        list.SetGraphicsRootSignature(&root);
                        list.SetPipelineState(&pso);
                        list.SetGraphicsRootDescriptorTable(0, srv_heap.GetGPUDescriptorHandleForHeapStart());
                        let consts = [alpha, 1.0 / width.max(1) as f32, 1.0 / height.max(1) as f32, 0.25_f32];
                        list.SetGraphicsRoot32BitConstants(1, 4, consts.as_ptr().cast(), 0);
                        let vp = D3D12_VIEWPORT {
                            Width: width as f32,
                            Height: height as f32,
                            MaxDepth: 1.0,
                            ..Default::default()
                        };
                        let sc = windows::Win32::Foundation::RECT {
                            left: 0,
                            top: 0,
                            right: width as i32,
                            bottom: height as i32,
                        };
                        list.RSSetViewports(&[vp]);
                        list.RSSetScissorRects(&[sc]);
                        list.OMSetRenderTargets(1, Some(&rtv), false, None);
                        list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                        list.DrawInstanced(3, 1, 0, 0);
                    }
                }

                if back_state == D3D12_RESOURCE_STATE_PRESENT {
                    list.Barred(&[
                        transition(&textures[curr_idx], D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_SOURCE),
                        transition(&back, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_COPY_DEST),
                    ]);
                    list.CopyResource(&back, &textures[curr_idx]);
                    list.Barred(&[transition(
                        &textures[curr_idx],
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                        D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                    )]);
                    back_state = D3D12_RESOURCE_STATE_COPY_DEST;
                }

                if has_overlay {
                    let ov_res = overlay
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .as_ref()
                        .map(|(r, _, _, _)| r.clone());
                    if let Some(ov_res) = ov_res {
                        if back_state != D3D12_RESOURCE_STATE_RENDER_TARGET {
                            list.Barred(&[transition(&back, back_state, D3D12_RESOURCE_STATE_RENDER_TARGET)]);
                        }
                        record_overlay(&list, &ov_res, &back, format, width, height);
                        back_state = D3D12_RESOURCE_STATE_RENDER_TARGET;
                    }
                }

                list.Barred(&[transition(&back, back_state, D3D12_RESOURCE_STATE_PRESENT)]);
                if list.Close().is_err() {
                    continue;
                }
                let raw_list: ID3D12CommandList = list.cast().unwrap();
                queue.ExecuteCommandLists(&[Some(raw_list)]);
                frame_idx += 1;
                let _ = queue.Signal(&fence, frame_idx);
                fence_val.store(frame_idx, Ordering::Release);
                let _ = swap_chain.Present(0, DXGI_PRESENT(0));
                FG_PRESENTED.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}
