//! Texture contents the title writes itself (decision 0007, "Texture
//! memory"): streamed pages, layout-library copies, movie frames, glyph
//! atlases. Such a texture lives in console memory in its tiled layout;
//! before a submission samples its host copy, the memory is detiled into a
//! staging buffer when its content changed, and the staging buffer is
//! copied into the host texture.
//!
//! "Changed" means a page of the memory was written since the last detiling
//! ([`crate::watch`]), in write-watched memory; in physical-page views,
//! which cannot be watched, a content hash of the whole memory at every
//! submission that samples it.
//!
//! shortcut: a change detiles the whole texture, not the pages written.
//! Only textures read through descriptor tables are brought up to date
//! (directly indexed views are not known per draw); plane 0 is uploaded
//! (every mip and array slice), depth and stencil planes are not.

use crate::host::Barred as _;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use windows::Win32::Graphics::Direct3D12::*;

use crate::host::{HostList, host};
use crate::object::This;

macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

/// One subresource dispatch for GPU compute detiling (`crate::host::DETILE_CS`).
struct DetileDispatch {
    base_off: u32,
    width: u32,
    height: u32,
    elem_bytes: u32,
    row_pitch: u32,
    out_off: u32,
    tables_off: u64,
    rows_table_off: u32,
    tiled_len: u32,
}

/// GPU-side resources for compute-shader detiling of a large tiled 2D texture.
const DETILE_ARENA_LINEAR: u64 = 16 << 20;
const DETILE_ARENA_TILED: u64 = 16 << 20;
const DETILE_ARENA_TABLES: u64 = 2 << 20;
const DETILE_ARENAS_MAX: usize = 4;

struct DetileArena {
    linear_gpu: ID3D12Resource,
    linear_va: u64,
    tiled_upload: ID3D12Resource,
    tiled_ptr: *mut u8,
    tiled_va: u64,
    tables_upload: ID3D12Resource,
    tables_ptr: *mut u8,
    tables_va: u64,
    linear_used: std::sync::atomic::AtomicU64,
    tiled_used: std::sync::atomic::AtomicU64,
    tables_used: std::sync::atomic::AtomicU64,
    frame: std::sync::atomic::AtomicU64,
    in_copy_source: std::sync::atomic::AtomicBool,
}

unsafe impl Send for DetileArena {}
unsafe impl Sync for DetileArena {}

static DETILE_ARENAS: Mutex<Vec<Arc<DetileArena>>> = Mutex::new(Vec::new());

struct ActiveDetile {
    arena: Arc<DetileArena>,
    linear_off: u64,
    tiled_off: u64,
    tables_off: u64,
}

struct GpuDetile {
    total: u64,
    tiled_size: usize,
    table_bytes: Vec<u8>,
    footprints: Vec<D3D12_PLACED_SUBRESOURCE_FOOTPRINT>,
    dispatches: Vec<DetileDispatch>,
    active: Mutex<Option<ActiveDetile>>,
}

unsafe impl Send for GpuDetile {}
unsafe impl Sync for GpuDetile {}

static PENDING_DETILES: Mutex<Vec<Arc<GpuDetile>>> = Mutex::new(Vec::new());

fn alloc_detile_slice(
    host: &crate::host::Host,
    linear_bytes: u64,
    tiled_bytes: u64,
    tables_bytes: u64,
) -> Option<ActiveDetile> {
    use std::sync::atomic::Ordering::Relaxed;
    let lin = linear_bytes.next_multiple_of(512);
    let til = tiled_bytes.next_multiple_of(256);
    let tab = tables_bytes.next_multiple_of(256);
    if lin == 0 || lin > DETILE_ARENA_LINEAR || til > DETILE_ARENA_TILED || tab > DETILE_ARENA_TABLES {
        return None;
    }
    let frame = crate::frame::current();
    let pool = DETILE_ARENAS.lock().unwrap_or_else(|e| e.into_inner());
    for arena in pool.iter() {
        if Arc::strong_count(arena) > 1 && arena.frame.load(Relaxed) == frame {
            let lo = arena.linear_used.load(Relaxed);
            let to = arena.tiled_used.load(Relaxed);
            let bo = arena.tables_used.load(Relaxed);
            if lo + lin <= DETILE_ARENA_LINEAR && to + til <= DETILE_ARENA_TILED && bo + tab <= DETILE_ARENA_TABLES {
                arena.linear_used.store(lo + lin, Relaxed);
                arena.tiled_used.store(to + til, Relaxed);
                arena.tables_used.store(bo + tab, Relaxed);
                return Some(ActiveDetile { arena: arena.clone(), linear_off: lo, tiled_off: to, tables_off: bo });
            }
        }
    }
    for arena in pool.iter() {
        if Arc::strong_count(arena) == 1 {
            arena.linear_used.store(lin, Relaxed);
            arena.tiled_used.store(til, Relaxed);
            arena.tables_used.store(tab, Relaxed);
            arena.frame.store(frame, Relaxed);
            return Some(ActiveDetile { arena: arena.clone(), linear_off: 0, tiled_off: 0, tables_off: 0 });
        }
    }
    if pool.len() >= DETILE_ARENAS_MAX {
        return None;
    }
    drop(pool);
    let make_buf = |heap_type: D3D12_HEAP_TYPE, size: u64, flags: D3D12_RESOURCE_FLAGS, state: D3D12_RESOURCE_STATES| -> Option<ID3D12Resource> {
        let heap = D3D12_HEAP_PROPERTIES { Type: heap_type, ..Default::default() };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: flags,
            ..Default::default()
        };
        let mut res: Option<ID3D12Resource> = None;
        unsafe {
            host.device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut res).ok()?;
        }
        res
    };
    let linear_gpu = make_buf(D3D12_HEAP_TYPE_DEFAULT, DETILE_ARENA_LINEAR, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON)?;
    let tiled_upload = make_buf(D3D12_HEAP_TYPE_UPLOAD, DETILE_ARENA_TILED, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ)?;
    let tables_upload = make_buf(D3D12_HEAP_TYPE_UPLOAD, DETILE_ARENA_TABLES, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ)?;
    let mut tiled_ptr = std::ptr::null_mut();
    let mut tables_ptr = std::ptr::null_mut();
    unsafe {
        tiled_upload.Map(0, None, Some(&mut tiled_ptr)).ok()?;
        tables_upload.Map(0, None, Some(&mut tables_ptr)).ok()?;
    }
    let (linear_va, tiled_va, tables_va) = unsafe {
        (linear_gpu.GetGPUVirtualAddress(), tiled_upload.GetGPUVirtualAddress(), tables_upload.GetGPUVirtualAddress())
    };
    let arena = Arc::new(DetileArena {
        linear_gpu,
        linear_va,
        tiled_upload,
        tiled_ptr: tiled_ptr.cast::<u8>(),
        tiled_va,
        tables_upload,
        tables_ptr: tables_ptr.cast::<u8>(),
        tables_va,
        linear_used: std::sync::atomic::AtomicU64::new(lin),
        tiled_used: std::sync::atomic::AtomicU64::new(til),
        tables_used: std::sync::atomic::AtomicU64::new(tab),
        frame: std::sync::atomic::AtomicU64::new(frame),
        in_copy_source: std::sync::atomic::AtomicBool::new(false),
    });
    let mut pool = DETILE_ARENAS.lock().unwrap_or_else(|e| e.into_inner());
    pool.push(arena.clone());
    Some(ActiveDetile { arena, linear_off: 0, tiled_off: 0, tables_off: 0 })
}

fn gpu_detile_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_GPU_DETILE").is_none_or(|v| v != "0"))
}

/// A texture's upload state: the staging buffer laid out as the host
/// texture's subresources, and what was last detiled.
pub(crate) struct Staging {
    buffer: ID3D12Resource,
    /// Optional GPU compute detile path for large tiled 2D textures.
    gpu: Option<Arc<GpuDetile>>,
    /// Its bytes.
    #[cfg(feature = "diagnostics")]
    total: u64,
    data: *mut u8,
    footprints: Vec<D3D12_PLACED_SUBRESOURCE_FOOTPRINT>,
    rows: Vec<u32>,
    layout: victory_formats::texture::Layout,
    /// Mips per array slice on the host texture.
    mips: u32,
    /// Top mips dropped from the host texture relative to the title layout.
    drop: u32,
    /// The first host mip that is uploaded, and the bytes of title memory
    /// read for it and the smaller ones.
    first: u32,
    size: usize,
    /// The staging buffer's bytes (counted in `STAGED` while it lives).
    bytes: u64,
    memory: *const u8,
    last: Mutex<Last>,
    /// Whether the staging buffer was detiled since a submitted list last
    /// uploaded it, and whether one has uploaded it at all: a list records
    /// the upload only then. (Every list that sampled a title texture
    /// uploaded all of it again, changed or not: 5,411 subresource copies
    /// of 1,120 textures in one frame of run 18.)
    dirty: std::sync::atomic::AtomicBool,
    uploaded: std::sync::atomic::AtomicBool,
    /// When a list last recorded a use of it (`crate::host::moment`).
    used: std::sync::atomic::AtomicU64,
    /// Its range of a block of upload memory ([`upload_memory`]), given
    /// back when the submissions started by then have run.
    piece: Option<Piece>,
}

/// What a texture's staging buffer holds: the hash of the memory detiled
/// (memory not watched), or the write-watch asking it was detiled after.
#[derive(Default)]
struct Last {
    hash: Option<blake3::Hash>,
    asked: u64,
    /// A refresh that only asked ([`refresh_all`]) found the texture is
    /// to be read in place: what it had learnt of unseen writes, for the
    /// read that follows with title memory held still.
    waiting: Option<bool>,
    /// The frame a partly mapped texture was last read in.
    partial: Option<u64>,
    /// The texture was found changed without a write the guard saw
    /// ([`Staging::unseen_write`]): it is hashed at every check until this
    /// frame.
    unguarded: u64,
}

// SAFETY: the staging mapping is written only at submission, under
// `last`'s lock; the title memory is only read.
unsafe impl Send for Staging {}
// SAFETY: as above.
unsafe impl Sync for Staging {}

static STAGING: Mutex<Option<HashMap<usize, Arc<Staging>>>> = Mutex::new(None);

/// The buffer a texture the host writes is copied through into the texture
/// of a view the title placed in its memory in another format
/// ([`alias`]): every level of every layer as each of the two formats lays
/// it out for a copy (the same bytes: the texels are as wide), the written
/// texture's layout first.
struct Through {
    buffer: ID3D12Resource,
    parts: Vec<(
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    )>,
}

/// The most levels times layers [`alias`] copies (a cube of nine levels).
const ALIAS_PARTS: u32 = 54;

// SAFETY: a device-local buffer only lists record copies with.
unsafe impl Send for Through {}
// SAFETY: as above.
unsafe impl Sync for Through {}

/// The copy buffers of [`alias`], by the placed view's texture.
static THROUGH: Mutex<Option<HashMap<usize, Arc<Through>>>> = Mutex::new(None);

/// Brings `placed`, the texture of a view the title placed in the memory
/// of `source` in another format (`crate::resource::alias_of`), up to date
/// with what the host wrote to `source`: the texels of every level and
/// layer are copied as they are, through a buffer (the host copies between
/// two formats of one texel width in no other way). Recorded the first time
/// the list reads the view
/// and again whenever the list used `source` in another way since (wrote
/// it, or read it itself). Leaves `placed` in the copy destination state,
/// as [`upload`] does. False if the copy cannot be made: the caller fills
/// the texture from title memory, as before.
pub(crate) fn alias(list: &HostList, placed: This, source: This) -> bool {
    const TARGET_OR_UNORDERED: u32 = 0x4 | 0x8;
    const COPY_DEST: u32 = 0x400;
    const COPY_SOURCE: u32 = 0x800;
    let (Some(to), Some(from)) = (
        crate::resource::host_resource(placed),
        crate::resource::host_resource(source),
    ) else {
        return false;
    };
    let Some(host) = host() else { return false };
    let through = {
        let mut map = THROUGH.lock().unwrap_or_else(|e| e.into_inner());
        let map = map.get_or_insert_with(HashMap::new);
        match map.get(&(placed as usize)) {
            Some(through) => through.clone(),
            None => {
                // SAFETY: live textures.
                let (of_from, of_to) = unsafe { (from.GetDesc(), to.GetDesc()) };
                // Levels times layers (a volume's slices are one part).
                let count = |d: &D3D12_RESOURCE_DESC| {
                    let layers = if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
                        1
                    } else {
                        u32::from(d.DepthOrArraySize)
                    };
                    u32::from(d.MipLevels) * layers
                };
                let parts = count(&of_from);
                if parts == 0 || parts > ALIAS_PARTS || parts != count(&of_to) {
                    return false;
                }
                let mut rows = [(); 2]
                    .map(|()| vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); parts as usize]);
                let mut bytes = [0u64; 2];
                // SAFETY: plain queries; the out pointers are ours and
                // hold `parts` layouts each.
                unsafe {
                    host.device.GetCopyableFootprints(
                        &of_from,
                        0,
                        parts,
                        0,
                        Some(rows[0].as_mut_ptr()),
                        None,
                        None,
                        Some(&mut bytes[0]),
                    );
                    host.device.GetCopyableFootprints(
                        &of_to,
                        0,
                        parts,
                        0,
                        Some(rows[1].as_mut_ptr()),
                        None,
                        None,
                        Some(&mut bytes[1]),
                    );
                }
                let alike = rows[0].iter().zip(&rows[1]).all(|(a, b)| {
                    let (fa, fb) = (a.Footprint, b.Footprint);
                    a.Offset == b.Offset
                        && (fa.Width, fa.Height, fa.Depth, fa.RowPitch)
                            == (fb.Width, fb.Height, fb.Depth, fb.RowPitch)
                });
                if bytes[0] == 0 || bytes[0] != bytes[1] || !alike {
                    return false;
                }
                let Some(buffer) = host.uav_buffer(bytes[0]) else {
                    return false;
                };
                crate::host::name(&buffer, || {
                    format!(
                        "alias copy {}x{} f{} to f{}",
                        of_from.Width, of_from.Height, of_from.Format.0, of_to.Format.0
                    )
                });
                tracing::info!(
                    view = ?placed,
                    texture = ?source,
                    width = of_from.Width,
                    height = of_from.Height,
                    parts,
                    written_as = of_from.Format.0,
                    read_as = of_to.Format.0,
                    "a view placed in the memory of a texture the host writes, in another format: read from that texture by a copy on the host"
                );
                let [of_written, of_read] = rows;
                let through = Arc::new(Through {
                    buffer,
                    parts: of_written.into_iter().zip(of_read).collect(),
                });
                map.insert(placed as usize, through.clone());
                through
            }
        }
    };
    let first = list.first_use(placed as usize);
    // The source's first use in the list records nothing (its prelude
    // brings it to the state); a use in another way since the last copy
    // shows as a change of state.
    let before = list.transition(source, COPY_SOURCE).map(|(texture, before)| {
        let state = crate::host::legal_state(texture, COPY_SOURCE);
        let barrier = crate::host::transition(
            texture,
            D3D12_RESOURCE_STATES(before as i32),
            D3D12_RESOURCE_STATES(state as i32),
        );
        // SAFETY: an open list and a live texture.
        unsafe { list.list.Barred(&[barrier]) };
        before
    });
    if !first && before.is_none() {
        return true;
    }
    crate::list::ensure_state(list, placed, COPY_DEST);
    let part = |texture: &ID3D12Resource, index: usize| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a borrowed pointer the location never releases.
        pResource: unsafe { std::mem::transmute_copy(texture) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: index as u32,
        },
    };
    let rows = |row: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: as above.
        pResource: unsafe { std::mem::transmute_copy(&through.buffer) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: *row,
        },
    };
    let (common, read, written) = (
        D3D12_RESOURCE_STATE_COMMON,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    #[cfg(feature = "diagnostics")]
    list.note_op(|| format!("alias copy of {source:?} into {placed:?}"));
    // SAFETY: an open list and live resources; the buffer is as big as
    // the footprints and rests in the common state between copies.
    unsafe {
        list.list
            .Barred(&[crate::host::transition(&through.buffer, common, written)]);
        for (index, (of_written, _)) in through.parts.iter().enumerate() {
            list.list
                .CopyTextureRegion(&rows(of_written), 0, 0, 0, &part(from, index), None);
        }
        list.list
            .Barred(&[crate::host::transition(&through.buffer, written, read)]);
        for (index, (_, of_read)) in through.parts.iter().enumerate() {
            list.list
                .CopyTextureRegion(&part(to, index), 0, 0, 0, &rows(of_read), None);
        }
        list.list
            .Barred(&[crate::host::transition(&through.buffer, read, common)]);
    }
    list.keep(&through.buffer);
    // A draw that also writes the source (a view of it handled before
    // this one) needs it in that state again; the next read of the alias
    // then copies once more, as it must after a write.
    if let Some(before) = before
        && before & TARGET_OR_UNORDERED != 0
    {
        crate::list::ensure_state(list, source, before);
    }
    true
}

/// Whether a texture refresh that finds the runtime remapping title memory
/// goes on without waiting for it (`VICTORY_TEXTURE_NO_WAIT=1`; off by
/// default).
///
/// A texture whose memory is all mapped is read in place, under a lock
/// the runtime takes alone while it changes a mapping
/// (`crate::watch::title_memory_reading`), so that no page goes away under
/// the read. While the world streams in the runtime remaps all the time,
/// and each of the frame's 150-360 refreshes waited for it: runs 99-101
/// have 4, 15 and 16 frame lines with over 300 ms of "textures", up to
/// 3,708 ms, and on every one of them the wait for this lock is the whole
/// of it (1,345 of 1,381 ms; 3,630 of 3,708; the write-watch askings 3-12
/// ms, the texture's own lock 0).
///
/// With the switch the refresh asks for the lock without waiting. If the
/// runtime has it, the texture is read through the kernel instead, which
/// needs no lock: it fails if a page is not there, and then the texture is
/// left as it is and read at its next refresh, a frame later. A read
/// through the kernel costs about 0.6 ms a megabyte against 0.3 in place.
///
/// What changes for the picture: a texture that arrives while the runtime
/// is remapping may show a frame later. It never shows partly read.
fn no_wait() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_NO_WAIT").is_some_and(|v| v == "1"))
}

/// Since the last frame-rate line, with [`no_wait`]: refreshes that read
/// through the kernel because title memory was being remapped, and those
/// left for the next refresh because a page was not there.
pub(crate) static UNLOCKED: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Since the last frame-rate line, of texture refreshes on every thread, in
/// microseconds: waiting for the texture's own lock (another thread is
/// refreshing the same texture), asking the write watch and the guards,
/// waiting for title memory to hold still (the lock the runtime takes
/// alone while it remaps, `crate::watch::title_memory_reading`), and the
/// refreshes in all.
///
/// While the world streams in, the frame line's "textures" is seconds a
/// frame in some runs and tenths in others for the same megabytes (2,566
/// ms for 110 MB in run 93, 314 ms for 132 MB in run 91; before these
/// counters, runs 81, 83, 85 and 94 each had lines of 1.5-2.9 s), and the
/// submitting thread is not running while it lasts (run 93: 240-310 ms of
/// its own time a frame beside 1,100-1,800 ms of "textures"): it waits.
/// These say for what.
pub(crate) static REFRESH_WAITS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// `f`'s result, its time added to [`REFRESH_WAITS`]' place `slot`.
fn waited<T>(slot: usize, f: impl FnOnce() -> T) -> T {
    let started = std::time::Instant::now();
    let out = f();
    REFRESH_WAITS[slot].fetch_add(started.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
    out
}

thread_local! {
    /// Room to read a texture's memory into: one buffer per submitting
    /// thread. Each texture kept its own, a second copy in memory of every
    /// write-watched or partly mapped texture ever sampled, for the run.
    static READ: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Calls `f` with `size` bytes of this thread's read buffer (their
/// contents are whatever the last texture left).
fn with_read<R>(size: usize, f: impl FnOnce(&mut [u8]) -> R) -> R {
    READ.with(|read| {
        let mut read = read.borrow_mut();
        if read.len() < size {
            read.resize(size, 0);
        }
        f(&mut read[..size])
    })
}

/// Whether a texture all of whose memory is mapped is read through the
/// kernel's copy instead of in place (`VICTORY_TEXTURE_COPY=1`; off by
/// default). Round 3 of the memory work read every such texture that way
/// to be safe from pages taken away under the read; it cost 0.6 ms per MB
/// against 0.3 in place (90-105 ms a frame while the world streams in, runs
/// 72 and 73, against 20-40), and both runs with it lost the graphics
/// device, for a reason not found. The read in place is safe now for
/// another reason (`crate::watch::title_memory_reading`); this switch is
/// left to tell whether the copy was what lost the device.
fn through_copy() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_COPY").is_some_and(|v| v == "1"))
}

/// Calls `f` with the `size` bytes of title memory at `memory`, read
/// through the kernel into this thread's read buffer; pages that are not
/// there read as zeros. The bytes are those a read in place would see.
fn with_title<R>(memory: *const u8, size: usize, f: impl FnOnce(&[u8]) -> R) -> R {
    with_read(size, |read| {
        crate::host::copy_mapped(read.as_mut_ptr(), memory, size, false);
        f(read)
    })
}

/// Staging buffers alive (also those only a list still holds) and their
/// bytes.
static STAGED: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Since the last frame line: staging buffers made, and the microseconds
/// the host took to make them (an upload buffer of its own for each).
pub(crate) static STAGING_MADE: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

impl Drop for Staging {
    fn drop(&mut self) {
        use std::sync::atomic::Ordering::Relaxed;
        STAGED[0].fetch_sub(1, Relaxed);
        STAGED[1].fetch_sub(self.bytes, Relaxed);
        // A list the card has not run yet may still copy from the range.
        if let Some(piece) = self.piece.take() {
            crate::host::retire(piece);
        }
    }
}

/// For the memory line: staging buffers alive, their bytes, and how many
/// of them their texture still has (the others wait for a list's reset).
#[cfg(feature = "diagnostics")]
pub(crate) fn memory() -> [u64; 3] {
    use std::sync::atomic::Ordering::Relaxed;
    let kept = STAGING
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map_or(0, |map| map.len() as u64);
    [STAGED[0].load(Relaxed), STAGED[1].load(Relaxed), kept]
}

/// Staging buffers let go as idle since the start, and their bytes.
static LET_GO: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// For the memory line: staging buffers let go as idle, and their bytes.
#[cfg(feature = "diagnostics")]
pub(crate) fn let_go() -> [u64; 2] {
    use std::sync::atomic::Ordering::Relaxed;
    [LET_GO[0].load(Relaxed), LET_GO[1].load(Relaxed)]
}

/// Lets go of the staging buffers no list recorded a use of for `IDLE_MS`
/// and `IDLE_FRAMES` frames and no list holds: a staging buffer is system memory the size of its
/// texture, kept so that an unchanged texture is not uploaded again, and
/// those of textures no longer sampled were kept for the run (2,246 of
/// them, 2.1 GB, at the end of run 24). The next list that samples such a
/// texture makes a staging buffer anew, detiles and uploads once more.
/// Called before a submission starts, by the thread that submits.
pub(crate) fn let_go_idle() {
    use std::sync::atomic::Ordering::Relaxed;
    const IDLE_MS: u64 = 10_000;
    const IDLE_FRAMES: u64 = 4;
    let mut map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    let Some(map) = map.as_mut() else {
        return;
    };
    // A list that recorded an upload or a check holds the staging until it
    // is reset: one only the table holds is named by no list, recorded or
    // running.
    let (mut went, mut bytes) = (0u64, 0u64);
    map.retain(|_, s| {
        let keep = Arc::strong_count(s) > 1
            || !crate::host::long_ago(s.used.load(Relaxed), IDLE_MS, IDLE_FRAMES);
        if !keep {
            LET_GO[0].fetch_add(1, Relaxed);
            LET_GO[1].fetch_add(s.bytes, Relaxed);
            went += 1;
            bytes += s.bytes;
        }
        keep
    });
    if went > 0 {
        crate::host::trail(|| format!("sweep: {went} staging buffers of textures let go ({} KiB), held by no list", bytes >> 10));
    }
}

/// Textures the host GPU wrote by a copy or resolve: their contents are on
/// the host, not in title memory, which stays as it was.
static HOST_WRITTEN: Mutex<Option<std::collections::HashSet<usize>>> = Mutex::new(None);

/// A host copy or resolve writes `resource`.
pub(crate) fn host_written(resource: This) {
    let mut set = HOST_WRITTEN.lock().unwrap_or_else(|e| e.into_inner());
    set.get_or_insert_with(Default::default)
        .insert(resource as usize);
}

/// Whether the host GPU wrote `resource` by a copy or resolve
/// ([`host_written`]): its host copy cannot be made again from title
/// memory.
pub(crate) fn host_wrote(resource: usize) -> bool {
    HOST_WRITTEN
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|set| set.contains(&resource))
}

/// The title released a resource.
pub(crate) fn forget(resource: usize) {
    let mut map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(map) = map.as_mut() {
        map.remove(&resource);
    }
    let mut set = HOST_WRITTEN.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(set) = set.as_mut() {
        set.remove(&resource);
    }
    let mut through = THROUGH.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(through) = through.as_mut() {
        through.remove(&resource);
    }
}

/// Whether `resource`'s host copy takes its contents from title memory:
/// a texture the host GPU does not render to or write.
pub(crate) fn title_written(texture: &ID3D12Resource) -> bool {
    const TARGET_DEPTH_UNORDERED: i32 = 0x7;
    // SAFETY: a live resource.
    unsafe { texture.GetDesc() }.Flags.0 & TARGET_DEPTH_UNORDERED == 0
}

/// Records, once per list, the copy of `resource`'s staging buffer into
/// its host copy, and the detiling that refreshes the staging buffer at
/// submission if the memory changed. Leaves the texture in the copy
/// destination state.
pub(crate) fn upload(list: &HostList, resource: This, texture: &ID3D12Resource) {
    upload_from(list, resource, texture, 0);
}

/// [`upload`] of the mips from `first` on, the ones a view shows: of a
/// placed texture the title may have no memory for the larger ones, and
/// what lies there is another texture's.
pub(crate) fn upload_from(list: &HostList, resource: This, texture: &ID3D12Resource, first: u32) {
    crate::zone!("texture upload");
    let host_written = HOST_WRITTEN
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|set| set.contains(&(resource as usize)));
    // shortcut: a texture the host copied into keeps the host's contents
    // even if the title later writes its memory too.
    if host_written || !list.first_use(resource as usize) && staged_from(resource) <= first {
        return;
    }
    let Some(staging) = staging(resource, texture, first) else {
        return;
    };
    use std::sync::atomic::Ordering::Relaxed;
    staging.used.store(crate::host::moment(), Relaxed);
    // The host texture has the staging buffer's contents: only the check
    // at submission is left, and what it finds changed the next list that
    // samples the texture uploads (a frame late where every list of the
    // frame was recorded before that check).
    if staging.uploaded.load(Relaxed) && !staging.dirty.load(Relaxed) {
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::TexSkipped, 1);
        list.defer_texture(staging);
        return;
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::TexUploads, 1);
    const COPY_DEST: u32 = 0x400;
    crate::list::ensure_state(list, resource, COPY_DEST);
    // The staging buffer lives as long as `staging`, which the deferred
    // refresh below holds until the list is reset.
    let active_guard = staging.gpu.as_ref().and_then(|gd| {
        let mut g = gd.active.lock().unwrap_or_else(|e| e.into_inner());
        g.take()
    });
    let gpu_footprints: Vec<D3D12_PLACED_SUBRESOURCE_FOOTPRINT>;
    let (src_res, src_footprints): (&ID3D12Resource, &[D3D12_PLACED_SUBRESOURCE_FOOTPRINT]) =
        match (&staging.gpu, &active_guard) {
            (Some(gd), Some(act)) => {
                gpu_footprints = gd
                    .footprints
                    .iter()
                    .map(|fp| {
                        let mut f = *fp;
                        f.Offset += act.linear_off;
                        f
                    })
                    .collect();
                list.keep(&act.arena.linear_gpu);
                (&act.arena.linear_gpu, &gpu_footprints)
            }
            _ => (&staging.buffer, &staging.footprints),
        };
    for (i, footprint) in src_footprints.iter().enumerate() {
        #[cfg(feature = "diagnostics")]
        {
            let f = footprint.Footprint;
            // SAFETY: live resources.
            let (gpu, d) = unsafe { (src_res.GetGPUVirtualAddress(), texture.GetDesc()) };
            let len = u64::from(f.RowPitch) * u64::from(staging.rows[i]) * u64::from(f.Depth);
            list.note_read(
                || {
                    format!(
                        "texture upload {resource:?} ({}x{}x{} f{} mips {}) sub {i} of {} from staging {gpu:#x}+{:#x}: offset {:#x} {}x{}x{} pitch {}",
                        d.Width,
                        d.Height,
                        d.DepthOrArraySize,
                        d.Format.0,
                        d.MipLevels,
                        src_footprints.len(),
                        staging.total,
                        footprint.Offset,
                        f.Width,
                        f.Height,
                        f.Depth,
                        f.RowPitch
                    )
                },
                (gpu + footprint.Offset, len),
            );
        }
        let to = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: staging.subresource(i),
            },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(src_res) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: *footprint,
            },
        };
        // SAFETY: an open list; both locations name live resources.
        unsafe { list.list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
    }
    // When the list is submitted, its copy takes what the staging buffer
    // holds by then: noted before the check below, which sets `dirty`
    // again if it detiles (the next list then uploads once more).
    {
        let staging = staging.clone();
        list.defer_host(move || {
            staging.uploaded.store(true, Relaxed);
            staging.dirty.store(false, Relaxed);
        });
    }
    // Once per submission however many of its lists sample the texture.
    list.defer_texture(staging);
}

impl Staging {
    /// The title memory the texture is read from: address and bytes.
    pub(crate) fn memory(&self) -> (usize, usize) {
        (self.memory as usize, self.size)
    }

    /// The mip and the array slice of the `i`th part of the staging buffer.
    fn part(&self, i: usize) -> (u32, u32) {
        let mips = self.mips - self.first;
        (self.first + i as u32 % mips, i as u32 / mips)
    }

    /// The texture's subresource the `i`th part of the staging buffer is.
    fn subresource(&self, i: usize) -> u32 {
        let (mip, slice) = self.part(i);
        slice * self.mips + mip
    }

    /// Detiles the texture memory into the staging buffer if it changed
    /// since the last time (and is mapped at all).
    pub(crate) fn refresh(&self) {
        crate::zone!("texture refresh");
        use std::sync::atomic::Ordering::Relaxed;
        let started = std::time::Instant::now();
        let read = self.refresh_now();
        let preparing = &crate::host::PREPARING;
        preparing[2].fetch_add(started.elapsed().as_micros() as u64, Relaxed);
        preparing[3].fetch_add(read as u64, Relaxed);
    }

    /// The read a refresh that only asked left for later; the caller
    /// holds title memory still. Returns the bytes read.
    fn read_held(&self) -> usize {
        let whole = std::time::Instant::now();
        let mut last = self.last.lock().unwrap_or_else(|e| e.into_inner());
        let Some(unseen) = last.waiting.take() else {
            return 0;
        };
        let read = self.read_now(&mut last, self.size, unseen);
        REFRESH_WAITS[3].fetch_add(whole.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
        read
    }

    /// Returns the bytes of title memory read.
    fn refresh_now(&self) -> usize {
        let whole = std::time::Instant::now();
        let read = self.refresh_timed(false);
        REFRESH_WAITS[3].fetch_add(whole.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
        read
    }

    /// With `ask`, a texture that is to be read in place is not read:
    /// `usize::MAX` comes back and [`read_held`](Self::read_held) reads it.
    fn refresh_timed(&self, ask: bool) -> usize {
        let size = self.size;
        let start = self.memory as usize;
        let mut last = waited(0, || self.last.lock().unwrap_or_else(|e| e.into_inner()));
        let last = &mut *last;
        if let Some((now, written)) = waited(1, || crate::watch::writes(start, start + size, false)) {
            if last.asked != 0 && written.iter().all(|&(_, w)| w <= last.asked) {
                return 0;
            }
            last.asked = now;
            // Read through the copy, which stands unmapped pages: memory of
            // big pools is too slow to ask page by page.
            with_read(size, |read| {
                crate::host::copy_mapped(read.as_mut_ptr(), self.memory, size, false);
                self.detile(read);
            });
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::TexWatched, size as u64);
            return size;
        }
        // View memory has no write-watch, and a texture there was hashed
        // whole at every check: 229 MB and 51 ms a frame in a gameplay view
        // where two textures change (run 58). It is guarded now, as buffers
        // in view memory are: a write of the title's to it faults once and
        // is noted, a mapping is announced by the runtime. While neither
        // happened the texture is as it was. What the guard cannot see (a
        // write to the same pages through another view) is still found by
        // the hash, which is taken every eighth frame only, by the
        // texture's address, so the textures take turns.
        // `VICTORY_TEXTURE_GUARD=0` hashes at every check, as before.
        static GUARD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        // A texture that changed without the guard seeing it is hashed at
        // every check for a while (the intro's movie: three pictures in turn
        // that only changed every eighth frame, one old picture after
        // another on the screen).
        let mut unseen = false;
        if *GUARD.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_GUARD").is_none_or(|v| v != "0"))
            && let Some((now, written)) = waited(1, || crate::watch::writes(start, start + size, true))
        {
            const HASH_EVERY: u64 = 32;
            let unwritten = last.asked != 0 && written.iter().all(|&(_, w)| w <= last.asked);
            last.asked = now;
            let frame = crate::frame::current();
            let turn = frame.wrapping_add((start >> 16) as u64) % HASH_EVERY == 0;
            // Linear pictures of one level are what the processor draws (the
            // planes of a movie), through a view of its own.
            let desc = &self.layout.desc;
            let film = desc.swizzle.0 == 0 && desc.mips == 1;
            if unwritten && !turn && !film && frame >= last.unguarded {
                return 0;
            }
            unseen = unwritten;
        }
        // From here on the texture's memory may be read in place. Held until
        // that read is done: the runtime changes what title memory shows
        // only with this taken alone, so what `committed` finds mapped
        // stays mapped (see `crate::watch::title_memory_reading`; without
        // it a page went between the asking and the read in runs 71 and
        // 74).
        if ask {
            last.waiting = Some(unseen);
            return usize::MAX;
        }
        let _mapped = if no_wait() {
            // Not waited for: while the runtime remaps title memory the
            // texture is read through the kernel instead, whole or not at
            // all (`no_wait`).
            let Some(mapped) = crate::watch::title_memory_reading_now() else {
                return self.refresh_unlocked(last, size);
            };
            mapped
        } else {
            waited(2, crate::watch::title_memory_reading)
        };
        self.read_now(last, size, unseen)
    }

    /// The read of the texture's memory in place and what follows from
    /// it. The caller holds title memory still
    /// (`crate::watch::title_memory_reading`).
    fn read_now(&self, last: &mut Last, size: usize, unseen: bool) -> usize {
        if !committed(self.memory, size) {
            // Partly mapped: a streamed texture with only some mips' pages
            // there, the usual state while it streams in. Read through the
            // copy, which stands unmapped pages (zeros), and upload what
            // is there; nothing at all mapped changes nothing.
            // shortcut: read again at most every 30 frames (reading around
            // unmapped pages is slow, and nothing tells us when pages
            // arrive): a mip that streams in shows up to 30 frames late.
            let frame = crate::frame::current();
            if last.partial.is_some_and(|at| frame < at + 30) {
                return 0;
            }
            last.partial = Some(frame);
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::TexHashed, size as u64);
            let changed = with_read(size, |read| {
                crate::host::copy_mapped(read.as_mut_ptr(), self.memory, size, false);
                let hash = blake3::hash(read);
                if last.hash == Some(hash) {
                    return false;
                }
                last.hash = Some(hash);
                if read.iter().all(|&b| b == 0) {
                    return false;
                }
                self.detile(read);
                true
            });
            #[cfg(feature = "diagnostics")]
            if changed {
                crate::copystat::add(crate::copystat::C::TexChanged, size as u64);
            }
            let _ = changed;
            return size;
        }
        if through_copy() {
            return with_title(self.memory, size, |tiled| {
                let hash = blake3::hash(tiled);
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::TexHashed, size as u64);
                if last.hash == Some(hash) {
                    return size;
                }
                if unseen && last.hash.is_some() {
                    self.unseen_write(last);
                }
                last.hash = Some(hash);
                self.detile(tiled);
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::TexChanged, size as u64);
                size
            });
        }
        // SAFETY: committed memory of the texture's layout size, and it
        // stays committed while `_mapped` is held.
        let tiled = unsafe { std::slice::from_raw_parts(self.memory, size) };
        let hash = blake3::hash(tiled);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::TexHashed, size as u64);
        if last.hash == Some(hash) {
            return size;
        }
        if unseen && last.hash.is_some() {
            self.unseen_write(last);
        }
        last.hash = Some(hash);
        self.detile(tiled);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::TexChanged, size as u64);
        size
    }

    /// The texture's memory changed and the guard says nothing wrote it: it
    /// is hashed at every check for the next frames, the longer the more
    /// often this happens (a texture streamed in once is soon guarded
    /// again, a movie's is not).
    fn unseen_write(&self, last: &mut Last) {
        let frame = crate::frame::current();
        let more = if frame < last.unguarded { 120 } else { 16 };
        #[cfg(feature = "diagnostics")]
        {
            use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
            static SEEN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 24 {
                // SAFETY: plain data filled in by the query.
                let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
                // SAFETY: a valid out pointer of the right size.
                unsafe { VirtualQuery(self.memory.cast(), &mut info, size_of_val(&info)) };
                tracing::info!(
                    frame,
                    memory = ?self.memory,
                    size = self.layout.size,
                    protection = format_args!("{:#x}", info.Protect),
                    kind = format_args!("{:#x}", info.Type),
                    run = info.RegionSize,
                    desc = ?self.layout.desc,
                    "a guarded texture changed and no write to it was seen"
                );
            }
        }
        last.unguarded = frame + more;
    }

    /// A refresh while the runtime is remapping title memory ([`no_wait`]):
    /// the texture is read through the kernel, which fails if a page of it
    /// is not there at this moment. Then nothing is taken and the texture
    /// is looked at again at its next refresh (what was learnt about writes
    /// to it is forgotten, so that it is not passed over as unwritten).
    /// Returns the bytes read.
    fn refresh_unlocked(&self, last: &mut Last, size: usize) -> usize {
        use std::sync::atomic::Ordering::Relaxed;
        let read = with_read(size, |read| {
            if !crate::host::read_into(self.memory, read) {
                return false;
            }
            let hash = blake3::hash(read);
            if last.hash != Some(hash) {
                last.hash = Some(hash);
                self.detile(read);
            }
            true
        });
        if read {
            UNLOCKED[0].fetch_add(1, Relaxed);
            size
        } else {
            UNLOCKED[1].fetch_add(1, Relaxed);
            last.asked = 0;
            0
        }
    }

    /// Detiles `tiled` (the texture's memory) into the staging buffer.
    fn detile(&self, tiled: &[u8]) {
        self.dirty.store(true, std::sync::atomic::Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        if tiled.iter().all(|&b| b == 0) {
            tracing::debug!(
                memory = ?self.memory,
                desc = ?self.layout.desc,
                "a sampled texture's memory is all zero (not streamed yet, or a failed BCPack read)"
            );
        }
        if let Some(gd) = &self.gpu
            && tiled.len() <= gd.tiled_size
            && let Some(host) = crate::host::host()
            && let Some(act) = alloc_detile_slice(host, gd.total, tiled.len() as u64, gd.table_bytes.len() as u64)
        {
            // SAFETY: `act.arena` has space at `tiled_off` and `tables_off` for this slice.
            unsafe {
                std::ptr::copy_nonoverlapping(tiled.as_ptr(), act.arena.tiled_ptr.add(act.tiled_off as usize), tiled.len());
                std::ptr::copy_nonoverlapping(gd.table_bytes.as_ptr(), act.arena.tables_ptr.add(act.tables_off as usize), gd.table_bytes.len());
            }
            *gd.active.lock().unwrap_or_else(|e| e.into_inner()) = Some(act);
            PENDING_DETILES
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(gd.clone());
            return;
        }
        for (i, (footprint, &rows)) in self.footprints.iter().zip(&self.rows).enumerate() {
            let (mip, slice) = self.part(i);
            let f = footprint.Footprint;
            let pitch = f.RowPitch as usize;
            let len = pitch * rows as usize * f.Depth as usize;
            // SAFETY: the subresource's part of the mapped staging buffer.
            let linear = unsafe {
                std::slice::from_raw_parts_mut(self.data.add(footprint.Offset as usize), len)
            };
            if let Err(e) =
                self.layout
                    .detile(tiled, mip + self.drop, slice, linear, pitch, pitch * rows as usize)
            {
                tracing::warn!(?e, mip, slice, "texture not detiled");
                return;
            }
        }
    }
}

/// Lets go of a title texture's staging buffer (lists that recorded an
/// upload from it hold it until they have run); the next upload makes one
/// anew.
pub(crate) fn unstage(resource: This) {
    let mut map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(map) = map.as_mut() {
        map.remove(&(resource as usize));
    }
}

/// Has the next list that uploads a title texture with a staging buffer
/// copy it whole, changed or not since: what the check at a submission
/// finds changed is copied by the next list that samples the texture
/// through a table, and there may be none for one that shaders now pick by
/// index alone.
pub(crate) fn upload_again(resource: This) {
    let staging = {
        let map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
        map.as_ref().and_then(|map| map.get(&(resource as usize)).cloned())
    };
    if let Some(staging) = staging {
        staging.uploaded.store(false, std::sync::atomic::Ordering::Relaxed);
        staging.last.lock().unwrap_or_else(|e| e.into_inner()).partial = None;
    }
}

/// Whether a title texture has a staging buffer: a list recorded its
/// upload, and the lists that sample it check it at submission.
pub(crate) fn is_staged(resource: This) -> bool {
    let map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    map.as_ref().is_some_and(|map| map.contains_key(&(resource as usize)))
}

/// The bytes of a title texture's memory, and whether all of it is mapped,
/// if the texture has been staged for upload.
pub(crate) fn staged(resource: This) -> Option<(u64, bool)> {
    let s = {
        let map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
        map.as_ref()?.get(&(resource as usize))?.clone()
    };
    Some((s.size as u64, committed(s.memory, s.size)))
}

/// The first mip a title texture's staging buffer holds; `u32::MAX` without
/// one.
fn staged_from(resource: This) -> u32 {
    let map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    map.as_ref()
        .and_then(|map| map.get(&(resource as usize)))
        .map_or(u32::MAX, |s| if s.first == 0 { 0 } else { s.first + s.drop })
}

/// Whether `[at, at + len)` is committed memory (streamed textures may be
/// unmapped until their pages arrive).
pub(crate) fn committed(at: *const u8, len: usize) -> bool {
    if by_query() {
        return committed_by_query(at, len);
    }
    if len == 0 {
        return true;
    }
    let (there, of) = readable(at as usize, len, true);
    there == of
}

/// Whether the two questions above and below are put to `VirtualQuery`, as
/// they were (`VICTORY_COMMITTED_QUERY=1`). `VirtualQuery` answers with the
/// length of the run of pages in the same state, which it finds by walking
/// the page tables to the run's end: 8.8 ms for one question in the title's
/// 1.1 GB block (round 6). The pass over the heap's views asks three or
/// more of them for every texture slot that is due, 3,000 slots a frame
/// when the card has no room (run 75): that pass then ran 208-264 ms, and
/// while it ran the submitting thread's write-watch askings waited behind
/// the walks (run 76: 8-22 askings a frame of 6-21 ms each, 46-172 ms).
fn by_query() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_COMMITTED_QUERY").is_some_and(|v| v == "1"))
}

/// Of the kernel's pages that hold `[at, at + len)` (`len > 0`): how many
/// can be read, and how many there are; with `all`, it stops at the first
/// that cannot. One question to the kernel for up to 256 pages at once
/// (`QueryWorkingSetEx`: the state of each page asked about, no walk); a
/// page not in the working set may still be there (never touched, or
/// trimmed), and a one-byte read through the kernel says.
/// A page that is committed and may not be read counts as not there, which
/// is what the callers ask for: they read or write the memory next.
fn readable(at: usize, len: usize, all: bool) -> (usize, usize) {
    use windows_sys::Win32::System::ProcessStatus::{K32QueryWorkingSetEx, PSAPI_WORKING_SET_EX_INFORMATION};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    const KERNEL_PAGE: usize = 4096;
    let (first, last) = (at / KERNEL_PAGE, at.saturating_add(len - 1) / KERNEL_PAGE);
    let of = last - first + 1;
    let mut there = 0;
    // SAFETY: plain data.
    let mut info: [PSAPI_WORKING_SET_EX_INFORMATION; 256] = unsafe { std::mem::zeroed() };
    let mut page = first;
    while page <= last {
        let n = (last - page + 1).min(info.len());
        for (i, entry) in info[..n].iter_mut().enumerate() {
            entry.VirtualAddress = ((page + i) * KERNEL_PAGE) as *mut _;
        }
        // SAFETY: `n` entries of the size given; our own process.
        let asked = unsafe {
            K32QueryWorkingSetEx(
                GetCurrentProcess(),
                info.as_mut_ptr().cast(),
                (n * size_of::<PSAPI_WORKING_SET_EX_INFORMATION>()) as u32,
            )
        } != 0;
        for (i, entry) in info[..n].iter().enumerate() {
            // Bit 0 of the answer: the page is in the working set.
            // SAFETY: plain data the query filled in.
            let valid = asked && unsafe { entry.VirtualAttributes.Flags } & 1 != 0;
            let mut byte = [0u8];
            if valid || crate::host::read_into(((page + i) * KERNEL_PAGE) as *const u8, &mut byte) {
                there += 1;
            } else if all {
                return (there, of);
            }
        }
        page += n;
    }
    (there, of)
}

fn committed_by_query(at: *const u8, len: usize) -> bool {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, VirtualQuery};
    let mut p = at as usize;
    let end = p + len;
    while p < end {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery(p as *const _, &mut info, size_of_val(&info)) };
        if n == 0 || info.State != MEM_COMMIT {
            return false;
        }
        p = info.BaseAddress as usize + info.RegionSize;
    }
    true
}

/// How many bytes of `[at, at + len)` are committed memory: all of a
/// texture that is there, some of one streaming in (its smaller mips lie
/// at the start of its memory, and their pages are mapped first), none of
/// one not there. With neither the first nor the last page committed the
/// answer is none without a look at the pages between (two queries for the
/// slots whose texture is away, which are asked again and again).
pub(crate) fn mapped_bytes(at: *const u8, len: usize) -> u64 {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, VirtualQuery};
    if len == 0 {
        return 0;
    }
    let start = at as usize;
    let end = start.saturating_add(len);
    if !committed(at, 1) && !committed((end - 1) as *const u8, 1) {
        return 0;
    }
    if !by_query() {
        static BY_PAGE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *BY_PAGE.get_or_init(|| std::env::var_os("VICTORY_MAPPED_BY_PAGE").is_some_and(|v| v == "1")) {
            // By page, without the walk: whole pages, cut to the range.
            let (there, _) = readable(start, len, false);
            return (there as u64 * 4096).min(len as u64);
        }
        // By 64 KiB block, one page asked of each: the title's memory is
        // mapped in blocks of that size (the console's page), and the
        // answer is a measure of how much of a texture has arrived, not a
        // promise that every byte can be read (the upload reads through the
        // kernel). By page, a texture half there cost a failed kernel read
        // for each of its missing pages, every frame it stayed due: 1,663
        // textures "uploaded in part" kept the pass over the heap's views at
        // 90-160 ms a frame (run 81). `VICTORY_MAPPED_BY_PAGE=1`: by page.
        const BLOCK: usize = 64 << 10;
        let mut there = 0u64;
        let mut block = start & !(BLOCK - 1);
        while block < end {
            let (lo, hi) = (block.max(start), block.saturating_add(BLOCK).min(end));
            if readable(lo, 1, true).0 == 1 {
                there += (hi - lo) as u64;
            }
            block = block.saturating_add(BLOCK);
        }
        return there;
    }
    let (mut p, mut there) = (start, 0u64);
    while p < end {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery(p as *const _, &mut info, size_of_val(&info)) };
        let next = (info.BaseAddress as usize).saturating_add(info.RegionSize).min(end);
        if n == 0 || next <= p {
            break;
        }
        if info.State == MEM_COMMIT {
            there += (next - p) as u64;
        }
        p = next;
    }
    there
}

/// Whether the texture refreshes of a list are done together at its
/// submission (`VICTORY_TEXTURE_BATCH=0`: one by one, as before).
pub(crate) fn batched() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_BATCH").is_none_or(|v| v != "0"))
}

/// Since the frame line last asked: batches that read in place, the
/// textures they read, and the threads they used.
pub(crate) static BATCHES: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Brings `stagings` up to date ([`Staging::refresh`] for each), reading
/// those that are read in place together: title memory is held still once
/// for all of them, and they are hashed and detiled on several threads.
///
/// One by one, each waited for the runtime to finish a remapping, and in
/// the opening cutscene the runtime remaps for most of every frame: 95% of
/// the 400-1,800 ms a frame the texture step took was that wait (run
/// `pool_try3`: 770.8 of 802.4 ms, 1,057.7 of 1,079.9). The read itself
/// ran on the submitting thread alone.
pub(crate) fn refresh_all(stagings: &[Arc<Staging>]) {
    use std::sync::atomic::Ordering::Relaxed;
    if stagings.is_empty() {
        return;
    }
    crate::zone!("texture refreshes");
    let started = std::time::Instant::now();
    let mut read = 0;
    let spare = std::thread::available_parallelism().map_or(1, |n| n.get() / 2).clamp(1, 12);
    // What the write watch and the guards settle needs nothing held: run in
    // parallel when multiple textures are submitted so write-watched detiling
    // does not stall the submitting thread.
    let waiting: Vec<&Staging> = if stagings.len() <= 2 || spare <= 1 {
        let mut waiting = Vec::new();
        for staging in stagings {
            let whole = std::time::Instant::now();
            match staging.refresh_timed(true) {
                usize::MAX => waiting.push(staging.as_ref()),
                n => read += n,
            }
            REFRESH_WAITS[3].fetch_add(whole.elapsed().as_micros() as u64, Relaxed);
        }
        waiting
    } else {
        let threads = stagings.len().div_ceil(2).min(spare);
        let next = std::sync::atomic::AtomicUsize::new(0);
        let total = std::sync::atomic::AtomicUsize::new(0);
        let waiting = Mutex::new(Vec::new());
        let work = || {
            let mut local_wait = Vec::new();
            while let Some(staging) = stagings.get(next.fetch_add(1, Relaxed)) {
                let whole = std::time::Instant::now();
                match staging.refresh_timed(true) {
                    usize::MAX => local_wait.push(staging.as_ref()),
                    n => {
                        total.fetch_add(n, Relaxed);
                    }
                }
                REFRESH_WAITS[3].fetch_add(whole.elapsed().as_micros() as u64, Relaxed);
            }
            if !local_wait.is_empty() {
                waiting.lock().unwrap_or_else(|e| e.into_inner()).extend(local_wait);
            }
        };
        std::thread::scope(|scope| {
            for _ in 1..threads {
                scope.spawn(work);
            }
            work();
        });
        read += total.load(Relaxed);
        waiting.into_inner().unwrap_or_else(|e| e.into_inner())
    };
    if !waiting.is_empty() {
        let held = std::time::Instant::now();
        let _mapped = waited(2, crate::watch::title_memory_reading);
        // The wait is every texture's, as it was when each took the lock.
        REFRESH_WAITS[3].fetch_add(held.elapsed().as_micros() as u64, Relaxed);
        let threads = waiting.len().min(spare);
        BATCHES[0].fetch_add(1, Relaxed);
        BATCHES[1].fetch_add(waiting.len() as u64, Relaxed);
        BATCHES[2].fetch_add(threads as u64, Relaxed);
        let total = std::sync::atomic::AtomicUsize::new(0);
        let next = std::sync::atomic::AtomicUsize::new(0);
        let work = || {
            while let Some(staging) = waiting.get(next.fetch_add(1, Relaxed)) {
                total.fetch_add(staging.read_held(), Relaxed);
            }
        };
        if threads <= 1 {
            work();
        } else {
            std::thread::scope(|scope| {
                for _ in 1..threads {
                    scope.spawn(work);
                }
                work();
            });
        }
        read += total.load(Relaxed);
    }
    let preparing = &crate::host::PREPARING;
    preparing[2].fetch_add(started.elapsed().as_micros() as u64, Relaxed);
    preparing[3].fetch_add(read as u64, Relaxed);
    flush_gpu_detiles();
}

/// Submits any queued GPU compute detile dispatches on `host.queue` before
/// the title's command lists execute `CopyTextureRegion`.
fn flush_gpu_detiles() {
    use std::sync::atomic::Ordering::Relaxed;
    let pending = {
        let mut q = PENDING_DETILES.lock().unwrap_or_else(|e| e.into_inner());
        if q.is_empty() {
            return;
        }
        std::mem::take(&mut *q)
    };
    let (Some(h), Some((root, pso))) = (host(), crate::host::detile_pipeline()) else {
        return;
    };
    struct Ring {
        allocs: [ID3D12CommandAllocator; 4],
        list: ID3D12GraphicsCommandList,
        fence: ID3D12Fence,
        values: [u64; 4],
        next: u64,
        kept: [Vec<Arc<DetileArena>>; 4],
    }
    // SAFETY: D3D12 command objects used exclusively under `RING` mutex.
    unsafe impl Send for Ring {}
    static RING: Mutex<Option<Ring>> = Mutex::new(None);

    let mut guard = RING.lock().unwrap_or_else(|e| e.into_inner());
    let ring = match guard.as_mut() {
        Some(r) => r,
        None => {
            let make = || -> Option<Ring> {
                // SAFETY: live device.
                unsafe {
                    let a0: ID3D12CommandAllocator =
                        h.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).ok()?;
                    let a1: ID3D12CommandAllocator =
                        h.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).ok()?;
                    let a2: ID3D12CommandAllocator =
                        h.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).ok()?;
                    let a3: ID3D12CommandAllocator =
                        h.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).ok()?;
                    let list: ID3D12GraphicsCommandList = h
                        .device
                        .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &a0, None)
                        .ok()?;
                    let _ = list.Close();
                    let fence: ID3D12Fence = h.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
                    Some(Ring {
                        allocs: [a0, a1, a2, a3],
                        list,
                        fence,
                        values: [0; 4],
                        next: 1,
                        kept: [Vec::new(), Vec::new(), Vec::new(), Vec::new()],
                    })
                }
            };
            let Some(r) = make() else { return };
            *guard = Some(r);
            guard.as_mut().unwrap()
        }
    };

    let slot = (ring.next as usize) & 3;
    let wait_val = ring.values[slot];
    // SAFETY: live fence, allocator, list, and queue.
    unsafe {
        if wait_val > 0 && ring.fence.GetCompletedValue() < wait_val {
            while ring.fence.GetCompletedValue() < wait_val {
                std::thread::yield_now();
            }
        }
        ring.kept[slot].clear();
        if ring.allocs[slot].Reset().is_err() {
            return;
        }
        if ring.list.Reset(&ring.allocs[slot], Some(pso)).is_err() {
            return;
        }
        ring.list.SetComputeRootSignature(root);
        ring.list.SetPipelineState(pso);

        let mut kept_arenas: Vec<Arc<DetileArena>> = Vec::new();
        let mut transitioned: Vec<Arc<DetileArena>> = Vec::new();
        for gd in &pending {
            let guard = gd.active.lock().unwrap_or_else(|e| e.into_inner());
            let Some(act) = guard.as_ref() else { continue };
            if !transitioned.iter().any(|a| Arc::ptr_eq(a, &act.arena)) {
                let before = if act.arena.in_copy_source.load(Relaxed) {
                    D3D12_RESOURCE_STATE_COPY_SOURCE
                } else {
                    D3D12_RESOURCE_STATE_COMMON
                };
                let to_uav = crate::host::transition(&act.arena.linear_gpu, before, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                ring.list.Barred(&[to_uav]);
                transitioned.push(act.arena.clone());
                kept_arenas.push(act.arena.clone());
            }
            ring.list.SetComputeRootShaderResourceView(1, act.arena.tiled_va + act.tiled_off);
            ring.list.SetComputeRootUnorderedAccessView(3, act.arena.linear_va + act.linear_off);
            for d in &gd.dispatches {
                let consts: [u32; 8] = [
                    d.base_off,
                    d.width,
                    d.height,
                    d.elem_bytes,
                    d.row_pitch,
                    d.out_off,
                    d.rows_table_off,
                    d.tiled_len,
                ];
                ring.list.SetComputeRoot32BitConstants(0, 8, consts.as_ptr().cast(), 0);
                ring.list.SetComputeRootShaderResourceView(2, act.arena.tables_va + act.tables_off + d.tables_off);
                ring.list.Dispatch(d.width.div_ceil(8), d.height.div_ceil(8), 1);
            }
        }
        for arena in &transitioned {
            let to_copy = crate::host::transition(
                &arena.linear_gpu,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            );
            ring.list.Barred(&[to_copy]);
            arena.in_copy_source.store(true, Relaxed);
        }

        if ring.list.Close().is_err() {
            return;
        }
        let cmd: ID3D12CommandList = windows::core::Interface::cast(&ring.list).unwrap();
        h.queue.ExecuteCommandLists(&[Some(cmd)]);
        let sig = ring.next;
        ring.next += 1;
        ring.values[slot] = sig;
        ring.kept[slot] = kept_arenas;
        let _ = h.queue.Signal(&ring.fence, sig);
    }
}

/// Whether staging memory is cut from big upload buffers
/// (`VICTORY_STAGING_POOL=0`: a committed buffer per texture, as before).
fn pooled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_STAGING_POOL").is_none_or(|v| v != "0"))
}

/// The size of a block of upload memory staging buffers are cut from, and
/// the unit they are cut on (a page; copies want 512).
const BLOCK: u64 = 64 << 20;
const GRAIN: u64 = 4096;

/// A block of upload memory, mapped for its life, and what is free in it.
struct Block {
    buffer: ID3D12Resource,
    data: usize,
    ranges: crate::ranges::Ranges,
}
// SAFETY: a free-threaded D3D12 object and the address of its mapping.
unsafe impl Send for Block {}

/// The blocks, never given back to the host (their ranges are).
static BLOCKS: Mutex<Vec<Block>> = Mutex::new(Vec::new());
/// Staging buffers cut from blocks and their bytes, and blocks made, since
/// the start.
pub(crate) static POOLED: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// A staging buffer's range of a block; dropping it gives the range back.
struct Piece {
    block: usize,
    offset: u64,
    len: u64,
}

impl Drop for Piece {
    fn drop(&mut self) {
        let mut blocks = BLOCKS.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(block) = blocks.get_mut(self.block) {
            block.ranges.give(self.offset, self.len);
        }
    }
}

/// Upload memory for a staging buffer of `total` bytes: the buffer and its
/// mapping, the offset of the staging buffer's first byte in both, and its
/// range if it was cut from a block. A committed upload buffer per texture
/// was most of what the pass over textures picked by index did in the
/// opening cutscene: 1,000-2,200 of them a frame at about 0.5 ms each, the
/// host mapping each into the process while the title remapped its own
/// memory (run `dl_diag1`). Buffers of a quarter block and more are still
/// made each on its own.
fn upload_memory(total: u64) -> Option<(ID3D12Resource, *mut u8, u64, Option<Piece>)> {
    use std::sync::atomic::Ordering::Relaxed;
    let host = host()?;
    let len = total.max(1).next_multiple_of(GRAIN);
    if !pooled() || len > BLOCK / 4 {
        let (buffer, data) = host.upload_buffer(total)?;
        return Some((buffer, data, 0, None));
    }
    let mut blocks = BLOCKS.lock().unwrap_or_else(|e| e.into_inner());
    // The newest block first: the older ones are full but for holes.
    let found = blocks
        .iter_mut()
        .enumerate()
        .rev()
        .find_map(|(i, b)| b.ranges.take(len, GRAIN).map(|offset| (i, offset)));
    let (block, offset) = match found {
        Some(found) => found,
        None => {
            let (buffer, data) = host.upload_buffer(BLOCK)?;
            let index = blocks.len();
            crate::host::name(&buffer, || format!("staging block {index}"));
            let mut ranges = crate::ranges::Ranges::new(BLOCK);
            let offset = ranges.take(len, GRAIN)?;
            blocks.push(Block { buffer, data: data as usize, ranges });
            POOLED[2].fetch_add(1, Relaxed);
            (index, offset)
        }
    };
    POOLED[0].fetch_add(1, Relaxed);
    POOLED[1].fetch_add(len, Relaxed);
    let b = &blocks[block];
    Some((b.buffer.clone(), b.data as *mut u8, offset, Some(Piece { block, offset, len })))
}

fn make_gpu_detile(
    _host: &crate::host::Host,
    layout: &victory_formats::texture::Layout,
    footprints: &[D3D12_PLACED_SUBRESOURCE_FOOTPRINT],
    base: u64,
    total: u64,
    host_mips: u32,
    host_first: u32,
    drop: u32,
    tiled_size: usize,
) -> Option<Arc<GpuDetile>> {
    if !gpu_detile_on()
        || tiled_size < 262_144
        || total > DETILE_ARENA_LINEAR
        || (tiled_size as u64) > DETILE_ARENA_TILED
        || layout.desc.swizzle == victory_formats::texture::Swizzle::LINEAR
        || crate::host::detile_pipeline().is_none()
    {
        return None;
    }
    let mips_per_slice = host_mips.checked_sub(host_first)?;
    if mips_per_slice == 0 {
        return None;
    }
    let mut table_bytes: Vec<u8> = Vec::new();
    let mut dispatches = Vec::with_capacity(footprints.len());
    let mut local_footprints = Vec::with_capacity(footprints.len());
    for (i, fp) in footprints.iter().enumerate() {
        let host_mip = host_first + (i as u32 % mips_per_slice);
        let slice = i as u32 / mips_per_slice;
        let title_mip = host_mip + drop;
        let (base_off, width, height, elem_bytes, cols, rows) =
            layout.gpu_detile_tables(title_mip, slice)?;
        let out_off = u32::try_from(fp.Offset.checked_sub(base)?).ok()?;
        let tables_off = table_bytes.len() as u64;
        for &c in &cols {
            table_bytes.extend_from_slice(&c.to_le_bytes());
        }
        let rows_table_off = (cols.len() * 4) as u32;
        for &r in &rows {
            table_bytes.extend_from_slice(&r.to_le_bytes());
        }
        // Align each subresource's table start to 16 bytes for root SRV.
        while table_bytes.len() % 16 != 0 {
            table_bytes.push(0);
        }
        let mut lfp = *fp;
        lfp.Offset = u64::from(out_off);
        local_footprints.push(lfp);
        dispatches.push(DetileDispatch {
            base_off,
            width,
            height,
            elem_bytes,
            row_pitch: fp.Footprint.RowPitch,
            out_off,
            tables_off,
            rows_table_off,
            tiled_len: u32::try_from(tiled_size).ok()?,
        });
    }
    if table_bytes.is_empty() || dispatches.is_empty() || (table_bytes.len() as u64) > DETILE_ARENA_TABLES {
        return None;
    }
    Some(Arc::new(GpuDetile {
        total,
        tiled_size,
        table_bytes,
        footprints: local_footprints,
        dispatches,
        active: Mutex::new(None),
    }))
}

/// The staging state of a title texture from mip `first` on, made on first
/// use (and made anew for larger mips than the one there holds).
fn staging(resource: This, texture: &ID3D12Resource, first: u32) -> Option<Arc<Staging>> {
    let mut map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    let map = map.get_or_insert_with(HashMap::new);
    if let Some(s) = map.get(&(resource as usize))
        && (s.first == 0 || s.first + s.drop <= first)
    {
        return Some(s.clone());
    }
    let (memory, desc) = crate::resource::texture_memory(resource)?;
    let Some(layout) = crate::resource::texture_layout(&desc).map(|t| t.planes[0].layout.clone())
    else {
        once!(
            ?desc,
            "texture contents without a console layout not uploaded"
        );
        return None;
    };
    if layout.desc.swizzle.xor() {
        once!(?desc, "texture contents in an XOR mode not uploaded");
        return None;
    }
    let host = host()?;
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    let host_mips = u32::from(d.MipLevels);
    let drop = layout.desc.mips.saturating_sub(host_mips);
    let wanted_title = first.max(drop);
    // Only where the title's layout can end behind the smaller mips.
    let host_first = if wanted_title < layout.desc.mips && layout.bytes_from(wanted_title) < layout.size {
        wanted_title - drop
    } else {
        0
    };
    let size = layout.bytes_from(host_first + drop) as usize;
    let count = if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        host_mips
    } else {
        host_mips * u32::from(d.DepthOrArraySize) - host_first
    };
    let mut footprints = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); count as usize];
    let mut rows = vec![0u32; count as usize];
    let mut total = 0;
    // SAFETY: outputs for `count` subresources.
    unsafe {
        host.device.GetCopyableFootprints(
            &d,
            host_first,
            count,
            0,
            Some(footprints.as_mut_ptr()),
            Some(rows.as_mut_ptr()),
            None,
            Some(&mut total),
        );
    }
    let making = std::time::Instant::now();
    let (buffer, data, base, piece) = upload_memory(total)?;
    for footprint in &mut footprints {
        footprint.Offset += base;
    }
    STAGING_MADE[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    STAGING_MADE[1].fetch_add(making.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
    if piece.is_none() {
        crate::host::name(&buffer, || {
            format!(
                "staging of {resource:?} {}x{}x{} f{}",
                d.Width, d.Height, d.DepthOrArraySize, d.Format.0
            )
        });
    }
    tracing::debug!(?desc, total, "texture contents uploaded from title memory");
    STAGED[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    STAGED[1].fetch_add(total, std::sync::atomic::Ordering::Relaxed);
    let gpu = make_gpu_detile(host, &layout, &footprints, base, total, host_mips, host_first, drop, size);
    let s = Arc::new(Staging {
        buffer,
        gpu,
        #[cfg(feature = "diagnostics")]
        total,
        data,
        footprints,
        rows,
        layout,
        mips: host_mips,
        drop,
        first: host_first,
        size,
        bytes: total,
        memory,
        last: Mutex::default(),
        dirty: std::sync::atomic::AtomicBool::new(true),
        uploaded: std::sync::atomic::AtomicBool::new(false),
        used: std::sync::atomic::AtomicU64::new(crate::host::moment()),
        piece,
    });
    map.insert(resource as usize, s.clone());
    Some(s)
}

#[cfg(test)]
mod title_memory_tests {
    use super::with_title;

    /// Title memory whose tail is reserved and not committed reads through
    /// the copy as its bytes and then zeros, without a fault; so does
    /// memory a page of which is taken away between two reads, and the
    /// zeros are zeros whatever the read buffer held before.
    #[test]
    fn an_uncommitted_tail_reads_as_zeros() {
        use windows_sys::Win32::System::Memory::*;
        const HEAD: usize = 0xb_0000;
        const SIZE: usize = 0x20_0000;
        // SAFETY: a private reservation of our own; only committed pages
        // are written in place, and nothing else reads them in place.
        unsafe {
            // The read buffer holds something else first.
            let other = vec![0x77u8; SIZE];
            with_title(other.as_ptr(), SIZE, |bytes| assert!(bytes.iter().all(|&b| b == 0x77)));
            let base = VirtualAlloc(std::ptr::null(), SIZE, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
            assert!(!base.is_null());
            assert_eq!(VirtualAlloc(base.cast(), HEAD, MEM_COMMIT, PAGE_READWRITE), base.cast());
            base.write_bytes(0x5a, HEAD);
            with_title(base, SIZE, |bytes| {
                assert!(bytes[..HEAD].iter().all(|&b| b == 0x5a), "what is mapped");
                assert!(bytes[HEAD..].iter().all(|&b| b == 0), "what is not: zeros");
            });
            // The title takes a page in the middle away: zeros from then
            // on, the rest as before.
            assert_ne!(VirtualFree(base.add(0x4_0000).cast(), 0x1_0000, MEM_DECOMMIT), 0);
            with_title(base, SIZE, |bytes| {
                assert!(bytes[..0x4_0000].iter().all(|&b| b == 0x5a));
                assert!(bytes[0x4_0000..0x5_0000].iter().all(|&b| b == 0));
                assert!(bytes[0x5_0000..HEAD].iter().all(|&b| b == 0x5a));
                assert!(bytes[HEAD..].iter().all(|&b| b == 0));
            });
            assert_ne!(VirtualFree(base.cast(), 0, MEM_RELEASE), 0);
        }
    }

    /// The texture both device-loss runs named last (16 texels wide, 4 or 8
    /// high, format 10, layout 0x100, console flags 0x300000; its memory
    /// began 0x300 into a page in run 73 and 0x700 in run 72, and here also
    /// 0xf00, so that a page line runs through it): what the detiling is
    /// given and what it writes are the same read in place and read through
    /// the copy, and the rows it writes end where the staging buffer the
    /// host sizes for it ends (896 bytes for 4 rows of 128 bytes 256 apart,
    /// 1,920 for 8).
    #[test]
    fn the_small_texture_of_runs_72_and_73_detiles_the_same_both_ways() {
        use windows_sys::Win32::System::Memory::*;
        for (height, within) in [(4u32, 0x300usize), (8, 0x700), (4, 0xf00), (8, 0xf00)] {
            // The description as the log printed it, word for word.
            let words: [u32; 14] = [3, 0, 0, 0, 16, 0, height, 65537, 10, 1, 0, 256, 3_145_728, 0];
            // SAFETY: fourteen words are a resource description (56 bytes,
            // plain numbers).
            let desc: crate::resource::ResourceDesc = unsafe { std::mem::transmute(words) };
            let layout = crate::resource::texture_layout(&desc)
                .expect("a console layout")
                .planes[0]
                .layout
                .clone();
            let size = layout.size as usize;
            let (row, pitch) = (16 * 8, 256usize);
            assert!(size >= row * height as usize, "the layout holds every texel");
            // Committed pages and a reserved one after them; the texture
            // begins `within` bytes into the first, as the title placed it.
            // SAFETY: our own reservation; the committed part is written
            // and read in place, by this thread alone.
            unsafe {
                let pages = size.div_ceil(4096) + 1;
                let base = VirtualAlloc(std::ptr::null(), (pages + 1) * 4096, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
                assert!(!base.is_null());
                assert_eq!(VirtualAlloc(base.cast(), pages * 4096, MEM_COMMIT, PAGE_READWRITE), base.cast());
                for i in 0..pages * 4096 {
                    base.add(i).write((i * 7 + i / 251) as u8);
                }
                let memory = base.add(within);
                let in_place = std::slice::from_raw_parts(memory, size);
                // The bytes: the same in place and through the copy.
                with_title(memory, size, |copied| assert_eq!(copied, in_place));
                // What the detiling writes: the same, and inside the bytes
                // the host's staging buffer for this texture has.
                let staged = (height as usize - 1) * pitch + row;
                assert_eq!(staged, if height == 4 { 896 } else { 1920 });
                let detile = |tiled: &[u8]| {
                    // The slice `Staging::detile` hands over: whole rows.
                    let mut linear = vec![0xeeu8; pitch * height as usize];
                    layout
                        .detile(tiled, 0, 0, &mut linear, pitch, pitch * height as usize)
                        .expect("detiled");
                    linear
                };
                let direct = detile(in_place);
                let through = with_title(memory, size, |copied| detile(copied));
                assert_eq!(direct, through);
                for y in 0..height as usize {
                    assert!(direct[y * pitch..][..row].iter().any(|&b| b != 0xee), "row {y} written");
                    assert!(direct[y * pitch + row..(y + 1) * pitch].iter().all(|&b| b == 0xee), "nothing past row {y}");
                }
                // A buffer of exactly the staged bytes is enough.
                let mut exact = vec![0u8; staged];
                layout
                    .detile(in_place, 0, 0, &mut exact, pitch, pitch * height as usize)
                    .expect("the staging buffer's bytes are enough");
                assert_ne!(VirtualFree(base.cast(), 0, MEM_RELEASE), 0);
            }
        }
    }
}
