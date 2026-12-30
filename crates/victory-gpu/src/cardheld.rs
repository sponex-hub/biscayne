//! Real local-VRAM tracking via Windows PDH GPU Process Memory counters
//! (`VICTORY_CARD_RESIDENT`, on by default for <= 10 GiB cards).
//!
//! `IDXGIAdapter3::QueryVideoMemoryInfo` counts OS-evicted allocations in
//! system RAM as process usage, hiding PCIe thrashing. When local usage is
//! more than 128 MiB below total counted usage while the GPU is >= 85% full,
//! `room()` clamps the texture budget to what actually fits on the card.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

const OFF_LEAST: u64 = 128 << 20;
const GROW: u64 = 32 << 20;
const NEAR: u64 = 64 << 20;
const FLOOR_SIXTEENTHS: u64 = 12;
const FULL_TWENTIETHS: u64 = 17;
const FAILS_DROP: u32 = 5;
const TEN_GIB: u64 = 10 << 30;

static ROOM: AtomicU64 = AtomicU64::new(0);
static SEEN: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

pub(crate) fn room() -> Option<u64> {
    Some(ROOM.load(Relaxed)).filter(|&r| r != 0)
}

pub(crate) fn budget_with_room(budget: u64, room: Option<u64>) -> u64 {
    match room {
        Some(room) if room < budget => room,
        _ => budget,
    }
}

fn full(taken: u64, size: u64) -> bool {
    size != 0 && taken >= size / 20 * FULL_TWENTIETHS
}

fn next_room(room: Option<u64>, system: u64, used: u64, off: u64, on: u64) -> Option<u64> {
    if system == 0 {
        return None;
    }
    let floor = system / 16 * FLOOR_SIXTEENTHS;
    let next = if off >= OFF_LEAST {
        on.max(floor)
    } else {
        let room = room?;
        if used.saturating_add(NEAR) >= room {
            room.saturating_add(GROW).max(on)
        } else {
            room
        }
    };
    (next < system).then_some(next)
}

fn status_holds(status: u32) -> bool {
    use windows_sys::Win32::System::Performance::{PDH_CSTATUS_NEW_DATA, PDH_CSTATUS_VALID_DATA};
    status == PDH_CSTATUS_VALID_DATA || status == PDH_CSTATUS_NEW_DATA
}

#[derive(Default)]
struct Fails(u32);

impl Fails {
    fn note(&mut self, ok: bool) -> bool {
        if ok {
            self.0 = 0;
            return false;
        }
        self.0 = self.0.saturating_add(1);
        self.0 == FAILS_DROP
    }
}

fn asked(dedicated_bytes: u64) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("VICTORY_CARD_RESIDENT").as_deref() {
        Ok("1") => true,
        Ok("0") => false,
        _ => dedicated_bytes > 0 && dedicated_bytes <= TEN_GIB,
    })
}

pub(crate) fn start() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    if ONCE.is_completed() {
        return;
    }
    let Some(host) = crate::host::host() else {
        return;
    };
    let Some((dedicated_bytes, _)) = host.adapter_info() else {
        return;
    };
    if !asked(dedicated_bytes) {
        return;
    }
    ONCE.call_once(|| {
        let _ = std::thread::Builder::new()
            .name("biscayne-card-held".into())
            .spawn(watch_guarded);
    });
}

fn watch_guarded() {
    if std::panic::catch_unwind(watch).is_err() {
        ROOM.store(0, Relaxed);
        SEEN[0].store(0, Relaxed);
        SEEN[1].store(0, Relaxed);
    }
}

fn watch() {
    let Some(host) = crate::host::host() else { return };
    let Some((size, luid_pair)) = host.adapter_info() else { return };
    let luid = Some(luid_pair);
    let pid = std::process::id();
    let Some(counters) = Counters::open(pid) else {
        return;
    };
    tracing::info!(
        dedicated_mb = size >> 20,
        "card memory: tracking real local VRAM via PDH counters (VICTORY_CARD_RESIDENT)"
    );
    let mut room = None;
    let mut last_on = None::<u64>;
    let mut said = None::<std::time::Instant>;
    let mut fails = Fails::default();
    loop {
        std::thread::sleep(std::time::Duration::from_secs(1));
        let read = counters.read(pid, luid);
        let figures = host.video_memory();
        let ok = figures.is_some() && read.is_some_and(|[on, _]| on != 0);
        if fails.note(ok) {
            room = None;
            last_on = None;
            ROOM.store(0, Relaxed);
            SEEN[0].store(0, Relaxed);
            SEEN[1].store(0, Relaxed);
        }
        let (Some([system, used, ..]), Some([on_now, taken])) = (figures, read) else {
            continue;
        };
        if on_now == 0 {
            continue;
        }
        let on = last_on.replace(on_now).map_or(on_now, |before| before.max(on_now));
        let off = if full(taken, size) {
            used.saturating_sub(on)
        } else {
            0
        };
        SEEN[0].store(on, Relaxed);
        SEEN[1].store(used.saturating_sub(on), Relaxed);
        let next = next_room(room, system, used, off, on);
        if next.is_some() != room.is_some() && said.is_none_or(|at| at.elapsed().as_secs() >= 30) {
            said = Some(std::time::Instant::now());
            tracing::info!(
                counted_mb = used >> 20,
                on_card_mb = on >> 20,
                off_card_mb = off >> 20,
                card_taken_mb = taken >> 20,
                system_budget_mb = system >> 20,
                room_mb = next.map(|r| r >> 20),
                "card memory: local VRAM budget adjusted"
            );
        }
        room = next;
        ROOM.store(room.unwrap_or(0), Relaxed);
    }
}

struct Counters {
    query: windows_sys::Win32::System::Performance::PDH_HQUERY,
    ours: windows_sys::Win32::System::Performance::PDH_HCOUNTER,
    card: windows_sys::Win32::System::Performance::PDH_HCOUNTER,
}

unsafe impl Send for Counters {}

impl Counters {
    fn open(pid: u32) -> Option<Counters> {
        use windows_sys::Win32::System::Performance::{PdhAddEnglishCounterW, PdhCloseQuery, PdhOpenQueryW};
        let mut query = std::ptr::null_mut();
        if unsafe { PdhOpenQueryW(std::ptr::null(), 0, &mut query) } != 0 {
            return None;
        }
        let add = |path: &str| {
            let path: Vec<u16> = path.encode_utf16().chain(Some(0)).collect();
            let mut counter = std::ptr::null_mut();
            (unsafe { PdhAddEnglishCounterW(query, path.as_ptr(), 0, &mut counter) } == 0).then_some(counter)
        };
        let ours = add(&format!(r"\GPU Process Memory(pid_{pid}_*)\Local Usage"));
        let card = add(r"\GPU Adapter Memory(*)\Dedicated Usage");
        let (Some(ours), Some(card)) = (ours, card) else {
            unsafe { PdhCloseQuery(query) };
            return None;
        };
        Some(Counters { query, ours, card })
    }

    fn read(&self, pid: u32, luid: Option<(u32, i32)>) -> Option<[u64; 2]> {
        use windows_sys::Win32::System::Performance::PdhCollectQueryData;
        if unsafe { PdhCollectQueryData(self.query) } != 0 {
            return None;
        }
        let ours = pick(&array(self.ours), luid, Some(pid))?;
        let card = pick(&array(self.card), luid, None)?;
        Some([ours, card])
    }
}

impl Drop for Counters {
    fn drop(&mut self) {
        unsafe { windows_sys::Win32::System::Performance::PdhCloseQuery(self.query) };
    }
}

fn pick(items: &[(String, u64)], luid: Option<(u32, i32)>, pid: Option<u32>) -> Option<u64> {
    let ours = luid.map(|(low, high)| format!("luid_0x{:08x}_0x{:08x}_", high as u32, low));
    let process = pid.map(|pid| format!("pid_{pid}_"));
    let of_process = |name: &str| process.as_ref().is_none_or(|p| name.to_ascii_lowercase().starts_with(p.as_str()));
    let candidates = || items.iter().filter(|(name, _)| of_process(name));
    if let Some(ours) = &ours
        && let Some(found) = candidates()
            .filter(|(name, _)| name.to_ascii_lowercase().contains(ours.as_str()))
            .map(|(_, v)| *v)
            .max()
    {
        return Some(found);
    }
    candidates().map(|(_, v)| *v).max()
}

fn array(counter: windows_sys::Win32::System::Performance::PDH_HCOUNTER) -> Vec<(String, u64)> {
    use windows_sys::Win32::System::Performance::{
        PDH_FMT_COUNTERVALUE_ITEM_W, PDH_FMT_LARGE, PDH_MORE_DATA, PdhGetFormattedCounterArrayW,
    };
    let (mut bytes, mut count) = (0u32, 0u32);
    let first = unsafe {
        PdhGetFormattedCounterArrayW(counter, PDH_FMT_LARGE, &mut bytes, &mut count, std::ptr::null_mut())
    };
    if first != PDH_MORE_DATA || bytes == 0 {
        return Vec::new();
    }
    let mut buffer = vec![0u64; (bytes as usize).div_ceil(8)];
    let items = buffer.as_mut_ptr().cast::<PDH_FMT_COUNTERVALUE_ITEM_W>();
    if unsafe { PdhGetFormattedCounterArrayW(counter, PDH_FMT_LARGE, &mut bytes, &mut count, items) } != 0 {
        return Vec::new();
    }
    (0..count as usize)
        .filter_map(|i| unsafe {
            let item = &*items.add(i);
            if !status_holds(item.FmtValue.CStatus) || item.szName.is_null() {
                return None;
            }
            let len = (0..).take_while(|&k| *item.szName.add(k) != 0).count();
            let name = String::from_utf16_lossy(std::slice::from_raw_parts(item.szName, len));
            Some((name, item.FmtValue.Anonymous.largeValue.max(0) as u64))
        })
        .collect()
}
