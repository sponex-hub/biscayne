//! Minimal AAA-style fullscreen monochrome shader-compilation screen shown
//! while `biscayne precompile` builds render pipelines before launching.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

pub struct Overlay {
    done: Arc<AtomicUsize>,
    stop: Arc<AtomicBool>,
    #[cfg(windows)]
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Overlay {
    pub fn set(&self, done: usize) {
        self.done.store(done, Ordering::Relaxed);
    }
}

impl Drop for Overlay {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        #[cfg(windows)]
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

#[cfg(not(windows))]
pub fn start(_total: usize) -> Overlay {
    Overlay {
        done: Arc::new(AtomicUsize::new(0)),
        stop: Arc::new(AtomicBool::new(false)),
    }
}

#[cfg(windows)]
pub fn start(total: usize) -> Overlay {
    let done = Arc::new(AtomicUsize::new(0));
    let stop = Arc::new(AtomicBool::new(false));
    let d = done.clone();
    let s = stop.clone();
    let thread = std::thread::Builder::new()
        .name("biscayne-precompile-ui".into())
        .spawn(move || win32::run(d, s, total))
        .ok();
    Overlay { done, stop, thread }
}

#[cfg(windows)]
mod win32 {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    use windows::Win32::Foundation::*;
    use windows::Win32::Graphics::Gdi::*;
    use windows::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows::Win32::UI::WindowsAndMessaging::*;
    use windows::core::{PCWSTR, w};

    const BAR_W: i32 = 520;
    const PANEL_H: i32 = 80;
    const TIMER_ID: usize = 1;

    struct State {
        done: Arc<AtomicUsize>,
        stop: Arc<AtomicBool>,
        total: usize,
        last_done: usize,
    }

    static STATE: Mutex<Option<State>> = Mutex::new(None);

    fn rgb(r: u8, g: u8, b: u8) -> COLORREF {
        COLORREF(u32::from(r) | (u32::from(g) << 8) | (u32::from(b) << 16))
    }

    fn fmt_commas(v: usize) -> String {
        let digits = v.to_string();
        let mut out = String::with_capacity(digits.len() + digits.len() / 3);
        for (i, c) in digits.chars().enumerate() {
            if i > 0 && (digits.len() - i).is_multiple_of(3) {
                out.push(',');
            }
            out.push(c);
        }
        out
    }

    pub(super) fn run(done: Arc<AtomicUsize>, stop: Arc<AtomicBool>, total: usize) {
        const CLASS: PCWSTR = w!("BiscayneShaderPrep");
        unsafe {
            let Ok(instance) = GetModuleHandleW(None) else {
                return;
            };
            let class = WNDCLASSEXW {
                cbSize: size_of::<WNDCLASSEXW>() as u32,
                lpfnWndProc: Some(wnd_proc),
                hInstance: instance.into(),
                lpszClassName: CLASS,
                hCursor: LoadCursorW(None, IDC_ARROW).unwrap_or_default(),
                ..Default::default()
            };
            RegisterClassExW(&class);

            *STATE.lock().unwrap_or_else(|e| e.into_inner()) = Some(State {
                done,
                stop,
                total: total.max(1),
                last_done: usize::MAX,
            });

            let screen_w = GetSystemMetrics(SM_CXSCREEN);
            let screen_h = GetSystemMetrics(SM_CYSCREEN);

            let Ok(hwnd) = CreateWindowExW(
                WS_EX_TOPMOST,
                CLASS,
                w!("Biscayne - Building shaders"),
                WS_POPUP | WS_VISIBLE,
                0,
                0,
                screen_w,
                screen_h,
                None,
                None,
                Some(instance.into()),
                None,
            ) else {
                return;
            };

            let _ = ShowWindow(hwnd, SW_SHOW);
            let _ = InvalidateRect(Some(hwnd), None, false);
            SetTimer(Some(hwnd), TIMER_ID, 80, None);

            let mut msg = MSG::default();
            while GetMessageW(&mut msg, None, 0, 0).as_bool() {
                let _ = TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
            let _ = KillTimer(Some(hwnd), TIMER_ID);
            *STATE.lock().unwrap_or_else(|e| e.into_inner()) = None;
        }
    }

    unsafe extern "system" fn wnd_proc(
        hwnd: HWND,
        msg: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        match msg {
            WM_TIMER => {
                let mut should_close = false;
                let mut changed = false;
                if let Some(st) = STATE.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
                    if st.stop.load(Ordering::Relaxed) {
                        should_close = true;
                    } else {
                        let cur = st.done.load(Ordering::Relaxed);
                        if cur != st.last_done {
                            st.last_done = cur;
                            changed = true;
                        }
                    }
                }
                if should_close {
                    unsafe {
                        let _ = DestroyWindow(hwnd);
                    }
                } else if changed {
                    unsafe {
                        let _ = InvalidateRect(Some(hwnd), None, false);
                    }
                }
                LRESULT(0)
            }
            WM_PAINT => {
                let (done, total) = {
                    let guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
                    guard.as_ref().map_or((0, 1), |st| {
                        (st.done.load(Ordering::Relaxed).min(st.total), st.total)
                    })
                };
                unsafe { paint(hwnd, done, total) };
                LRESULT(0)
            }
            WM_DESTROY => {
                unsafe { PostQuitMessage(0) };
                LRESULT(0)
            }
            _ => unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) },
        }
    }

    unsafe fn paint(hwnd: HWND, done: usize, total: usize) {
        let mut ps = PAINTSTRUCT::default();
        let hdc = unsafe { BeginPaint(hwnd, &mut ps) };
        if hdc.is_invalid() {
            return;
        }

        let mut client = RECT::default();
        let _ = unsafe { GetClientRect(hwnd, &mut client) };
        let win_w = (client.right - client.left).max(BAR_W);
        let win_h = (client.bottom - client.top).max(PANEL_H);

        // Pure black fullscreen backdrop.
        let black = unsafe { CreateSolidBrush(rgb(0, 0, 0)) };
        unsafe {
            FillRect(hdc, &client, black);
            let _ = DeleteObject(black.into());
        }

        // Double-buffered offscreen strip for flicker-free updates.
        let mem = unsafe { CreateCompatibleDC(Some(hdc)) };
        let bmp = unsafe { CreateCompatibleBitmap(hdc, BAR_W, PANEL_H) };
        let old_bmp = unsafe { SelectObject(mem, bmp.into()) };

        let strip_rc = RECT { left: 0, top: 0, right: BAR_W, bottom: PANEL_H };
        let strip_bg = unsafe { CreateSolidBrush(rgb(0, 0, 0)) };
        unsafe {
            FillRect(mem, &strip_rc, strip_bg);
            let _ = DeleteObject(strip_bg.into());
            SetBkMode(mem, TRANSPARENT);
        }

        let label_font = unsafe {
            CreateFontW(
                -14,
                0,
                0,
                0,
                FW_SEMIBOLD.0 as i32,
                0,
                0,
                0,
                DEFAULT_CHARSET,
                OUT_DEFAULT_PRECIS,
                CLIP_DEFAULT_PRECIS,
                CLEARTYPE_QUALITY,
                (FF_SWISS.0 | DEFAULT_PITCH.0) as u32,
                w!("Arial"),
            )
        };
        let sub_font = unsafe {
            CreateFontW(
                -13,
                0,
                0,
                0,
                FW_NORMAL.0 as i32,
                0,
                0,
                0,
                DEFAULT_CHARSET,
                OUT_DEFAULT_PRECIS,
                CLIP_DEFAULT_PRECIS,
                CLEARTYPE_QUALITY,
                (FF_SWISS.0 | DEFAULT_PITCH.0) as u32,
                w!("Arial"),
            )
        };

        let pct = (done * 100) / total.max(1);

        // Top row: crisp uppercase label on the left, percentage on the right.
        let old_font = unsafe { SelectObject(mem, label_font.into()) };
        unsafe { SetTextColor(mem, rgb(230, 230, 230)) };
        let mut title_w: Vec<u16> = "BISCAYNE  /  BUILDING SHADERS".encode_utf16().collect();
        let mut title_rc = RECT { left: 0, top: 4, right: BAR_W, bottom: 26 };
        unsafe {
            DrawTextW(mem, &mut title_w, &mut title_rc, DT_LEFT | DT_SINGLELINE | DT_VCENTER);
        }

        unsafe { SetTextColor(mem, rgb(255, 255, 255)) };
        let mut pct_w: Vec<u16> = format!("{pct}%").encode_utf16().collect();
        let mut pct_rc = RECT { left: 0, top: 4, right: BAR_W, bottom: 26 };
        unsafe {
            DrawTextW(mem, &mut pct_w, &mut pct_rc, DT_RIGHT | DT_SINGLELINE | DT_VCENTER);
        }

        // Sharp 3px hairline progress bar: neutral charcoal track + pure white fill.
        let track_rc = RECT { left: 0, top: 36, right: BAR_W, bottom: 39 };
        let track_brush = unsafe { CreateSolidBrush(rgb(38, 38, 38)) };
        unsafe {
            FillRect(mem, &track_rc, track_brush);
            let _ = DeleteObject(track_brush.into());
        }

        let fill_w = ((BAR_W as f64) * (done as f64 / total.max(1) as f64)).round() as i32;
        let fill_w = fill_w.clamp(if done > 0 { 2 } else { 0 }, BAR_W);
        if fill_w > 0 {
            let fill_rc = RECT { left: 0, top: 36, right: fill_w, bottom: 39 };
            let fill_brush = unsafe { CreateSolidBrush(rgb(240, 240, 240)) };
            unsafe {
                FillRect(mem, &fill_rc, fill_brush);
                let _ = DeleteObject(fill_brush.into());
            }
        }

        // Bottom row: quiet monospace pipeline counter.
        unsafe {
            SelectObject(mem, sub_font.into());
            SetTextColor(mem, rgb(120, 120, 120));
        }
        let sub_text = format!("{} / {} pipelines", fmt_commas(done), fmt_commas(total));
        let mut sub_w: Vec<u16> = sub_text.encode_utf16().collect();
        let mut sub_rc = RECT { left: 0, top: 48, right: BAR_W, bottom: 70 };
        unsafe {
            DrawTextW(mem, &mut sub_w, &mut sub_rc, DT_LEFT | DT_SINGLELINE | DT_VCENTER);
        }

        // Anchor at bottom-center with clean margin.
        let dst_x = (win_w - BAR_W) / 2;
        let dst_y = (win_h - PANEL_H - 56).max(0);
        unsafe {
            SelectObject(mem, old_font);
            let _ = DeleteObject(label_font.into());
            let _ = DeleteObject(sub_font.into());
            let _ = BitBlt(hdc, dst_x, dst_y, BAR_W, PANEL_H, Some(mem), 0, 0, SRCCOPY);
            SelectObject(mem, old_bmp);
            let _ = DeleteObject(bmp.into());
            let _ = DeleteDC(mem);
            let _ = EndPaint(hwnd, &ps);
        }
    }
}
