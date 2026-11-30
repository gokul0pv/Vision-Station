//! Vision Next, the desktop application: the engine's local server and one
//! native window (Windows' own WebView2) showing it.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use tao::dpi::LogicalSize;
use tao::event::{Event, WindowEvent};
use tao::event_loop::{ControlFlow, EventLoop};
use tao::window::{Icon, WindowBuilder};
use vision_next::{paths, server};
use wry::{WebContext, WebViewBuilder};

const ICON_PNG: &[u8] = include_bytes!("../ui/icon.png");

/// Windows 11's Mica behind the window, as its own apps have it: the window
/// is see-through, the system draws Mica (the desktop's colours, softly) and
/// the page lays its panes over it. Windows 11 22H2 (build 22621) and later;
/// before that the page paints its own background.
mod mica {
    use libloading::{Library, Symbol};

    #[repr(C)]
    struct Margins(i32, i32, i32, i32);
    #[repr(C)]
    struct OsVersion { size: u32, major: u32, minor: u32, build: u32, platform: u32, sp: [u16; 128] }

    pub fn supported() -> bool {
        unsafe {
            let Ok(nt) = Library::new("ntdll.dll") else { return false };
            let Ok(get): Result<Symbol<unsafe extern "system" fn(*mut OsVersion) -> i32>, _> = nt.get(b"RtlGetVersion") else { return false };
            let mut v = OsVersion { size: std::mem::size_of::<OsVersion>() as u32, major: 0, minor: 0, build: 0, platform: 0, sp: [0; 128] };
            get(&mut v) == 0 && v.major >= 10 && v.build >= 22621
        }
    }

    fn set(hwnd: isize, attr: u32, value: u32) {
        unsafe {
            if let Ok(dwm) = Library::new("dwmapi.dll") {
                if let Ok(f) = dwm.get::<unsafe extern "system" fn(isize, u32, *const u32, u32) -> i32>(b"DwmSetWindowAttribute") {
                    f(hwnd, attr, &value, 4);
                }
            }
        }
    }

    /// Mica on, the frame extended over the whole window
    pub fn apply(hwnd: isize) {
        unsafe {
            if let Ok(dwm) = Library::new("dwmapi.dll") {
                if let Ok(f) = dwm.get::<unsafe extern "system" fn(isize, *const Margins) -> i32>(b"DwmExtendFrameIntoClientArea") {
                    f(hwnd, &Margins(-1, -1, -1, -1));
                }
            }
        }
        set(hwnd, 38, 2); // DWMWA_SYSTEMBACKDROP_TYPE = Mica
    }

    /// the title bar's light or dark, as the page's theme
    pub fn dark(hwnd: isize, on: bool) {
        set(hwnd, 20, on as u32); // DWMWA_USE_IMMERSIVE_DARK_MODE
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let arg = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned();
    let port: u16 = arg("--port").and_then(|p| p.parse().ok()).unwrap_or(8765);
    let app = server::new_app();
    let port = match server::serve(app.clone(), port) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("Vision Next could not start its server: {}", e);
            std::process::exit(1);
        }
    };
    let url = format!("http://127.0.0.1:{}/", port);

    let el = EventLoop::new();
    let icon = image::load_from_memory(ICON_PNG).ok().and_then(|i| {
        let rgba = i.to_rgba8();
        let (w, h) = rgba.dimensions();
        Icon::from_rgba(rgba.into_raw(), w, h).ok()
    });
    let mica = mica::supported() && std::env::var("VN_NO_MICA").is_err();
    let window = WindowBuilder::new()
        .with_title("Vision Next")
        .with_transparent(mica)
        .with_inner_size(LogicalSize::new(1440.0, 900.0))
        .with_min_inner_size(LogicalSize::new(900.0, 600.0))
        .with_maximized(true)
        .with_window_icon(icon)
        .build(&el)
        .expect("window");
    {
        // Browse dialogs open over this window
        use tao::platform::windows::WindowExtWindows;
        vision_next::dialogs::set_owner(window.hwnd() as isize);
        if mica {
            mica::apply(window.hwnd() as isize);
        }
    }
    let hwnd = {
        use tao::platform::windows::WindowExtWindows;
        window.hwnd() as isize
    };
    let mut ctx = WebContext::new(Some(paths::data_dir().join("webview")));
    let _view = WebViewBuilder::with_web_context(&mut ctx)
        .with_url(&url)
        .with_devtools(cfg!(debug_assertions) || std::env::var("VS_DEVTOOLS").is_ok())
        .with_background_color(if mica { (0, 0, 0, 0) } else { (243, 243, 243, 255) })
        .with_transparent(mica)
        // the page knows Mica is behind it, and tells the window its theme
        .with_initialization_script(if mica { "document.documentElement.dataset.mica='1';" } else { "" })
        .with_ipc_handler(move |req| {
            let msg = req.body();
            if let Some(t) = msg.strip_prefix("theme:") {
                mica::dark(hwnd, t == "dark");
            }
        })
        // packages and files the page offers are saved to Downloads
        .with_download_started_handler(|_url, path| {
            if path.as_os_str().is_empty() || path.parent().map(|p| p.as_os_str().is_empty()).unwrap_or(true) {
                let dl = std::env::var("USERPROFILE").map(|h| std::path::PathBuf::from(h).join("Downloads")).unwrap_or_default();
                let name = path.file_name().map(|n| n.to_os_string()).unwrap_or_else(|| "vision-next-package.vnp".into());
                *path = dl.join(name);
            }
            true
        })
        .build(&window)
        .expect("webview (is the WebView2 runtime installed?)");

    el.run(move |event, _, flow| {
        *flow = ControlFlow::Wait;
        if let Event::WindowEvent { event: WindowEvent::CloseRequested, .. } = event {
            // the light back as it was found (its own brightness, on), as Vision Station does
            app.light.lock().unwrap_or_else(|e| e.into_inner()).hand_back();
            *flow = ControlFlow::Exit;
        }
    });
}
