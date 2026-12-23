use std::sync::LazyLock;
use std::time::Duration;

use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use base64::Engine;
use dioxus::desktop::tao::dpi::PhysicalPosition;
use dioxus::desktop::tao::window::Window;
use dioxus::desktop::{wry, DesktopContext, LogicalSize};

pub const SPLASH_WIDTH: f64 = 450.0;
pub const SPLASH_HEIGHT: f64 = 569.0;
pub const MAIN_WIDTH: f64 = 1100.0;
pub const MAIN_HEIGHT: f64 = 800.0;
pub const MIN_MAIN_WIDTH: f64 = 850.0;
pub const MIN_MAIN_HEIGHT: f64 = 620.0;
pub const SPLASH_DURATION: Duration = Duration::from_secs(3);

const SPLASH_JPG_BYTES: &[u8] = include_bytes!("../../../Splash.jpg");

static SPLASH_DATA_URI: LazyLock<String> = LazyLock::new(|| {
    format!(
        "data:image/jpeg;base64,{}",
        BASE64_STANDARD.encode(SPLASH_JPG_BYTES)
    )
});

pub fn splash_data_uri() -> &'static str {
    &SPLASH_DATA_URI
}

pub fn center_window_logical(window: &Window, logical_w: f64, logical_h: f64) {
    let Some(monitor) = window
        .current_monitor()
        .or_else(|| window.primary_monitor())
    else {
        return;
    };
    let scale = monitor.scale_factor();
    let mon_pos = monitor.position();
    let mon_size = monitor.size();

    let target_w = (logical_w * scale).round() as i32;
    let target_h = (logical_h * scale).round() as i32;
    let x = mon_pos.x + ((mon_size.width as i32 - target_w) / 2).max(0);
    let y = mon_pos.y + ((mon_size.height as i32 - target_h) / 2).max(0);
    window.set_outer_position(PhysicalPosition::new(x, y));
}

pub fn morph_splash_to_main_window(desktop: &DesktopContext) {
    desktop.window.set_always_on_top(false);
    desktop.window.set_decorations(true);
    desktop.window.set_resizable(true);
    desktop
        .window
        .set_min_inner_size(Some(LogicalSize::new(MIN_MAIN_WIDTH, MIN_MAIN_HEIGHT)));
    desktop
        .window
        .set_inner_size(LogicalSize::new(MAIN_WIDTH, MAIN_HEIGHT));
    center_window_logical(&desktop.window, MAIN_WIDTH, MAIN_HEIGHT);

    let size = desktop.window.inner_size();
    let _ = desktop.webview.set_bounds(wry::Rect {
        position: wry::dpi::Position::Logical(wry::dpi::LogicalPosition::new(0.0, 0.0)),
        size: wry::dpi::Size::Physical(wry::dpi::PhysicalSize::new(size.width, size.height)),
    });
    desktop.window.set_focus();
}
