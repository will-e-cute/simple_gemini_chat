#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use dioxus::desktop::{Config, LogicalSize, WindowBuilder};

use ai_agent_studio::ui::app::App;
use ai_agent_studio::ui::splash::{center_window_logical, SPLASH_HEIGHT, SPLASH_WIDTH};
use ai_agent_studio::ui::styles::APP_CSS;

fn main() {
    let custom_head = format!(
        r#"<meta http-equiv="Content-Security-Policy" content="img-src data:; media-src 'none'; object-src 'none'; frame-src 'none';"><style>{APP_CSS}</style>"#
    );

    let desktop_cfg = Config::new()
        .with_custom_head(custom_head)
        .with_background_color((24, 25, 28, 255))
        .with_menu(None)
        .with_disable_context_menu(!cfg!(debug_assertions))
        .with_navigation_handler(|_| false)
        .with_on_window(|window, _dom| {
            center_window_logical(&window, SPLASH_WIDTH, SPLASH_HEIGHT);
        })
        .with_window(
            WindowBuilder::new()
                .with_title("AI Agent Studio")
                .with_inner_size(LogicalSize::new(SPLASH_WIDTH, SPLASH_HEIGHT))
                .with_decorations(false)
                .with_resizable(false)
                .with_always_on_top(true),
        );

    dioxus::LaunchBuilder::desktop()
        .with_cfg(desktop_cfg)
        .launch(App);
}
