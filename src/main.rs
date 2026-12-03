//! Opens the Rack Network Bottleneck Lab: in a desktop window, or in a browser
//! when built for the web (WebAssembly; the page is `index.html`).

// On Windows, release builds open only the app window, without a console window behind it.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use rack_net_lab::app::LabApp;

#[cfg(not(target_arch = "wasm32"))]
fn main() -> eframe::Result {
    use eframe::egui;
    use rack_net_lab::app::copy;

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title(copy::APP_TITLE)
            .with_inner_size([1480.0, 940.0])
            .with_min_inner_size([1200.0, 780.0]),
        ..Default::default()
    };
    eframe::run_native(copy::APP_TITLE, options, Box::new(|cc| Ok(Box::new(LabApp::new(cc)))))
}

/// Draws the same app into the page's `<canvas id="app">`.
#[cfg(target_arch = "wasm32")]
fn main() {
    use eframe::wasm_bindgen::JsCast as _;
    use eframe::web_sys;

    wasm_bindgen_futures::spawn_local(async {
        let document = web_sys::window().and_then(|w| w.document()).expect("not running in a web page");
        let canvas = document
            .get_element_by_id("app")
            .and_then(|e| e.dyn_into::<web_sys::HtmlCanvasElement>().ok())
            .expect("index.html has no <canvas id=\"app\">");
        let started = eframe::WebRunner::new()
            .start(canvas, eframe::WebOptions::default(), Box::new(|cc| Ok(Box::new(LabApp::new(cc)))))
            .await;
        if let Some(loading) = document.get_element_by_id("loading") {
            match started {
                Ok(()) => loading.remove(),
                Err(_) => loading.set_text_content(Some(
                    "The simulator could not start: this browser needs WebGL 2 or WebGPU turned on.",
                )),
            }
        }
    });
}
