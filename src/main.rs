//! Opens the Rack Network Bottleneck Lab window.

use eframe::egui;
use rack_net_lab::app::{LabApp, copy};

fn main() -> eframe::Result {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title(copy::APP_TITLE)
            .with_inner_size([1480.0, 940.0])
            .with_min_inner_size([1200.0, 780.0]),
        ..Default::default()
    };
    eframe::run_native(copy::APP_TITLE, options, Box::new(|cc| Ok(Box::new(LabApp::new(cc)))))
}
