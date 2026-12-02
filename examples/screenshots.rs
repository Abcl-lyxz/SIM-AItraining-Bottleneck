//! Renders the app offscreen in a few setups and saves PNGs, for the README
//! and for looking at the UI without opening a window.
//!
//! cargo run --example screenshots -- <output folder>

use egui_kittest::Harness;
use rack_net_lab::app::LabApp;
use rack_net_lab::model::{Fix, Fixes, Scenario};

fn main() {
    let out = std::env::args().nth(1).unwrap_or_else(|| "screenshots".to_owned());
    std::fs::create_dir_all(&out).expect("cannot create the output folder");

    let shots: [(&str, Scenario, Fixes, f64); 7] = [
        ("1-baseline-sync", Scenario::default(), Fixes::default(), 0.6),
        ("2-baseline-compute", Scenario::default(), Fixes::default(), 0.03),
        ("3-topology-aware", Scenario::default(), Fixes::only(Fix::Hierarchical), 0.75),
        ("4-rail-sharp", Scenario::default(), with(&[Fix::Hierarchical, Fix::Sharp, Fix::RailOptimized]), 0.97),
        ("5-all-fixes", Scenario::default(), Fixes::all(), 0.5),
        ("6-eight-racks", Scenario { racks: 8, gpus_per_rack: 16, ..Scenario::default() }, Fixes::default(), 0.6),
        ("7-narrow-window", Scenario::default(), Fixes::only(Fix::Hierarchical), 0.75),
    ];

    for (name, scenario, fixes, playhead) in shots {
        // A tiling window manager may give the app half a screen.
        let size = if name.contains("narrow") { [949.0, 1002.0] } else { [1480.0, 940.0] };
        let mut harness = Harness::builder()
            .with_size(size)
            .build_eframe(|cc| {
                let mut app = LabApp::new(cc);
                app.scenario = scenario;
                app.fixes = fixes;
                app.playing = false;
                app.playhead = playhead;
                app
            });
        harness.run_steps(4);
        let image = harness.render().expect("offscreen rendering failed");
        let path = format!("{out}/{name}.png");
        image.save(&path).expect("cannot write the PNG");
        println!("{path}");
    }
}

fn with(fixes: &[Fix]) -> Fixes {
    let mut f = Fixes::default();
    for &fix in fixes {
        f.set(fix, true);
    }
    f
}
