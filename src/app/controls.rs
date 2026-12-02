//! The left panel: cluster and job knobs, the seven fixes, and playback.

use eframe::egui::{self, RichText, Slider};

use super::copy::{self, fix_text};
use super::theme;
use super::LabApp;
use crate::model::{Fix, Fixes, MAX_GPUS_PER_RACK, MAX_RACKS, Scenario};

const NIC_SPEEDS: [f64; 4] = [100.0, 200.0, 400.0, 800.0];
const OVERSUBSCRIPTIONS: [f64; 4] = [1.0, 2.0, 4.0, 8.0];

pub fn show(app: &mut LabApp, ui: &mut egui::Ui) {
    ui.add_space(4.0);
    ui.heading(copy::APP_TITLE);
    ui.label(RichText::new(copy::INTRO).color(theme::MUTED));
    ui.add_space(6.0);

    section(ui, "Cluster");
    cluster(&mut app.scenario, app.fixes.non_blocking, ui);
    ui.add_space(4.0);

    section(ui, "Training job");
    job(&mut app.scenario, ui);
    ui.add_space(4.0);

    ui.horizontal(|ui| {
        section(ui, "Fixes");
        ui.label(RichText::new(format!("{} of 7 on", app.fixes.count_on())).color(theme::MUTED));
    });
    ui.horizontal(|ui| {
        if ui.button("All fixes off").clicked() {
            app.fixes = Fixes { compression_ratio: app.fixes.compression_ratio, ..Fixes::default() };
        }
        if ui.button("All fixes on").clicked() {
            app.fixes = Fixes { compression_ratio: app.fixes.compression_ratio, ..Fixes::all() };
        }
    });
    ui.label(RichText::new(copy::BASELINE_NOTE).small().color(theme::MUTED));
    ui.add_space(2.0);
    for fix in Fix::ALL {
        fix_row(app, fix, ui);
    }
    ui.add_space(4.0);

    section(ui, "Playback");
    let label = if app.playing { "Pause" } else { "Play" };
    if ui.button(label).clicked() {
        app.playing = !app.playing;
    }
    labeled_slider(
        ui,
        "Seconds per step on screen",
        Slider::new(&mut app.seconds_per_step, 2.0..=12.0).suffix(" s").fixed_decimals(0),
    );
    ui.label(
        RichText::new("Every step plays at the same slowed-down length, so you can follow it. The timeline below shows real durations.")
            .small()
            .color(theme::MUTED),
    );
    ui.add_space(6.0);
    if ui.button("Reset everything to defaults").clicked() {
        app.scenario = Scenario::default();
        app.fixes = Fixes::default();
    }
    ui.add_space(8.0);
}

fn section(ui: &mut egui::Ui, title: &str) {
    ui.label(RichText::new(title).strong().size(16.0).color(theme::INK));
}

/// The label on its own line, then the slider filling the panel width, so long
/// labels never push the panel wider than the window.
fn labeled_slider(ui: &mut egui::Ui, label: &str, slider: Slider<'_>) {
    let label = ui.label(label);
    ui.scope(|ui| {
        ui.spacing_mut().slider_width = (ui.available_width() - 110.0).max(60.0);
        ui.add(slider).labelled_by(label.id);
    });
}

fn note(ui: &mut egui::Ui, text: impl Into<String>) {
    ui.label(RichText::new(text.into()).small().color(theme::MUTED));
}

fn cluster(s: &mut Scenario, non_blocking: bool, ui: &mut egui::Ui) {
    labeled_slider(ui, "Racks", Slider::new(&mut s.racks, 1..=MAX_RACKS));
    labeled_slider(ui, "GPUs per rack", Slider::new(&mut s.gpus_per_rack, 2..=MAX_GPUS_PER_RACK));

    egui::ComboBox::from_label("GPU network card (NIC)")
        .selected_text(copy::gbps(s.nic_gbps))
        .width(110.0)
        .show_ui(ui, |ui| {
            for v in NIC_SPEEDS {
                ui.selectable_value(&mut s.nic_gbps, v, copy::gbps(v));
            }
        });

    ui.add_enabled_ui(!non_blocking, |ui| {
        let shown = if non_blocking { 1.0 } else { s.oversubscription };
        egui::ComboBox::from_label("Uplink oversubscription")
            .selected_text(format!("{}:1", copy::ratio(shown)))
            .width(110.0)
            .show_ui(ui, |ui| {
                for v in OVERSUBSCRIPTIONS {
                    ui.selectable_value(&mut s.oversubscription, v, format!("{}:1", copy::ratio(v)));
                }
            });
    });
    let ratio = if non_blocking { 1.0 } else { s.oversubscription };
    let gpu_side = s.gpus_per_rack as f64 * s.nic_gbps;
    if non_blocking {
        note(ui, "Set to 1:1 by the non-blocking fabric fix.");
    } else {
        note(
            ui,
            format!(
                "Each rack: {} GPUs × {} share {} of uplink to the spine.",
                s.gpus_per_rack,
                copy::gbps(s.nic_gbps),
                copy::gbps(gpu_side / ratio)
            ),
        );
    }

    labeled_slider(
        ui,
        "NVLink per GPU, each way",
        Slider::new(&mut s.nvlink_gbytes, 100.0..=1800.0).suffix(" GB/s").step_by(50.0),
    );
}

fn job(s: &mut Scenario, ui: &mut egui::Ui) {
    labeled_slider(
        ui,
        "Model size",
        Slider::new(&mut s.model_params_b, 0.5..=175.0).logarithmic(true).suffix(" B params").fixed_decimals(1),
    );
    note(ui, format!("Gradients to sync every step: {} (BF16, 2 bytes per parameter).", copy::bytes(s.gradient_bytes())));
    labeled_slider(
        ui,
        "Compute per step",
        Slider::new(&mut s.compute_ms, 50.0..=3000.0).logarithmic(true).suffix(" ms").fixed_decimals(0),
    );
    note(ui, "Forward + backward time of one GPU on its batch.");
}

fn fix_row(app: &mut LabApp, fix: Fix, ui: &mut egui::Ui) {
    let text = fix_text(fix);
    let mut on = app.fixes.get(fix);
    ui.add_space(3.0);
    if ui.checkbox(&mut on, RichText::new(text.title).strong()).changed() {
        app.fixes.set(fix, on);
    }
    ui.indent(fix_id(fix), |ui| {
        note(ui, text.summary);
        match fix {
            Fix::Compression if on => {
                ui.horizontal(|ui| {
                    ui.radio_value(&mut app.fixes.compression_ratio, 2.0, "8-bit (2× smaller)");
                    ui.radio_value(&mut app.fixes.compression_ratio, 4.0, "4-bit (4× smaller)");
                });
            }
            Fix::AdaptiveRouting => {
                ui.horizontal(|ui| {
                    let reroll = ui.add_enabled(!on, egui::Button::new("Re-roll ECMP hash"));
                    if reroll.clicked() {
                        app.scenario.ecmp_seed = app.scenario.ecmp_seed.wrapping_add(1);
                    }
                    let why = if on {
                        "Off while adaptive routing spreads every flow.".to_owned()
                    } else {
                        format!("Hash roll #{}: which flows share an uplink.", app.scenario.ecmp_seed)
                    };
                    note(ui, why);
                });
            }
            _ => {}
        }
        egui::CollapsingHeader::new(RichText::new("How it works").small())
            .id_salt(("how", fix_id(fix)))
            .show(ui, |ui| {
                ui.label(RichText::new(text.how).small());
            });
    });
}

fn fix_id(fix: Fix) -> &'static str {
    fix_text(fix).short
}
