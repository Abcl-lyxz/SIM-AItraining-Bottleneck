//! The desktop app: knobs and fixes on the left, the live cluster drawing in
//! the middle, numbers and the step timeline at the bottom.

mod controls;
pub mod copy;
mod network_view;
mod step_view;
pub mod theme;

use eframe::egui::{self, Frame, Margin};

use crate::model::{Fix, Fixes, Scenario, StepReport, simulate};

pub struct LabApp {
    pub scenario: Scenario,
    pub fixes: Fixes,
    pub playing: bool,
    /// How long one training step lasts on screen.
    pub seconds_per_step: f64,
    /// Position inside the current step, 0..1.
    pub playhead: f64,
    /// Animation clock for the flowing dots; stops while paused.
    anim: f64,
    reports: Reports,
}

/// The current setup, the baseline, and each fix alone, all for the same knobs.
pub struct Reports {
    pub baseline: StepReport,
    pub current: StepReport,
    pub alone: Vec<(Fix, StepReport)>,
    pub all: StepReport,
}

impl Reports {
    fn compute(s: &Scenario, f: &Fixes) -> Self {
        let keep_ratio = |mut x: Fixes| {
            x.compression_ratio = f.compression_ratio;
            x
        };
        Self {
            baseline: simulate(s, &Fixes::default()),
            current: simulate(s, f),
            alone: Fix::ALL.iter().map(|&fix| (fix, simulate(s, &keep_ratio(Fixes::only(fix))))).collect(),
            all: simulate(s, &keep_ratio(Fixes::all())),
        }
    }

    fn is_for(&self, s: &Scenario, f: &Fixes) -> bool {
        self.current.scenario == s.sanitized() && self.current.fixes == *f
    }
}

impl Default for LabApp {
    fn default() -> Self {
        let scenario = Scenario::default();
        let fixes = Fixes::default();
        Self {
            reports: Reports::compute(&scenario, &fixes),
            scenario,
            fixes,
            playing: true,
            seconds_per_step: 6.0,
            playhead: 0.0,
            anim: 0.0,
        }
    }
}

impl LabApp {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        theme::apply(&cc.egui_ctx);
        Self::default()
    }

    /// The reports for the knobs and fixes as they are now.
    pub fn reports(&mut self) -> &Reports {
        if !self.reports.is_for(&self.scenario, &self.fixes) {
            self.reports = Reports::compute(&self.scenario, &self.fixes);
        }
        &self.reports
    }

    fn advance(&mut self, dt: f64) {
        if self.playing {
            self.playhead = (self.playhead + dt / self.seconds_per_step).fract();
            self.anim += dt;
        }
    }
}

impl eframe::App for LabApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let dt = ui.input(|i| f64::from(i.stable_dt)).min(0.1);
        self.advance(dt);

        // A tiled or small window gets a narrower control panel.
        let narrow = ui.available_width() < 1300.0;
        egui::Panel::left("controls")
            .resizable(false)
            .exact_size(if narrow { 310.0 } else { 360.0 })
            .frame(Frame::new().fill(theme::PANEL).inner_margin(Margin::symmetric(14, 10)))
            .show(ui, |ui| {
                egui::ScrollArea::vertical().auto_shrink(false).show(ui, |ui| {
                    controls::show(self, ui);
                });
            });

        self.reports();
        let r = &self.reports;
        let mut seek = None;
        egui::Panel::bottom("step")
            .resizable(false)
            .frame(Frame::new().fill(theme::PANEL).inner_margin(Margin::symmetric(16, 10)))
            .show(ui, |ui| {
                seek = step_view::show(ui, r, self.playhead);
            });

        egui::CentralPanel::no_frame().show(ui, |ui| {
            let t = self.playhead * r.current.step_s;
            let moment = network_view::Moment::at(&r.current, t);
            network_view::show(ui, &r.current, &moment, self.anim, (t, r.current.step_s));
        });

        if let Some(p) = seek {
            self.playhead = p;
        }
        if self.playing {
            ui.ctx().request_repaint();
        }
    }
}
