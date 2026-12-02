//! The bottom panel: baseline-vs-now numbers, the step timeline, what limits
//! the setup, and what each fix does on its own.

use eframe::egui::{self, Align2, Color32, CornerRadius, FontId, Painter, Rect, RichText, Sense, Stroke, pos2, vec2};

use super::copy::{self, MetricText, fix_text};
use super::Reports;
use super::theme;
use crate::model::{Lane, PhaseKind, SegmentKind, StepReport};

/// Shows the panel. Returns a new playhead position (0..1) when the user clicks the timeline.
/// Below this width the panel stacks into one column (a tiled or small window).
const TWO_COLUMNS_MIN_WIDTH: f32 = 980.0;

/// Shows the panel. Returns a new playhead position (0..1) when the user clicks the timeline.
pub fn show(ui: &mut egui::Ui, r: &Reports, playhead: f64) -> Option<f64> {
    let total = ui.available_width();
    if total >= TWO_COLUMNS_MIN_WIDTH {
        let gap = 24.0;
        let left_w = ((total - gap) * 0.62).floor();
        let right_w = total - gap - left_w;
        ui.horizontal_top(|ui| {
            let seek = ui
                .vertical(|ui| {
                    ui.set_width(left_w);
                    main_column(ui, r, playhead)
                })
                .inner;
            ui.add_space(gap);
            ui.vertical(|ui| {
                ui.set_width(right_w);
                each_fix_alone(ui, r);
            });
            seek
        })
        .inner
    } else {
        let seek = main_column(ui, r, playhead);
        egui::CollapsingHeader::new(RichText::new("Each fix on its own").strong())
            .id_salt("each fix alone")
            .show(ui, |ui| each_fix_alone(ui, r));
        seek
    }
}

fn main_column(ui: &mut egui::Ui, r: &Reports, playhead: f64) -> Option<f64> {
    metrics(ui, r);
    ui.add_space(8.0);
    let seek = timeline(ui, r, playhead);
    ui.add_space(6.0);
    why(ui, &r.current);
    seek
}

fn metrics(ui: &mut egui::Ui, r: &Reports) {
    let (b, c) = (&r.baseline, &r.current);
    let gpus = c.scenario.gpus() as f64;
    let change = if c.fixes.count_on() == 0 {
        "turn on a fix to compare".to_owned()
    } else {
        copy::speedup(b.step_s, c.step_s)
    };
    let cells = [
        (&copy::STEP_TIME, copy::duration(c.step_s), copy::duration(b.step_s), Some(change)),
        (&copy::GPU_BUSY, copy::percent(c.gpu_busy), copy::percent(b.gpu_busy), None),
        (&copy::USEFUL_GPUS, format!("{:.1} of {gpus:.0}", c.effective_gpus), format!("{:.1}", b.effective_gpus), None),
        (&copy::SPINE_TRAFFIC, copy::bytes(c.spine_bytes), copy::bytes(b.spine_bytes), None),
    ];
    // Four in a row when each gets at least 130 px, otherwise two rows of two.
    let per_row = if ui.available_width() >= 4.0 * 130.0 { 4 } else { 2 };
    for row in cells.chunks(per_row) {
        ui.columns(per_row, |cols| {
            for (col, (text, now, baseline, change)) in cols.iter_mut().zip(row) {
                metric(col, text, now.clone(), baseline.clone(), change.clone());
            }
        });
    }
}

fn metric(ui: &mut egui::Ui, text: &MetricText, now: String, baseline: String, change: Option<String>) {
    ui.vertical(|ui| {
        ui.label(RichText::new(text.label).color(theme::MUTED)).on_hover_text(text.detail);
        ui.label(RichText::new(now).size(24.0).strong().color(theme::INK)).on_hover_text(text.detail);
        ui.label(RichText::new(format!("baseline {baseline}")).small().color(theme::MUTED));
        match change {
            Some(change) => ui.label(RichText::new(change).small().strong().color(theme::TEAL_LIGHT)),
            None => ui.label(RichText::new(text.caption).small().color(theme::MUTED)),
        };
    });
}

fn segment_color(report: &StepReport, kind: SegmentKind) -> Color32 {
    match kind {
        SegmentKind::Forward => theme::TEAL_LIGHT,
        SegmentKind::Backward => theme::TEAL,
        SegmentKind::Waiting => theme::CORAL,
        SegmentKind::Sync(idx) => match report.phases[idx].kind {
            PhaseKind::InRack => theme::NVBLUE,
            PhaseKind::Network | PhaseKind::InNetwork => theme::AMBER,
        },
    }
}

fn segment_label(report: &StepReport, kind: SegmentKind) -> &'static str {
    match kind {
        SegmentKind::Forward => "forward",
        SegmentKind::Backward => "backward",
        SegmentKind::Waiting => "waiting for network",
        SegmentKind::Sync(idx) => {
            let p = &report.phases[idx];
            copy::phase_short(p.kind, &p.name)
        }
    }
}

fn timeline(ui: &mut egui::Ui, r: &Reports, playhead: f64) -> Option<f64> {
    ui.horizontal_wrapped(|ui| {
        ui.label(RichText::new("One training step").strong());
        ui.label(RichText::new("top bar: what GPUs do; thin bar: what the network does. Click to jump.").small().color(theme::MUTED));
    });
    let width = ui.available_width();
    let row_h = 34.0;
    let label_w = 92.0;
    let axis_h = 16.0;
    let (response, painter) = ui.allocate_painter(vec2(width, row_h * 2.0 + 10.0 + axis_h), Sense::click());
    let rect = response.rect;
    let x0 = rect.left() + label_w;
    let x1 = rect.right() - 58.0;
    let span = r.baseline.step_s.max(r.current.step_s);
    let to_x = |t: f64| x0 + (x1 - x0) * (t / span) as f32;

    let rows = [("Baseline", &r.baseline, rect.top()), ("Your setup", &r.current, rect.top() + row_h + 6.0)];
    for (label, report, top) in rows {
        painter.text(pos2(rect.left(), top + 11.0), Align2::LEFT_CENTER, label, FontId::proportional(13.0), theme::INK);
        for seg in &report.segments {
            let (y, h) = match seg.lane {
                Lane::Gpu => (top, 20.0),
                Lane::Network => (top + 23.0, 8.0),
            };
            let seg_rect = Rect::from_min_max(pos2(to_x(seg.start), y), pos2(to_x(seg.end).max(to_x(seg.start) + 1.0), y + h));
            let color = segment_color(report, seg.kind);
            if seg.kind == SegmentKind::Waiting {
                hatched(&painter, seg_rect, color);
            } else {
                painter.rect_filled(seg_rect, CornerRadius::same(2), color);
            }
            if seg.lane == Lane::Gpu {
                let text = segment_label(report, seg.kind);
                let font = FontId::proportional(11.5);
                let galley = painter.layout_no_wrap(text.to_owned(), font.clone(), theme::GROUND);
                if galley.size().x + 8.0 < seg_rect.width() {
                    let ink = if seg.kind == SegmentKind::Waiting { theme::INK } else { theme::GROUND };
                    painter.text(seg_rect.center(), Align2::CENTER_CENTER, text, font, ink);
                }
            }
        }
        painter.text(
            pos2(to_x(report.step_s) + 4.0, top + 10.0),
            Align2::LEFT_CENTER,
            copy::duration(report.step_s),
            FontId::proportional(11.5),
            theme::MUTED,
        );
    }

    // axis
    let axis_y = rect.top() + row_h * 2.0 + 10.0;
    painter.line_segment([pos2(x0, axis_y), pos2(x1, axis_y)], Stroke::new(1.0, theme::LINE));
    let tick = nice_tick(span);
    let mut t = 0.0;
    while t <= span + 1e-9 {
        let x = to_x(t);
        painter.line_segment([pos2(x, axis_y), pos2(x, axis_y + 4.0)], Stroke::new(1.0, theme::LINE));
        painter.text(pos2(x, axis_y + 5.0), Align2::CENTER_TOP, copy::duration(t), FontId::proportional(10.5), theme::MUTED);
        t += tick;
    }

    // playhead on "Your setup"
    let top = rect.top() + row_h + 6.0;
    let px = to_x(playhead * r.current.step_s);
    painter.line_segment([pos2(px, top - 3.0), pos2(px, top + 34.0)], Stroke::new(2.0, theme::INK));

    legend(ui);

    if response.clicked()
        && let Some(p) = response.interact_pointer_pos()
    {
        let t = ((p.x - x0) / (x1 - x0)) as f64 * span;
        if (0.0..r.current.step_s).contains(&t) {
            return Some(t / r.current.step_s);
        }
    }
    None
}

fn hatched(painter: &Painter, rect: Rect, color: Color32) {
    painter.rect_filled(rect, CornerRadius::same(2), color.gamma_multiply(0.25));
    let clip = painter.with_clip_rect(rect);
    let step = 7.0;
    let mut x = rect.left() - rect.height();
    while x < rect.right() {
        clip.line_segment([pos2(x, rect.bottom()), pos2(x + rect.height(), rect.top())], Stroke::new(1.5, color));
        x += step;
    }
}

fn legend(ui: &mut egui::Ui) {
    ui.horizontal_wrapped(|ui| {
        for (color, label, hatch) in [
            (theme::TEAL_LIGHT, "forward", false),
            (theme::TEAL, "backward", false),
            (theme::CORAL, "GPUs waiting", true),
            (theme::NVBLUE, "NVLink sync in racks", false),
            (theme::AMBER, "network sync", false),
        ] {
            let (rect, _) = ui.allocate_exact_size(vec2(14.0, 10.0), Sense::hover());
            if hatch {
                hatched(ui.painter(), rect, color);
            } else {
                ui.painter().rect_filled(rect, CornerRadius::same(2), color);
            }
            ui.label(RichText::new(label).small().color(theme::MUTED));
        }
    });
}

/// A tick spacing of 1, 2 or 5 times a power of ten giving 4 to 10 ticks.
fn nice_tick(span: f64) -> f64 {
    let raw = span / 6.0;
    let pow = 10f64.powf(raw.log10().floor());
    for m in [1.0, 2.0, 5.0, 10.0] {
        if raw <= m * pow {
            return m * pow;
        }
    }
    10.0 * pow
}

fn why(ui: &mut egui::Ui, current: &StepReport) {
    if let Some(b) = current.bottleneck {
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("Bottleneck:").strong().color(theme::CORAL));
            ui.label(current.topology.link_name(b.link, b.dir));
            ui.label(RichText::new(format!("during \"{}\"", current.phases[b.phase].name)).color(theme::MUTED));
        });
    }
    ui.label(copy::why(current));
}

fn each_fix_alone(ui: &mut egui::Ui, r: &Reports) {
    ui.label(RichText::new("Each fix on its own").strong());
    ui.label(
        RichText::new(format!("How much faster a step gets with only that fix on, vs the baseline {}.", copy::duration(r.baseline.step_s)))
            .small()
            .color(theme::MUTED),
    );
    ui.add_space(4.0);
    let best = r.baseline.step_s / r.all.step_s;
    let rows: Vec<(String, f64, bool)> = r
        .alone
        .iter()
        .map(|(fix, rep)| (fix_text(*fix).short.to_owned(), r.baseline.step_s / rep.step_s, r.current.fixes.get(*fix)))
        .chain(std::iter::once(("All seven".to_owned(), best, r.current.fixes.count_on() == 7)))
        .collect();
    let width = ui.available_width();
    let row_h = 22.0;
    let (rect, _) = ui.allocate_exact_size(vec2(width, row_h * rows.len() as f32), Sense::hover());
    let painter = ui.painter_at(rect);
    let name_w = 118.0;
    let value_w = 84.0;
    let bar_w = (rect.width() - name_w - value_w).max(20.0);
    let max_x = best.max(1.0);
    for (i, (name, x, on)) in rows.iter().enumerate() {
        let y = rect.top() + i as f32 * row_h;
        let mid = y + row_h / 2.0;
        let ink = if *on { theme::INK } else { theme::MUTED };
        if *on {
            painter.circle_filled(pos2(rect.left() + 4.0, mid), 4.0, theme::TEAL_LIGHT);
        }
        painter.text(pos2(rect.left() + 14.0, mid), Align2::LEFT_CENTER, name, FontId::proportional(13.0), ink);
        let len = bar_w * (x.log2().max(0.0) / max_x.log2().max(1e-9)) as f32;
        let bar = Rect::from_min_size(pos2(rect.left() + name_w, mid - 6.0), vec2(len.max(2.0), 12.0));
        let color = if i == rows.len() - 1 { theme::TEAL_LIGHT } else { theme::TEAL };
        painter.rect_filled(bar, CornerRadius::same(2), color);
        painter.text(
            pos2(rect.left() + name_w + bar_w + 6.0, mid),
            Align2::LEFT_CENTER,
            format!("{x:.1}×"),
            FontId::proportional(13.0),
            ink,
        );
    }
    ui.label(RichText::new("Bars use a log scale: each equal step is the same multiple faster. A dot marks the fixes that are on now.").small().color(theme::MUTED));
}

#[cfg(test)]
mod tests {
    use super::nice_tick;

    #[test]
    fn ticks_are_round_numbers() {
        assert_eq!(nice_tick(3.0), 0.5);
        assert_eq!(nice_tick(0.43), 0.1);
        assert!((nice_tick(12.0) - 2.0).abs() < 1e-12);
    }
}
