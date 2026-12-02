//! The cluster drawing: racks of GPUs, leaf and spine switches, and the links
//! between them, coloured by how busy they are at the playhead, with dots
//! flowing along the links that carry data.

use eframe::egui::{
    self, Align2, Color32, CornerRadius, FontId, Painter, Pos2, Rect, Sense, Stroke, StrokeKind, Vec2, pos2, vec2,
};

use super::copy;
use super::theme;
use crate::model::{Dir, Lane, LinkKind, NodeId, PhaseKind, SegmentKind, StepReport, Topology};

/// What is happening at the playhead.
pub struct Moment {
    pub gpu: SegmentKind,
    /// Index of the sync phase on the network, if any.
    pub phase: Option<usize>,
}

impl Moment {
    pub fn at(report: &StepReport, t: f64) -> Self {
        let find = |lane: Lane| {
            report
                .segments
                .iter()
                .find(|s| s.lane == lane && t >= s.start && t < s.end)
                .map(|s| s.kind)
        };
        let gpu = find(Lane::Gpu).unwrap_or(SegmentKind::Forward);
        let phase = match find(Lane::Network) {
            Some(SegmentKind::Sync(idx)) => Some(idx),
            _ => None,
        };
        Self { gpu, phase }
    }

    pub fn describe(&self, report: &StepReport) -> String {
        let gpus = match self.gpu {
            SegmentKind::Forward => "GPUs run the forward pass",
            SegmentKind::Backward => "GPUs run the backward pass",
            SegmentKind::Waiting => "GPUs wait for the network",
            SegmentKind::Sync(_) => "",
        };
        match self.phase {
            Some(idx) => format!("{}. {gpus}.", report.phases[idx].name),
            None => format!("{gpus}. The network is idle."),
        }
    }
}

/// Where everything is drawn.
struct Layout {
    racks: Vec<Rect>,
    gpus: Vec<Vec<Rect>>,
    nvbars: Vec<Rect>,
    leaves: Vec<Rect>,
    spines: Vec<Rect>,
}

impl Layout {
    fn new(area: Rect, topo: &Topology) -> Self {
        let (r, g) = (topo.racks, topo.gpus_per_rack);
        let w = area.width();

        let gap = (w * 0.03).clamp(10.0, 28.0);
        let rack_w = ((w - gap * (r as f32 - 1.0)) / r as f32).min(360.0);
        let used = rack_w * r as f32 + gap * (r as f32 - 1.0);
        let left = area.center().x - used / 2.0;

        let inner_w = rack_w - 16.0;
        let grid_h_max = (area.height() * 0.34).min(230.0);
        let (cols, size) = gpu_grid(g, inner_w, grid_h_max);
        let rows = g.div_ceil(cols);
        let cell = size / 0.74;
        let grid_w = cell * cols as f32;
        let grid_h = cell * rows as f32;
        let rack_h = 12.0 + grid_h + 6.0 + 14.0 + 24.0;

        let rack_bottom = area.bottom() - 4.0;
        let rack_top = rack_bottom - rack_h;
        let spine_y = area.top() + 16.0;
        let leaf_y = spine_y + (rack_top - spine_y) * 0.42;

        let mut racks = Vec::with_capacity(r);
        let mut gpus = Vec::with_capacity(r);
        let mut nvbars = Vec::with_capacity(r);
        for rack in 0..r {
            let x0 = left + rack as f32 * (rack_w + gap);
            let rect = Rect::from_min_max(pos2(x0, rack_top), pos2(x0 + rack_w, rack_bottom));
            let gx = rect.center().x - grid_w / 2.0;
            let gy = rect.top() + 12.0;
            let mut slots = Vec::with_capacity(g);
            for slot in 0..g {
                let (col, row) = (slot % cols, slot / cols);
                let c = pos2(gx + (col as f32 + 0.5) * cell, gy + (row as f32 + 0.5) * cell);
                slots.push(Rect::from_center_size(c, Vec2::splat(size)));
            }
            let bar_y = gy + grid_h + 6.0;
            nvbars.push(Rect::from_min_max(pos2(gx, bar_y), pos2(gx + grid_w, bar_y + 14.0)));
            racks.push(rect);
            gpus.push(slots);
        }

        let switch_h = 26.0;
        let row_of = |count: usize, y: f32, max_w: f32| -> Vec<Rect> {
            if count == 0 {
                return Vec::new();
            }
            let slot_w = w / count as f32;
            let bw = (slot_w - 8.0).min(max_w).max(14.0);
            (0..count)
                .map(|i| {
                    let cx = area.left() + (i as f32 + 0.5) * slot_w;
                    Rect::from_center_size(pos2(cx, y), vec2(bw, switch_h))
                })
                .collect()
        };
        let leaves = if topo.rail_optimized {
            row_of(topo.leaves, leaf_y, 110.0)
        } else {
            racks
                .iter()
                .map(|rk| Rect::from_center_size(pos2(rk.center().x, leaf_y), vec2((rk.width() - 8.0).min(130.0), switch_h)))
                .collect()
        };
        let spines = row_of(topo.spines, spine_y, 100.0);
        Self { racks, gpus, nvbars, leaves, spines }
    }

    /// The two ends of a link: (lower end, upper end).
    fn ends(&self, topo: &Topology, link: usize) -> (Pos2, Pos2) {
        let l = &topo.links[link];
        match (l.lower, l.upper) {
            (NodeId::Gpu { rack, slot }, NodeId::NvSwitch { .. }) => {
                let gpu = self.gpus[rack][slot];
                (gpu.center_bottom(), pos2(gpu.center().x, self.nvbars[rack].top()))
            }
            (NodeId::Gpu { rack, slot }, NodeId::Leaf(leaf)) => {
                let gpu = self.gpus[rack][slot];
                let lr = self.leaves[leaf];
                let (i, n) = if topo.rail_optimized { (rack, topo.racks) } else { (slot, topo.gpus_per_rack) };
                (gpu.center_top(), spread(lr, i, n, lr.bottom()))
            }
            (NodeId::Leaf(leaf), NodeId::Spine(spine)) => {
                let lr = self.leaves[leaf];
                let sr = self.spines[spine];
                (spread(lr, spine, topo.spines, lr.top()), spread(sr, leaf, topo.leaves, sr.bottom()))
            }
            _ => (Pos2::ZERO, Pos2::ZERO),
        }
    }
}

/// Columns and GPU size for `g` GPUs in a `w` × `h` box: rows as even as
/// possible, and as few rows as possible while GPUs stay within 75% of the
/// biggest size any grid allows.
fn gpu_grid(g: usize, w: f32, h: f32) -> (usize, f32) {
    let options: Vec<(usize, f32)> = (1..=g)
        .map(|rows| g.div_ceil(rows))
        .map(|cols| {
            let rows = g.div_ceil(cols);
            (cols, (w / cols as f32 * 0.74).min(h / rows as f32 * 0.74).min(40.0))
        })
        .collect();
    let best = options.iter().map(|o| o.1).fold(0.0, f32::max);
    options.into_iter().find(|o| o.1 >= best * 0.75).unwrap_or((g, best)) // fewest rows come first
}

/// A point along the edge of `rect` at height `y`, slot `i` of `n`.
fn spread(rect: Rect, i: usize, n: usize, y: f32) -> Pos2 {
    let inset = rect.width() * 0.12;
    let span = rect.width() - 2.0 * inset;
    let x = rect.left() + inset + span * (i as f32 + 0.5) / n.max(1) as f32;
    pos2(x, y)
}

fn link_width(kind: LinkKind) -> f32 {
    match kind {
        LinkKind::NvLink => 3.0,
        LinkKind::Nic => 1.6,
        LinkKind::Uplink => 3.2,
    }
}

/// Draws the cluster. `anim` is the animation clock in seconds (frozen while paused).
pub fn show(ui: &mut egui::Ui, report: &StepReport, moment: &Moment, anim: f64, step_progress: (f64, f64)) {
    let size = ui.available_size();
    let (response, painter) = ui.allocate_painter(size, Sense::hover());
    let full = response.rect;
    painter.rect_filled(full, CornerRadius::ZERO, theme::GROUND);

    let topo = &report.topology;
    let header_h = 54.0;
    let legend_h = 30.0;
    let area = Rect::from_min_max(
        pos2(full.left() + 16.0, full.top() + header_h),
        pos2(full.right() - 16.0, full.bottom() - legend_h),
    );
    let layout = Layout::new(area, topo);

    header(&painter, full, report, moment, step_progress);

    let phase = moment.phase.map(|idx| &report.phases[idx]);
    let busy = |link: usize, dir: Dir| phase.map_or(0.0, |p| p.link_busy_share(topo, link, dir));
    let bottleneck = report.bottleneck;

    // racks and their NVLink switch bars, under the links
    for (rack, rect) in layout.racks.iter().enumerate() {
        painter.rect_filled(*rect, CornerRadius::same(6), theme::PANEL);
        painter.rect_stroke(*rect, CornerRadius::same(6), Stroke::new(1.0, theme::LINE), StrokeKind::Inside);
        painter.text(
            rect.center_bottom() - vec2(0.0, 6.0),
            Align2::CENTER_BOTTOM,
            format!("Rack {rack}"),
            FontId::proportional(13.0),
            theme::MUTED,
        );
    }

    // links
    let mut hovered: Option<(usize, f32)> = None;
    let pointer = response.hover_pos();
    for (idx, link) in topo.links.iter().enumerate() {
        let (a, b) = layout.ends(topo, idx);
        let share = busy(idx, Dir::Up).max(busy(idx, Dir::Down));
        let mut color = theme::load_color(share);
        if link.kind == LinkKind::NvLink && (0.01..0.9).contains(&share) {
            color = theme::NVBLUE;
        }
        let is_bottleneck = bottleneck.is_some_and(|bn| bn.link == idx);
        if is_bottleneck {
            painter.line_segment([a, b], Stroke::new(link_width(link.kind) + 9.0, theme::CORAL.gamma_multiply(0.22)));
        }
        painter.line_segment([a, b], Stroke::new(link_width(link.kind), color));
        if let Some(p) = pointer {
            let d = distance_to_segment(p, a, b);
            if d < 6.0 && hovered.is_none_or(|(_, best)| d < best) {
                hovered = Some((idx, d));
            }
        }
        for dir in Dir::BOTH {
            let s = busy(idx, dir);
            if s >= 0.01 {
                flow_dots(&painter, a, b, dir, s, anim, color);
            }
        }
    }

    // switches
    let nvlink_active = phase.is_some_and(|p| p.kind == PhaseKind::InRack);
    for bar in &layout.nvbars {
        let fill = if nvlink_active { theme::NVBLUE.gamma_multiply(0.35) } else { theme::RAISED };
        painter.rect_filled(*bar, CornerRadius::same(4), fill);
        painter.text(bar.center(), Align2::CENTER_CENTER, "NVLink", FontId::proportional(10.5), theme::MUTED);
    }
    for (leaf, rect) in layout.leaves.iter().enumerate() {
        let name = if topo.rail_optimized { format!("Rail {leaf}") } else { format!("Rack {leaf} switch") };
        switch_box(&painter, *rect, &name, phase.is_some_and(|p| p.kind == PhaseKind::InNetwork));
    }
    for (spine, rect) in layout.spines.iter().enumerate() {
        switch_box(&painter, *rect, &format!("Spine {spine}"), phase.is_some_and(|p| p.kind == PhaseKind::InNetwork && topo.spines > 0));
    }
    if topo.spines == 0 {
        painter.text(
            pos2(area.center().x, area.top() + area.height() * 0.12),
            Align2::CENTER_CENTER,
            "One rack: no spine switches needed",
            FontId::proportional(14.0),
            theme::MUTED,
        );
    }

    // GPUs
    let computing = matches!(moment.gpu, SegmentKind::Forward | SegmentKind::Backward);
    for slots in &layout.gpus {
        for (slot, rect) in slots.iter().enumerate() {
            let radius = CornerRadius::same(3);
            if computing {
                painter.rect_filled(*rect, radius, theme::TEAL);
            } else {
                painter.rect_filled(*rect, radius, theme::GROUND);
                painter.rect_stroke(*rect, radius, Stroke::new(1.6, theme::CORAL), StrokeKind::Inside);
            }
            if rect.width() >= 16.0 {
                let ink = if computing { theme::GROUND } else { theme::CORAL };
                painter.text(rect.center(), Align2::CENTER_CENTER, slot.to_string(), FontId::proportional(11.0), ink);
            }
        }
    }

    // the bottleneck callout
    if let Some(bn) = bottleneck {
        let (a, b) = layout.ends(topo, bn.link);
        callout(&painter, area, a.lerp(b, 0.5), &topo.link_name(bn.link, bn.dir));
    }

    legend(&painter, full, legend_h);

    if let Some((idx, _)) = hovered {
        response.on_hover_ui_at_pointer(|ui| link_tooltip(ui, report, idx, moment));
    }
}

fn header(painter: &Painter, full: Rect, report: &StepReport, moment: &Moment, (t, step): (f64, f64)) {
    let left = full.left_top() + vec2(18.0, 12.0);
    painter.text(left, Align2::LEFT_TOP, moment.describe(report), FontId::proportional(17.0), theme::INK);
    painter.text(
        left + vec2(0.0, 24.0),
        Align2::LEFT_TOP,
        format!("{} of {} into the step", copy::duration(t), copy::duration(step)),
        FontId::proportional(12.5),
        theme::MUTED,
    );
}

fn switch_box(painter: &Painter, rect: Rect, name: &str, summing: bool) {
    painter.rect_filled(rect, CornerRadius::same(4), theme::RAISED);
    let stroke = if summing { Stroke::new(1.6, theme::AMBER) } else { Stroke::new(1.0, theme::LINE) };
    painter.rect_stroke(rect, CornerRadius::same(4), stroke, StrokeKind::Inside);
    let font = FontId::proportional(12.0);
    let galley = painter.layout_no_wrap(name.to_owned(), font.clone(), theme::INK);
    let text = if galley.size().x + 8.0 > rect.width() {
        name.rsplit(' ').next().unwrap_or(name).to_owned()
    } else {
        name.to_owned()
    };
    painter.text(rect.center(), Align2::CENTER_CENTER, text, font, theme::INK);
    if summing {
        painter.text(rect.center_bottom() + vec2(0.0, 2.0), Align2::CENTER_TOP, "Σ", FontId::proportional(12.0), theme::AMBER);
    }
}

/// Dots moving along a link in `dir`; more dots when the link is busier.
fn flow_dots(painter: &Painter, a: Pos2, b: Pos2, dir: Dir, busy: f64, anim: f64, color: Color32) {
    let (from, to) = match dir {
        Dir::Up => (a, b),
        Dir::Down => (b, a),
    };
    let along = to - from;
    let len = along.length();
    if len < 4.0 {
        return;
    }
    let normal = vec2(-along.y, along.x) / len;
    let side = if dir == Dir::Up { 2.5 } else { -2.5 };
    let count = ((len / 26.0) * busy as f32).ceil().clamp(1.0, 40.0) as usize;
    let speed = 0.35; // link lengths per second
    for i in 0..count {
        let f = ((anim * speed) as f32 + i as f32 / count as f32).fract();
        let p = from + along * f + normal * side;
        painter.circle_filled(p, 2.4, color.gamma_multiply(1.15));
    }
}

fn callout(painter: &Painter, area: Rect, at: Pos2, name: &str) {
    let title_font = FontId::proportional(13.5);
    let body_font = FontId::proportional(12.0);
    let title = painter.layout_no_wrap("Bottleneck".to_owned(), title_font, theme::CORAL);
    let body = painter.layout_no_wrap(name.to_owned(), body_font, theme::INK);
    let w = title.size().x.max(body.size().x) + 16.0;
    let h = title.size().y + body.size().y + 12.0;
    let mut min = at + vec2(18.0, -h / 2.0);
    if min.x + w > area.right() {
        min.x = at.x - 18.0 - w;
    }
    min.y = min.y.clamp(area.top(), area.bottom() - h);
    let rect = Rect::from_min_size(min, vec2(w, h));
    let anchor = if rect.left() > at.x { rect.left_center() } else { rect.right_center() };
    painter.line_segment([at, anchor], Stroke::new(1.2, theme::CORAL));
    painter.circle_filled(at, 3.5, theme::CORAL);
    painter.rect_filled(rect, CornerRadius::same(4), theme::GROUND);
    painter.rect_stroke(rect, CornerRadius::same(4), Stroke::new(1.2, theme::CORAL), StrokeKind::Inside);
    let title_h = title.size().y;
    painter.galley(rect.left_top() + vec2(8.0, 5.0), title, theme::CORAL);
    painter.galley(rect.left_top() + vec2(8.0, 7.0 + title_h), body, theme::INK);
}

fn legend(painter: &Painter, full: Rect, h: f32) {
    let y = full.bottom() - h / 2.0;
    let mut x = full.left() + 18.0;
    let font = FontId::proportional(12.0);
    painter.text(pos2(x, y), Align2::LEFT_CENTER, "Link colour:", font.clone(), theme::MUTED);
    x += 80.0;
    for (share, label) in theme::LOAD_BANDS {
        painter.line_segment([pos2(x, y), pos2(x + 22.0, y)], Stroke::new(3.0, theme::load_color(share)));
        x += 28.0;
        let g = painter.layout_no_wrap(label.to_owned(), font.clone(), theme::MUTED);
        let w = g.size().x;
        painter.galley(pos2(x, y - g.size().y / 2.0), g, theme::MUTED);
        x += w + 16.0;
    }
    painter.line_segment([pos2(x, y), pos2(x + 22.0, y)], Stroke::new(3.0, theme::NVBLUE));
    x += 28.0;
    painter.text(pos2(x, y), Align2::LEFT_CENTER, "NVLink in use", font.clone(), theme::MUTED);
    x += 100.0;
    let gpu = Rect::from_center_size(pos2(x + 6.0, y), Vec2::splat(11.0));
    painter.rect_filled(gpu, CornerRadius::same(2), theme::TEAL);
    painter.text(pos2(x + 16.0, y), Align2::LEFT_CENTER, "GPU computing", font.clone(), theme::MUTED);
    x += 116.0;
    let gpu = Rect::from_center_size(pos2(x + 6.0, y), Vec2::splat(11.0));
    painter.rect_stroke(gpu, CornerRadius::same(2), Stroke::new(1.5, theme::CORAL), StrokeKind::Inside);
    painter.text(pos2(x + 16.0, y), Align2::LEFT_CENTER, "GPU waiting", font, theme::MUTED);
}

fn link_tooltip(ui: &mut egui::Ui, report: &StepReport, link: usize, moment: &Moment) {
    let topo = &report.topology;
    let l = &topo.links[link];
    let what = match l.kind {
        LinkKind::NvLink => "NVLink inside the rack",
        LinkKind::Nic => "GPU network card to its switch",
        LinkKind::Uplink => "Uplink from a leaf switch to the spine",
    };
    ui.label(egui::RichText::new(what).strong());
    ui.label(format!("{} each way", copy::gbps(l.capacity * 8.0 / 1e9)));
    match moment.phase {
        Some(idx) => {
            let p = &report.phases[idx];
            for dir in Dir::BOTH {
                let flows = p.loads.flows[link][dir.index()];
                let share = p.link_busy_share(topo, link, dir);
                ui.label(format!(
                    "{}: {} busy, {} flow{}",
                    topo.link_name(link, dir),
                    copy::percent(share),
                    flows,
                    if flows == 1 { "" } else { "s" }
                ));
            }
        }
        None => {
            ui.label("Idle right now: no gradient sync is running.");
        }
    }
}

fn distance_to_segment(p: Pos2, a: Pos2, b: Pos2) -> f32 {
    let ab = b - a;
    let t = ((p - a).dot(ab) / ab.length_sq().max(1e-6)).clamp(0.0, 1.0);
    (a + ab * t).distance(p)
}

#[cfg(test)]
mod tests {
    use super::gpu_grid;

    #[test]
    fn eight_gpus_in_a_wide_rack_sit_in_one_row() {
        assert_eq!(gpu_grid(8, 344.0, 160.0).0, 8);
    }

    #[test]
    fn sixteen_gpus_in_a_narrow_rack_make_a_square() {
        assert_eq!(gpu_grid(16, 109.0, 160.0).0, 4);
    }

    #[test]
    fn rows_are_even() {
        for g in 2..=16 {
            let (cols, _) = gpu_grid(g, 120.0, 160.0);
            let rows = g.div_ceil(cols);
            assert!(rows * cols - g < cols, "{g} GPUs in {cols} columns leaves an empty row");
        }
    }
}
