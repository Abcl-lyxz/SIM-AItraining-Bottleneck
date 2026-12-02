//! Colours and text sizes. The palette is a cyanotype blueprint: deep blue
//! ground, pale ink, and three signal colours with one meaning each across the
//! whole app:
//! teal = useful work / data flowing freely, amber = network busy,
//! coral = stuck (the bottleneck, or GPUs waiting).

use eframe::egui::{self, Color32, FontFamily, FontId, Stroke, TextStyle, Theme};

pub const GROUND: Color32 = Color32::from_rgb(0x0F, 0x22, 0x36);
pub const PANEL: Color32 = Color32::from_rgb(0x13, 0x2A, 0x41);
pub const RAISED: Color32 = Color32::from_rgb(0x1A, 0x36, 0x52);
pub const LINE: Color32 = Color32::from_rgb(0x2E, 0x50, 0x71);
/// An idle link: 3.5:1 against the ground and 3.2:1 against panels (WCAG non-text contrast).
pub const IDLE: Color32 = Color32::from_rgb(0x54, 0x79, 0x9E);
pub const INK: Color32 = Color32::from_rgb(0xDC, 0xE6, 0xF0);
pub const MUTED: Color32 = Color32::from_rgb(0x9C, 0xB2, 0xC7);

pub const TEAL: Color32 = Color32::from_rgb(0x4F, 0xB0, 0xA8);
pub const TEAL_LIGHT: Color32 = Color32::from_rgb(0x86, 0xD0, 0xC8);
pub const AMBER: Color32 = Color32::from_rgb(0xE9, 0xB4, 0x4C);
pub const CORAL: Color32 = Color32::from_rgb(0xF2, 0x6B, 0x5E);
/// In-rack NVLink traffic.
pub const NVBLUE: Color32 = Color32::from_rgb(0x86, 0xAC, 0xE6);

/// A link's colour for how busy it is during the current phase (0..=1).
pub fn load_color(busy_share: f64) -> Color32 {
    match busy_share {
        s if s < 0.01 => IDLE,
        s if s < 0.5 => TEAL,
        s if s < 0.9 => AMBER,
        _ => CORAL,
    }
}

/// The words the legend uses for each colour band of `load_color`.
pub const LOAD_BANDS: [(f64, &str); 4] =
    [(0.0, "idle"), (0.3, "under half busy"), (0.7, "busy"), (1.0, "full: sets the pace")];

pub fn apply(ctx: &egui::Context) {
    ctx.set_theme(Theme::Dark);
    ctx.style_mut_of(Theme::Dark, |style| {
        style.text_styles = [
            (TextStyle::Heading, FontId::new(21.0, FontFamily::Proportional)),
            (TextStyle::Body, FontId::new(14.5, FontFamily::Proportional)),
            (TextStyle::Button, FontId::new(14.5, FontFamily::Proportional)),
            (TextStyle::Small, FontId::new(12.5, FontFamily::Proportional)),
            (TextStyle::Monospace, FontId::new(13.0, FontFamily::Monospace)),
        ]
        .into();
        style.spacing.item_spacing = egui::vec2(8.0, 6.0);
        style.spacing.slider_width = 150.0;

        let v = &mut style.visuals;
        v.panel_fill = PANEL;
        v.window_fill = RAISED;
        v.extreme_bg_color = GROUND;
        v.faint_bg_color = RAISED;
        v.override_text_color = Some(INK);
        v.hyperlink_color = TEAL_LIGHT;
        v.selection.bg_fill = Color32::from_rgb(0x2B, 0x6F, 0x8A);
        v.selection.stroke = Stroke::new(1.0, INK);
        v.widgets.noninteractive.bg_stroke = Stroke::new(1.0, LINE);
        v.widgets.noninteractive.fg_stroke = Stroke::new(1.0, INK);
        v.widgets.inactive.bg_fill = RAISED;
        v.widgets.inactive.weak_bg_fill = RAISED;
        v.widgets.inactive.fg_stroke = Stroke::new(1.0, INK);
        v.widgets.hovered.bg_fill = Color32::from_rgb(0x23, 0x46, 0x69);
        v.widgets.hovered.weak_bg_fill = Color32::from_rgb(0x23, 0x46, 0x69);
        v.widgets.active.bg_fill = Color32::from_rgb(0x2B, 0x56, 0x80);
        v.widgets.active.weak_bg_fill = Color32::from_rgb(0x2B, 0x56, 0x80);
    });
}
