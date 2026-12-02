//! The app used the way a person uses it: through its widgets, found by their
//! labels (the same accessibility tree a screen reader sees).

use egui_kittest::Harness;
use eframe::egui::Role;
use egui_kittest::kittest::Queryable;
use rack_net_lab::app::LabApp;
use rack_net_lab::app::copy::{self, fix_text};
use rack_net_lab::model::Fix;

fn app() -> Harness<'static, LabApp> {
    let mut harness = Harness::builder().with_size([1480.0, 940.0]).build_eframe(|cc| {
        let mut app = LabApp::new(cc);
        app.playing = false;
        app
    });
    harness.run_steps(3);
    harness
}

/// Scroll the left panel until the widget is visible, then click it, as a person would.
fn click_after_scrolling(harness: &mut Harness<'_, LabApp>, label: &str) {
    harness.get_by_label(label).scroll_to_me();
    harness.run_steps(3);
    harness.get_by_label(label).click();
}

fn step_s(harness: &mut Harness<'_, LabApp>) -> f64 {
    harness.state_mut().reports().current.step_s
}

#[test]
fn opens_on_the_baseline_and_names_its_bottleneck() {
    let harness = app();
    harness.get_by_label("Bottleneck:");
    harness.get_by_label_contains("4:1 oversubscription");
    harness.get_by_label("turn on a fix to compare");
    assert_eq!(harness.state().fixes.count_on(), 0);
}

#[test]
fn ticking_a_fix_makes_the_step_faster_and_shows_by_how_much() {
    let mut harness = app();
    let before = step_s(&mut harness);
    harness.get_by_label(fix_text(Fix::Hierarchical).title).click();
    harness.run_steps(2);
    assert!(harness.state().fixes.hierarchical);
    let after = step_s(&mut harness);
    assert!(after < before / 4.0, "{after} vs {before}");
    harness.get_by_label(&copy::speedup(before, after));
}

#[test]
fn each_fix_has_a_checkbox_and_its_explanation_on_screen() {
    let harness = app();
    for fix in Fix::ALL {
        let text = fix_text(fix);
        harness.get_by_label(text.title);
        harness.get_by_label(text.summary);
    }
    assert_eq!(harness.get_all_by_label("How it works").count(), 7);
}

#[test]
fn each_metric_has_a_plain_english_caption() {
    let harness = app();
    for m in [&copy::STEP_TIME, &copy::GPU_BUSY, &copy::USEFUL_GPUS, &copy::SPINE_TRAFFIC] {
        harness.get_by_label(m.label);
    }
    for caption in [copy::GPU_BUSY.caption, copy::USEFUL_GPUS.caption, copy::SPINE_TRAFFIC.caption] {
        harness.get_by_label(caption);
    }
}

#[test]
fn all_fixes_on_then_off_round_trips() {
    let mut harness = app();
    harness.get_by_label("All fixes on").click();
    harness.run_steps(2);
    assert_eq!(harness.state().fixes.count_on(), 7);
    let fast = step_s(&mut harness);
    harness.get_by_label("All fixes off").click();
    harness.run_steps(2);
    assert_eq!(harness.state().fixes.count_on(), 0);
    assert!(step_s(&mut harness) > fast * 3.0);
}

#[test]
fn the_racks_slider_answers_the_keyboard_and_resizes_the_cluster() {
    let mut harness = app();
    harness.get_by_role_and_label(Role::Slider, "Racks").focus();
    harness.run_steps(1);
    harness.key_press(eframe::egui::Key::ArrowRight);
    harness.run_steps(2);
    assert_eq!(harness.state().scenario.racks, 3);
    assert_eq!(harness.state_mut().reports().current.topology.racks, 3);
}

#[test]
fn non_blocking_fix_locks_oversubscription_at_one_to_one_and_says_why() {
    let mut harness = app();
    click_after_scrolling(&mut harness, fix_text(Fix::NonBlocking).title);
    harness.run_steps(2);
    harness.get_by_label("Set to 1:1 by the non-blocking fabric fix.");
    assert_eq!(harness.state_mut().reports().current.topology.oversubscription, 1.0);
}

#[test]
fn rerolling_ecmp_changes_the_hash_and_is_disabled_under_adaptive_routing() {
    let mut harness = app();
    let seed = harness.state().scenario.ecmp_seed;
    click_after_scrolling(&mut harness, "Re-roll ECMP hash");
    harness.run_steps(2);
    assert_eq!(harness.state().scenario.ecmp_seed, seed + 1);
    click_after_scrolling(&mut harness, fix_text(Fix::AdaptiveRouting).title);
    harness.run_steps(2);
    harness.get_by_label("Off while adaptive routing spreads every flow.");
}

#[test]
fn play_and_pause_move_the_playhead_only_while_playing() {
    let mut harness = app();
    let start = harness.state().playhead;
    harness.run_steps(5);
    assert_eq!(harness.state().playhead, start, "paused app moved");
    click_after_scrolling(&mut harness, "Play");
    harness.run_steps(5);
    assert!(harness.state().playhead != start, "playing app did not move");
    harness.get_by_label("Pause");
}

#[test]
fn every_setup_renders_without_missing_glyphs_or_unlabelled_widgets() {
    // Runs the whole UI for several cluster shapes and fix sets; egui_kittest
    // fails on missing glyphs and on widgets without an accessible name.
    for (racks, gpus) in [(1, 2), (2, 8), (5, 11), (8, 16)] {
        for all in [false, true] {
            let mut harness = app();
            {
                let app = harness.state_mut();
                app.scenario.racks = racks;
                app.scenario.gpus_per_rack = gpus;
                app.fixes = if all { rack_net_lab::model::Fixes::all() } else { Default::default() };
            }
            for playhead in [0.05, 0.5, 0.95] {
                harness.state_mut().playhead = playhead;
                harness.run_steps(2);
            }
        }
    }
}
