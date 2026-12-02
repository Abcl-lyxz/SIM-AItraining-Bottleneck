//! Behaviour of the training-step model: each fix must move its metric the way
//! the real technique does, and the baseline must show the inter-rack bottleneck.

use rack_net_lab::model::{Fix, Fixes, LinkKind, Scenario, StepReport, simulate};

const GB: f64 = 1e9;

fn base() -> Scenario {
    Scenario::default()
}

fn with(fixes: &[Fix]) -> Fixes {
    let mut f = Fixes::default();
    for &fix in fixes {
        f.set(fix, true);
    }
    f
}

fn bottleneck_kind(r: &StepReport) -> LinkKind {
    let b = r.bottleneck.expect("a bandwidth-bound step has a bottleneck link");
    r.topology.links[b.link].kind
}

fn close(a: f64, b: f64, rel: f64) -> bool {
    (a - b).abs() <= rel * b.abs()
}

#[test]
fn default_scenario_is_two_racks_of_eight_gpus_with_4_to_1_uplinks() {
    let s = base();
    assert_eq!((s.racks, s.gpus_per_rack), (2, 8));
    assert_eq!(s.oversubscription, 4.0);
    assert!(close(s.gradient_bytes(), 14.0 * GB, 1e-9));
}

#[test]
fn baseline_is_bottlenecked_on_a_rack_uplink_and_gpus_mostly_wait() {
    let r = simulate(&base(), &Fixes::default());
    assert_eq!(bottleneck_kind(&r), LinkKind::Uplink);
    assert!(r.gpu_busy < 0.3, "gpu busy was {}", r.gpu_busy);
    assert!(r.step_s > r.compute_s * 3.0);
}

#[test]
fn non_blocking_fabric_with_adaptive_routing_is_limited_by_the_gpu_nic() {
    let r = simulate(&base(), &with(&[Fix::NonBlocking, Fix::AdaptiveRouting]));
    let n = 16.0;
    let nic = 400e9 / 8.0;
    let ring_bytes = 2.0 * (n - 1.0) / n * 14.0 * GB;
    assert!(close(r.comm_s, ring_bytes / nic, 0.01), "comm {}", r.comm_s);
    assert_eq!(bottleneck_kind(&r), LinkKind::Nic);
}

#[test]
fn more_oversubscription_means_slower_sync() {
    let f = with(&[Fix::AdaptiveRouting]);
    let mut last = 0.0;
    for ratio in [1.0, 2.0, 4.0, 8.0] {
        let s = Scenario { oversubscription: ratio, ..base() };
        let comm = simulate(&s, &f).comm_s;
        assert!(comm >= last, "ratio {ratio}: {comm} < {last}");
        last = comm;
    }
    let one = simulate(&Scenario { oversubscription: 1.0, ..base() }, &f).comm_s;
    let eight = simulate(&Scenario { oversubscription: 8.0, ..base() }, &f).comm_s;
    assert!(eight > one * 7.0);
}

#[test]
fn hierarchical_all_reduce_cuts_spine_traffic_by_about_gpus_per_rack() {
    let flat = simulate(&base(), &Fixes::default());
    let hier = simulate(&base(), &with(&[Fix::Hierarchical]));
    // flat ring: every one of the 16 hops crosses racks, 2(N-1)/N * M each.
    // hierarchical: 8 slices of M/8 cross, 2(R-1)/R * M/8 per GPU.
    let expected_ratio = 15.0 * 8.0 * 2.0 / 16.0;
    assert!(close(flat.spine_bytes / hier.spine_bytes, expected_ratio, 1e-6));
    assert!(hier.step_s < flat.step_s / 4.0);
}

#[test]
fn hierarchical_all_reduce_runs_in_three_phases_two_of_them_on_nvlink() {
    let r = simulate(&base(), &with(&[Fix::Hierarchical]));
    assert_eq!(r.phases.len(), 3);
    for idx in [0, 2] {
        let p = &r.phases[idx];
        for (link, load) in r.topology.links.iter().zip(&p.loads.bytes) {
            if link.kind != LinkKind::NvLink {
                assert_eq!(*load, [0.0, 0.0], "phase {idx} used a {:?} link", link.kind);
            }
        }
    }
}

#[test]
fn adaptive_routing_is_never_slower_than_ecmp_and_faster_when_flows_collide() {
    let mut strictly_faster = 0;
    for seed in 0..32 {
        let s = Scenario { ecmp_seed: seed, oversubscription: 1.0, ..base() };
        let ecmp = simulate(&s, &Fixes::default()).comm_s;
        let ar = simulate(&s, &with(&[Fix::AdaptiveRouting])).comm_s;
        assert!(ar <= ecmp * (1.0 + 1e-9), "seed {seed}: AR {ar} > ECMP {ecmp}");
        if ar < ecmp * 0.9 {
            strictly_faster += 1;
        }
    }
    assert!(strictly_faster > 16, "only {strictly_faster} of 32 seeds collided");
}

#[test]
fn rerolling_the_ecmp_hash_changes_which_flows_collide() {
    let times: Vec<f64> = (0..16)
        .map(|seed| simulate(&Scenario { ecmp_seed: seed, oversubscription: 1.0, ..base() }, &Fixes::default()).comm_s)
        .collect();
    let min = times.iter().cloned().fold(f64::INFINITY, f64::min);
    let max = times.iter().cloned().fold(0.0, f64::max);
    assert!(max > min * 1.2, "hash seed made no difference: {times:?}");
}

#[test]
fn compression_divides_network_time_by_its_ratio() {
    let plain = simulate(&base(), &Fixes::default());
    for ratio in [2.0, 4.0] {
        let mut f = with(&[Fix::Compression]);
        f.compression_ratio = ratio;
        let r = simulate(&base(), &f);
        assert!(close(plain.comm_s / r.comm_s, ratio, 0.01), "ratio {ratio}");
        assert!(close(plain.network_bytes / r.network_bytes, ratio, 1e-9));
        assert!(r.compute_s > plain.compute_s, "encoding must cost some GPU time");
    }
}

#[test]
fn sharp_sends_each_gradient_once_instead_of_almost_twice() {
    let ring = simulate(&base(), &with(&[Fix::NonBlocking, Fix::AdaptiveRouting]));
    let sharp = simulate(&base(), &with(&[Fix::NonBlocking, Fix::AdaptiveRouting, Fix::Sharp]));
    let n = 16.0;
    assert!(close(ring.network_bytes / sharp.network_bytes, 2.0 * (n - 1.0) / n, 1e-9));
    assert!(sharp.comm_s < ring.comm_s * 0.6);
}

#[test]
fn sharp_spine_carries_one_combined_stream_per_rack() {
    let sharp = simulate(&base(), &with(&[Fix::Sharp]));
    // each of 2 ToRs sends the 14 GB sum up once
    assert!(close(sharp.spine_bytes, 2.0 * 14.0 * GB, 1e-9));
}

#[test]
fn rail_optimized_keeps_same_slot_traffic_off_the_spine() {
    let hier_rail = simulate(&base(), &with(&[Fix::Hierarchical, Fix::RailOptimized]));
    assert_eq!(hier_rail.spine_bytes, 0.0);
    // In the rack-interleaved ring only the hop from the last rack back to the
    // first rack changes slot, so 1 hop in R still needs the spine.
    for racks in [2, 4, 8] {
        let s = Scenario { racks, ..base() };
        let flat = simulate(&s, &Fixes::default());
        let flat_rail = simulate(&s, &with(&[Fix::RailOptimized]));
        assert!(close(flat_rail.spine_bytes, flat.spine_bytes / racks as f64, 1e-9), "racks {racks}");
        assert!(flat_rail.step_s < flat.step_s, "racks {racks}");
    }
}

#[test]
fn rail_optimized_turns_leaf_switches_into_one_per_gpu_slot() {
    let r = simulate(&base(), &with(&[Fix::RailOptimized]));
    assert_eq!(r.topology.leaves, 8);
    let plain = simulate(&base(), &Fixes::default());
    assert_eq!(plain.topology.leaves, 2);
}

#[test]
fn overlap_hides_sync_behind_backward_but_not_more() {
    for compute_ms in [50.0, 400.0, 3000.0] {
        let s = Scenario { compute_ms, ..base() };
        let f = with(&[Fix::Hierarchical, Fix::NonBlocking, Fix::AdaptiveRouting]);
        let mut fo = f;
        fo.overlap = true;
        let plain = simulate(&s, &f);
        let over = simulate(&s, &fo);
        assert!(over.step_s < plain.step_s, "compute {compute_ms}");
        assert!(over.step_s >= plain.compute_s.max(plain.comm_s) - 1e-12);
        assert!(close(plain.step_s, plain.compute_s + plain.comm_s, 1e-12));
    }
}

#[test]
fn single_rack_sends_nothing_over_the_network() {
    let s = Scenario { racks: 1, ..base() };
    for fixes in [Fixes::default(), Fixes::all()] {
        let r = simulate(&s, &fixes);
        assert_eq!(r.network_bytes, 0.0);
        assert_eq!(r.spine_bytes, 0.0);
        assert_eq!(bottleneck_kind(&r), LinkKind::NvLink);
    }
}

#[test]
fn every_fix_alone_is_no_slower_than_baseline_on_the_default_cluster() {
    let baseline = simulate(&base(), &Fixes::default()).step_s;
    for fix in Fix::ALL {
        let t = simulate(&base(), &Fixes::only(fix)).step_s;
        assert!(t <= baseline, "{fix:?} alone: {t} > {baseline}");
    }
}

#[test]
fn all_fixes_together_keep_gpus_busy_most_of_the_time() {
    let r = simulate(&base(), &Fixes::all());
    assert!(r.gpu_busy > 0.9, "busy {}", r.gpu_busy);
    assert!(close(r.effective_gpus, r.gpu_busy * 16.0, 1e-12));
}

#[test]
fn step_timeline_covers_the_whole_step_on_the_gpu_lane() {
    for fixes in [Fixes::default(), Fixes::all()] {
        let r = simulate(&base(), &fixes);
        let gpu: Vec<_> = r.segments.iter().filter(|s| s.lane == rack_net_lab::model::Lane::Gpu).collect();
        assert_eq!(gpu.first().unwrap().start, 0.0);
        assert!(close(gpu.last().unwrap().end, r.step_s, 1e-12));
        for w in gpu.windows(2) {
            assert!(close(w[0].end, w[1].start, 1e-12));
        }
    }
}

#[test]
fn larger_clusters_still_have_a_bottleneck_and_scale_sensibly() {
    for racks in 1..=8 {
        for gpus_per_rack in [2, 4, 8, 16] {
            let s = Scenario { racks, gpus_per_rack, ..base() };
            for fixes in [Fixes::default(), Fixes::all()] {
                let r = simulate(&s, &fixes);
                assert!(r.step_s.is_finite() && r.step_s >= r.compute_s);
                assert!(r.gpu_busy > 0.0 && r.gpu_busy <= 1.0);
                assert!(r.bottleneck.is_some());
            }
        }
    }
}

#[test]
fn out_of_range_knobs_are_clamped_not_crashing() {
    let s = Scenario { racks: 0, gpus_per_rack: 999, model_params_b: -3.0, compute_ms: f64::NAN, ..base() };
    let r = simulate(&s, &Fixes::default());
    assert!(r.step_s.is_finite());
    assert!(r.topology.racks >= 1 && r.topology.gpus_per_rack <= 16);
}
