//! Lays compute and sync out on a timeline for one training step.

use super::collective::Phase;

/// The backward pass is about two thirds of forward + backward.
pub const BACKWARD_SHARE: f64 = 2.0 / 3.0;
/// Gradient buckets synced while backward runs (when overlap is on).
pub const OVERLAP_BUCKETS: f64 = 8.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lane {
    /// What the GPUs' compute cores are doing.
    Gpu,
    /// What the network is doing.
    Network,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SegmentKind {
    Forward,
    Backward,
    /// GPUs idle, waiting for the gradient sync to finish.
    Waiting,
    /// Sync phase, by index into the report's phases.
    Sync(usize),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Segment {
    pub lane: Lane,
    pub kind: SegmentKind,
    pub start: f64,
    pub end: f64,
}

/// Returns the step time and the segments of both lanes.
pub(super) fn timeline(compute_s: f64, phases: &[Phase], overlap: bool) -> (f64, Vec<Segment>) {
    let _ = overlap;
    let forward = compute_s * (1.0 - BACKWARD_SHARE);
    let backward_end = compute_s;
    let comm: f64 = phases.iter().map(|p| p.duration_s).sum();

    let sync_start = backward_end;
    let step = sync_start + comm;

    let mut segments = vec![
        Segment { lane: Lane::Gpu, kind: SegmentKind::Forward, start: 0.0, end: forward },
        Segment { lane: Lane::Gpu, kind: SegmentKind::Backward, start: forward, end: backward_end },
    ];
    if step > backward_end {
        segments.push(Segment { lane: Lane::Gpu, kind: SegmentKind::Waiting, start: backward_end, end: step });
    }
    let mut t = sync_start;
    for (idx, phase) in phases.iter().enumerate() {
        let end = t + phase.duration_s;
        segments.push(Segment { lane: Lane::Network, kind: SegmentKind::Sync(idx), start: t, end });
        t = end;
    }
    (step, segments)
}
