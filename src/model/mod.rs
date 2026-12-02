//! Analytic model of one data-parallel training step across GPU racks.
//!
//! Every training step, each GPU computes gradients for its batch (forward and
//! backward pass), then all GPUs must add their gradients together (an
//! all-reduce) before the next step can start.
//!
//! The network is a two-tier leaf/spine fabric: each GPU has a NIC to a leaf
//! switch (the rack's top-of-rack switch, or a rail switch), and leaf switches
//! reach each other through spine switches. GPUs inside one rack also share a
//! fast NVLink domain.
//!
//! The all-reduce is split into phases. A phase is a set of transfers; it lasts
//! as long as its busiest link needs to move its bytes, plus a small latency per
//! algorithm step. In short: **the busiest link sets the pace.**

mod collective;
mod step;
mod topology;

pub use collective::{Loads, Phase, PhaseKind};
pub use step::{Lane, Segment, SegmentKind};
pub use topology::{Dir, Link, LinkKind, NodeId, Topology};

/// Gradients are kept in BF16: two bytes per parameter.
pub const BYTES_PER_PARAM: f64 = 2.0;

/// Extra GPU time spent encoding and decoding compressed gradients.
pub const COMPRESSION_COMPUTE_OVERHEAD: f64 = 0.04;

pub const MAX_RACKS: usize = 8;
pub const MAX_GPUS_PER_RACK: usize = 16;

/// The cluster and the training job: the knobs a user turns.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Scenario {
    pub racks: usize,
    pub gpus_per_rack: usize,
    /// Model size in billions of parameters.
    pub model_params_b: f64,
    /// Forward plus backward pass time of one step on one GPU, in milliseconds.
    pub compute_ms: f64,
    /// Speed of each GPU's network card, in gigabits per second each way.
    pub nic_gbps: f64,
    /// NVLink bandwidth of each GPU inside its rack, in gigabytes per second each way.
    pub nvlink_gbytes: f64,
    /// GPU-facing bandwidth of a leaf switch divided by its bandwidth to the spine.
    pub oversubscription: f64,
    /// Seed of the ECMP hash that picks one spine path per flow.
    pub ecmp_seed: u64,
}

impl Default for Scenario {
    fn default() -> Self {
        Self {
            racks: 2,
            gpus_per_rack: 8,
            model_params_b: 7.0,
            compute_ms: 400.0,
            nic_gbps: 400.0,
            nvlink_gbytes: 450.0,
            oversubscription: 4.0,
            ecmp_seed: 1,
        }
    }
}

impl Scenario {
    pub fn gpus(&self) -> usize {
        self.racks * self.gpus_per_rack
    }

    /// Size of one full set of gradients, in bytes.
    pub fn gradient_bytes(&self) -> f64 {
        self.model_params_b * 1e9 * BYTES_PER_PARAM
    }

    /// NIC speed in bytes per second.
    pub fn nic_bytes_per_s(&self) -> f64 {
        self.nic_gbps * 1e9 / 8.0
    }

    /// The same scenario with every knob forced into the range the model supports.
    pub fn sanitized(&self) -> Self {
        let finite_or = |v: f64, default: f64| if v.is_finite() { v } else { default };
        let d = Self::default();
        Self {
            racks: self.racks.clamp(1, MAX_RACKS),
            gpus_per_rack: self.gpus_per_rack.clamp(1, MAX_GPUS_PER_RACK),
            model_params_b: finite_or(self.model_params_b, d.model_params_b).clamp(0.01, 1000.0),
            compute_ms: finite_or(self.compute_ms, d.compute_ms).clamp(1.0, 60_000.0),
            nic_gbps: finite_or(self.nic_gbps, d.nic_gbps).clamp(1.0, 10_000.0),
            nvlink_gbytes: finite_or(self.nvlink_gbytes, d.nvlink_gbytes).clamp(1.0, 10_000.0),
            oversubscription: finite_or(self.oversubscription, d.oversubscription).clamp(1.0, 64.0),
            ecmp_seed: self.ecmp_seed,
        }
    }
}

/// One of the seven ways to relieve the inter-rack bottleneck.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Fix {
    Hierarchical,
    Overlap,
    Compression,
    NonBlocking,
    AdaptiveRouting,
    Sharp,
    RailOptimized,
}

impl Fix {
    pub const ALL: [Fix; 7] = [
        Fix::Hierarchical,
        Fix::Overlap,
        Fix::Compression,
        Fix::NonBlocking,
        Fix::AdaptiveRouting,
        Fix::Sharp,
        Fix::RailOptimized,
    ];
}

/// Which fixes are switched on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fixes {
    pub hierarchical: bool,
    pub overlap: bool,
    pub compression: bool,
    /// How many times smaller compressed gradients are (2 = 8-bit, 4 = 4-bit).
    pub compression_ratio: f64,
    pub non_blocking: bool,
    pub adaptive_routing: bool,
    pub sharp: bool,
    pub rail_optimized: bool,
}

impl Default for Fixes {
    fn default() -> Self {
        Self {
            hierarchical: false,
            overlap: false,
            compression: false,
            compression_ratio: 2.0,
            non_blocking: false,
            adaptive_routing: false,
            sharp: false,
            rail_optimized: false,
        }
    }
}

impl Fixes {
    /// Only `fix` switched on.
    pub fn only(fix: Fix) -> Self {
        let mut f = Self::default();
        f.set(fix, true);
        f
    }

    /// Every fix switched on.
    pub fn all() -> Self {
        let mut f = Self::default();
        for fix in Fix::ALL {
            f.set(fix, true);
        }
        f
    }

    pub fn get(&self, fix: Fix) -> bool {
        match fix {
            Fix::Hierarchical => self.hierarchical,
            Fix::Overlap => self.overlap,
            Fix::Compression => self.compression,
            Fix::NonBlocking => self.non_blocking,
            Fix::AdaptiveRouting => self.adaptive_routing,
            Fix::Sharp => self.sharp,
            Fix::RailOptimized => self.rail_optimized,
        }
    }

    pub fn set(&mut self, fix: Fix, on: bool) {
        let flag = match fix {
            Fix::Hierarchical => &mut self.hierarchical,
            Fix::Overlap => &mut self.overlap,
            Fix::Compression => &mut self.compression,
            Fix::NonBlocking => &mut self.non_blocking,
            Fix::AdaptiveRouting => &mut self.adaptive_routing,
            Fix::Sharp => &mut self.sharp,
            Fix::RailOptimized => &mut self.rail_optimized,
        };
        *flag = on;
    }

    pub fn count_on(&self) -> usize {
        Fix::ALL.iter().filter(|&&f| self.get(f)).count()
    }
}

/// The link that sets the pace of the slowest phase.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bottleneck {
    pub phase: usize,
    pub link: usize,
    pub dir: Dir,
    /// Share of the phase during which this link is moving data (1.0 = always busy).
    pub busy_share: f64,
}

/// Everything the model works out about one training step.
#[derive(Clone, Debug)]
pub struct StepReport {
    pub scenario: Scenario,
    pub fixes: Fixes,
    pub topology: Topology,
    pub phases: Vec<Phase>,
    pub segments: Vec<Segment>,
    /// Forward + backward time, including compression overhead.
    pub compute_s: f64,
    /// Total time of all sync phases if run back to back.
    pub comm_s: f64,
    pub step_s: f64,
    /// Share of the step during which GPUs compute instead of waiting.
    pub gpu_busy: f64,
    /// GPUs' worth of useful work: number of GPUs times `gpu_busy`.
    pub effective_gpus: f64,
    /// Bytes all GPUs send into the network (NIC, towards the switch) per step.
    pub network_bytes: f64,
    /// Bytes leaf switches send up to the spine per step.
    pub spine_bytes: f64,
    pub bottleneck: Option<Bottleneck>,
    /// True when compression was asked for but SHARP carried the cross-rack data uncompressed.
    pub compression_skipped_for_sharp: bool,
}

impl StepReport {
    /// Seconds of the step during which the GPUs wait for the network.
    pub fn exposed_comm_s(&self) -> f64 {
        (self.step_s - self.compute_s).max(0.0)
    }
}

/// Work out one training step of `scenario` with `fixes` applied.
pub fn simulate(scenario: &Scenario, fixes: &Fixes) -> StepReport {
    let s = scenario.sanitized();
    let topology = Topology::build(&s, fixes);
    let plan = collective::all_reduce(&topology, &s, fixes);

    let compression_active = fixes.compression && s.racks > 1;
    let overhead = if compression_active { COMPRESSION_COMPUTE_OVERHEAD } else { 0.0 };
    let compute_s = s.compute_ms / 1000.0 * (1.0 + overhead);
    let comm_s: f64 = plan.phases.iter().map(|p| p.duration_s).sum();
    let (step_s, segments) = step::timeline(compute_s, &plan.phases, fixes.overlap);
    let gpu_busy = compute_s / step_s;

    let mut network_bytes = 0.0;
    let mut spine_bytes = 0.0;
    for phase in &plan.phases {
        for (link, load) in topology.links.iter().zip(&phase.loads.bytes) {
            match link.kind {
                LinkKind::Nic => network_bytes += load[Dir::Up.index()],
                LinkKind::Uplink => spine_bytes += load[Dir::Up.index()],
                LinkKind::NvLink => {}
            }
        }
    }

    let bottleneck = plan
        .phases
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.duration_s.total_cmp(&b.1.duration_s))
        .and_then(|(idx, phase)| {
            phase.bottleneck.map(|(link, dir)| Bottleneck {
                phase: idx,
                link,
                dir,
                busy_share: phase.link_busy_share(&topology, link, dir),
            })
        });

    StepReport {
        scenario: s,
        fixes: *fixes,
        effective_gpus: gpu_busy * s.gpus() as f64,
        topology,
        phases: plan.phases,
        segments,
        compute_s,
        comm_s,
        step_s,
        gpu_busy,
        network_bytes,
        spine_bytes,
        bottleneck,
        compression_skipped_for_sharp: plan.compression_skipped_for_sharp,
    }
}
