//! The gradient all-reduce, as phases of transfers over the topology.

use super::topology::{Dir, Topology};
use super::{Fixes, Scenario};

/// Latency of one algorithm step whose transfers stay on NVLink.
pub const NVLINK_STEP_LATENCY_S: f64 = 2e-6;
/// Latency of one algorithm step whose transfers cross the network (NIC, switches).
pub const NETWORK_STEP_LATENCY_S: f64 = 6e-6;
/// Latency of one in-network (SHARP) reduction: up the switch tree and back.
pub const SHARP_LATENCY_S: f64 = 10e-6;

/// What a phase mostly uses, for colouring and explanations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PhaseKind {
    /// Inside each rack, over NVLink.
    InRack,
    /// GPU to GPU over NICs and switches.
    Network,
    /// Switches add the gradients up (SHARP).
    InNetwork,
}

/// Bytes, and the number of flows, carried by each direction of each link.
#[derive(Clone, Debug, PartialEq)]
pub struct Loads {
    /// `bytes[link][dir.index()]`
    pub bytes: Vec<[f64; 2]>,
    /// `flows[link][dir.index()]`: how many separate transfers share it.
    pub flows: Vec<[u32; 2]>,
}

impl Loads {
    fn new(links: usize) -> Self {
        Self { bytes: vec![[0.0; 2]; links], flows: vec![[0; 2]; links] }
    }

    fn add(&mut self, link: usize, dir: Dir, bytes: f64) {
        self.bytes[link][dir.index()] += bytes;
        self.flows[link][dir.index()] += 1;
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Phase {
    pub name: String,
    pub kind: PhaseKind,
    pub loads: Loads,
    /// Algorithm steps times their latency.
    pub latency_s: f64,
    /// Time of the busiest link plus `latency_s`.
    pub duration_s: f64,
    /// The busiest link and direction, if any bytes move.
    pub bottleneck: Option<(usize, Dir)>,
}

impl Phase {
    fn finish(name: &str, kind: PhaseKind, loads: Loads, latency_s: f64, topo: &Topology) -> Self {
        let mut slowest = 0.0;
        let mut bottleneck = None;
        for (idx, link) in topo.links.iter().enumerate() {
            for dir in Dir::BOTH {
                let t = loads.bytes[idx][dir.index()] / link.capacity;
                if t > slowest {
                    slowest = t;
                    bottleneck = Some((idx, dir));
                }
            }
        }
        Self { name: name.to_owned(), kind, loads, latency_s, duration_s: slowest + latency_s, bottleneck }
    }

    /// Share of this phase during which `link` in `dir` is moving data (0..=1).
    pub fn link_busy_share(&self, topo: &Topology, link: usize, dir: Dir) -> f64 {
        if self.duration_s <= 0.0 {
            return 0.0;
        }
        let t = self.loads.bytes[link][dir.index()] / topo.links[link].capacity;
        (t / self.duration_s).min(1.0)
    }
}

pub(super) struct Plan {
    pub phases: Vec<Phase>,
    pub compression_skipped_for_sharp: bool,
}

type Gpu = (usize, usize);

/// How flows between leaf switches pick their spine.
#[derive(Clone, Copy)]
enum Routing {
    /// One spine per flow, picked by hashing the flow (equal-cost multi-path).
    Ecmp { seed: u64 },
    /// Every flow spread evenly over all spines (adaptive routing / packet spraying).
    Spray,
}

/// The phases of one gradient all-reduce across all GPUs.
pub(super) fn all_reduce(topo: &Topology, s: &Scenario, f: &Fixes) -> Plan {
    let (r, g) = (s.racks, s.gpus_per_rack);
    let n = r * g;
    let m = s.gradient_bytes();
    let routing = Routing::Ecmp { seed: s.ecmp_seed };
    let _ = f;

    if r == 1 {
        let bytes = 2.0 * (g as f64 - 1.0) / g as f64 * m;
        let steps = 2 * (g - 1);
        let phase = ring_in_racks(topo, "All-reduce inside the rack (NVLink)", bytes, steps);
        return Plan { phases: vec![phase], compression_skipped_for_sharp: false };
    }

    // A ring that ignores racks: ranks were handed out round-robin across racks,
    // so every hop goes from one rack to the next.
    let order: Vec<Gpu> = (0..n).map(|k| (k % r, k / r)).collect();
    let bytes = 2.0 * (n as f64 - 1.0) / n as f64 * m;
    let mut loads = Loads::new(topo.links.len());
    for (k, &src) in order.iter().enumerate() {
        let dst = order[(k + 1) % n];
        transfer(topo, &mut loads, src, dst, bytes, routing);
    }
    let latency = 2.0 * (n as f64 - 1.0) * NETWORK_STEP_LATENCY_S;
    let phase = Phase::finish("Ring all-reduce across all GPUs", PhaseKind::Network, loads, latency, topo);
    Plan { phases: vec![phase], compression_skipped_for_sharp: false }
}

/// Every rack runs a ring over its own NVLink; each GPU sends `bytes` to its neighbour.
fn ring_in_racks(topo: &Topology, name: &str, bytes: f64, steps: usize) -> Phase {
    let g = topo.gpus_per_rack;
    let mut loads = Loads::new(topo.links.len());
    if g > 1 {
        for rack in 0..topo.racks {
            for slot in 0..g {
                transfer(topo, &mut loads, (rack, slot), (rack, (slot + 1) % g), bytes, Routing::Spray);
            }
        }
    }
    Phase::finish(name, PhaseKind::InRack, loads, steps as f64 * NVLINK_STEP_LATENCY_S, topo)
}

/// Route one GPU-to-GPU transfer and add its bytes to every link on the way.
fn transfer(topo: &Topology, loads: &mut Loads, src: Gpu, dst: Gpu, bytes: f64, routing: Routing) {
    if src == dst || bytes <= 0.0 {
        return;
    }
    if src.0 == dst.0 {
        loads.add(topo.nvlink(src.0, src.1), Dir::Up, bytes);
        loads.add(topo.nvlink(dst.0, dst.1), Dir::Down, bytes);
        return;
    }
    loads.add(topo.nic(src.0, src.1), Dir::Up, bytes);
    let (from, to) = (topo.leaf_of(src.0, src.1), topo.leaf_of(dst.0, dst.1));
    if from != to {
        match routing {
            Routing::Ecmp { seed } => {
                let spine = (flow_hash(seed, src, dst) % topo.spines as u64) as usize;
                loads.add(topo.uplink(from, spine), Dir::Up, bytes);
                loads.add(topo.uplink(to, spine), Dir::Down, bytes);
            }
            Routing::Spray => {
                let share = bytes / topo.spines as f64;
                for spine in 0..topo.spines {
                    loads.add(topo.uplink(from, spine), Dir::Up, share);
                    loads.add(topo.uplink(to, spine), Dir::Down, share);
                }
            }
        }
    }
    loads.add(topo.nic(dst.0, dst.1), Dir::Down, bytes);
}

/// A stand-in for a switch's ECMP hash over the flow's addresses (SplitMix64 mixing).
fn flow_hash(seed: u64, src: Gpu, dst: Gpu) -> u64 {
    let key = [src.0, src.1, dst.0, dst.1]
        .iter()
        .fold(seed ^ 0x9E37_79B9_7F4A_7C15, |acc, &v| (acc ^ v as u64).wrapping_mul(0x100_0000_01B3));
    let mut z = key.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}
