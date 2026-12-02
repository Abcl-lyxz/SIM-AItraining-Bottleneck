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
    let routing = if f.adaptive_routing { Routing::Spray } else { Routing::Ecmp { seed: s.ecmp_seed } };
    // Compression shrinks what goes on the network; NVLink traffic stays as is.
    let shrink = if f.compression { f.compression_ratio.max(1.0) } else { 1.0 };

    if r == 1 {
        let bytes = ring_bytes(g, m);
        let phase = ring_in_racks(topo, "All-reduce inside the rack (NVLink)", bytes, 2 * (g - 1));
        return Plan { phases: vec![phase], compression_skipped_for_sharp: false };
    }

    let everyone: Vec<Gpu> = (0..n).map(|k| (k % r, k / r)).collect();
    match (f.hierarchical, f.sharp) {
        (false, false) => {
            // A ring that ignores racks: ranks were handed out round-robin across
            // racks, so every hop goes from one rack to the next.
            let mut loads = Loads::new(topo.links.len());
            add_ring(topo, &mut loads, &everyone, ring_bytes(n, m) / shrink, routing);
            let latency = 2.0 * (n as f64 - 1.0) * NETWORK_STEP_LATENCY_S;
            let phase = Phase::finish("Ring all-reduce across all GPUs", PhaseKind::Network, loads, latency, topo);
            Plan { phases: vec![phase], compression_skipped_for_sharp: false }
        }
        (false, true) => {
            let phase = sharp(topo, "Switches add up all gradients (SHARP)", &[everyone], m);
            Plan { phases: vec![phase], compression_skipped_for_sharp: f.compression }
        }
        (true, sharp_on) => {
            // 1) reduce-scatter in each rack: GPU in slot k ends up owning slice k.
            // 2) GPUs in the same slot of every rack all-reduce their slice.
            // 3) all-gather in each rack.
            let in_rack = (g as f64 - 1.0) / g as f64 * m;
            let slice = m / g as f64;
            let first = ring_in_racks(topo, "Reduce-scatter inside each rack (NVLink)", in_rack, g - 1);
            let last = ring_in_racks(topo, "All-gather inside each rack (NVLink)", in_rack, g - 1);
            let same_slot: Vec<Vec<Gpu>> = (0..g).map(|slot| (0..r).map(|rack| (rack, slot)).collect()).collect();
            let middle = if sharp_on {
                sharp(topo, "Switches add up each slice across racks (SHARP)", &same_slot, slice)
            } else {
                let mut loads = Loads::new(topo.links.len());
                for ring in &same_slot {
                    add_ring(topo, &mut loads, ring, ring_bytes(r, slice) / shrink, routing);
                }
                let latency = 2.0 * (r as f64 - 1.0) * NETWORK_STEP_LATENCY_S;
                Phase::finish("All-reduce each slice across racks", PhaseKind::Network, loads, latency, topo)
            };
            Plan {
                phases: vec![first, middle, last],
                compression_skipped_for_sharp: sharp_on && f.compression,
            }
        }
    }
}

/// Bytes each member of a ring all-reduce over `members` GPUs sends: 2(N-1)/N of the data.
fn ring_bytes(members: usize, data: f64) -> f64 {
    2.0 * (members as f64 - 1.0) / members as f64 * data
}

/// Each GPU in `ring` sends `bytes` to the next one, the last back to the first.
fn add_ring(topo: &Topology, loads: &mut Loads, ring: &[Gpu], bytes: f64, routing: Routing) {
    for (k, &src) in ring.iter().enumerate() {
        transfer(topo, loads, src, ring[(k + 1) % ring.len()], bytes, routing);
    }
}

/// In-network reduction: every member sends `data` to its leaf switch once and
/// gets the sum back once. A leaf adds up its own members, so for a group that
/// spans several leaves it sends one combined stream up (spread over all
/// spines) and receives one back. A group inside one leaf never reaches the spine.
fn sharp(topo: &Topology, name: &str, groups: &[Vec<Gpu>], data: f64) -> Phase {
    let mut loads = Loads::new(topo.links.len());
    for group in groups {
        let mut leaves: Vec<usize> = group.iter().map(|&(rack, slot)| topo.leaf_of(rack, slot)).collect();
        leaves.sort_unstable();
        leaves.dedup();
        for &(rack, slot) in group {
            loads.add(topo.nic(rack, slot), Dir::Up, data);
            loads.add(topo.nic(rack, slot), Dir::Down, data);
        }
        if leaves.len() > 1 {
            let share = data / topo.spines as f64;
            for &leaf in &leaves {
                for spine in 0..topo.spines {
                    loads.add(topo.uplink(leaf, spine), Dir::Up, share);
                    loads.add(topo.uplink(leaf, spine), Dir::Down, share);
                }
            }
        }
    }
    Phase::finish(name, PhaseKind::InNetwork, loads, SHARP_LATENCY_S, topo)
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
