//! The physical cluster: GPUs, NVLink inside each rack, NICs to leaf switches,
//! and uplinks from leaf switches to spine switches.

use super::{Fixes, Scenario};

/// A box in the cluster drawing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NodeId {
    Gpu { rack: usize, slot: usize },
    /// The NVLink switch that joins the GPUs of one rack.
    NvSwitch { rack: usize },
    /// A leaf switch: the rack's top-of-rack switch, or a rail switch.
    Leaf(usize),
    Spine(usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LinkKind {
    /// GPU to the rack's NVLink switch.
    NvLink,
    /// GPU network card to its leaf switch.
    Nic,
    /// Leaf switch to a spine switch.
    Uplink,
}

/// Direction along a link. `Up` goes from `lower` towards `upper` (towards the spine).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Dir {
    Up,
    Down,
}

impl Dir {
    pub const BOTH: [Dir; 2] = [Dir::Up, Dir::Down];

    pub fn index(self) -> usize {
        match self {
            Dir::Up => 0,
            Dir::Down => 1,
        }
    }
}

/// A full-duplex cable: `capacity` bytes per second in each direction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Link {
    pub lower: NodeId,
    pub upper: NodeId,
    pub kind: LinkKind,
    pub capacity: f64,
}

/// The cluster's links, laid out in a fixed order:
/// all NVLinks, then all NICs (both indexed by rack and slot), then uplinks
/// (indexed by leaf and spine).
#[derive(Clone, Debug, PartialEq)]
pub struct Topology {
    pub racks: usize,
    pub gpus_per_rack: usize,
    pub rail_optimized: bool,
    pub leaves: usize,
    pub spines: usize,
    /// The oversubscription actually built (1.0 when the non-blocking fix is on).
    pub oversubscription: f64,
    pub links: Vec<Link>,
}

/// Most spine switches drawn and modelled; above this each uplink gets faster instead.
pub const MAX_SPINES: usize = 8;

impl Topology {
    pub fn build(s: &Scenario, fixes: &Fixes) -> Self {
        let (r, g) = (s.racks, s.gpus_per_rack);
        let rail = fixes.rail_optimized;
        let oversubscription = if fixes.non_blocking { 1.0 } else { s.oversubscription };
        let leaves = if rail { g } else { r };
        let gpus_on_leaf = if rail { r } else { g };
        let spines = if leaves > 1 {
            ((gpus_on_leaf as f64 / oversubscription).round() as usize).clamp(1, MAX_SPINES)
        } else {
            0
        };
        let nic = s.nic_bytes_per_s();
        let uplink_capacity = if spines > 0 {
            gpus_on_leaf as f64 * nic / oversubscription / spines as f64
        } else {
            0.0
        };

        let mut links = Vec::with_capacity(2 * r * g + leaves * spines);
        for rack in 0..r {
            for slot in 0..g {
                links.push(Link {
                    lower: NodeId::Gpu { rack, slot },
                    upper: NodeId::NvSwitch { rack },
                    kind: LinkKind::NvLink,
                    capacity: s.nvlink_gbytes * 1e9,
                });
            }
        }
        for rack in 0..r {
            for slot in 0..g {
                let leaf = if rail { slot } else { rack };
                links.push(Link {
                    lower: NodeId::Gpu { rack, slot },
                    upper: NodeId::Leaf(leaf),
                    kind: LinkKind::Nic,
                    capacity: nic,
                });
            }
        }
        for leaf in 0..leaves {
            for spine in 0..spines {
                links.push(Link {
                    lower: NodeId::Leaf(leaf),
                    upper: NodeId::Spine(spine),
                    kind: LinkKind::Uplink,
                    capacity: uplink_capacity,
                });
            }
        }

        Self { racks: r, gpus_per_rack: g, rail_optimized: rail, leaves, spines, oversubscription, links }
    }

    pub fn gpus(&self) -> usize {
        self.racks * self.gpus_per_rack
    }

    /// The leaf switch a GPU's NIC plugs into.
    pub fn leaf_of(&self, rack: usize, slot: usize) -> usize {
        if self.rail_optimized { slot } else { rack }
    }

    pub fn gpus_on_leaf(&self) -> usize {
        if self.rail_optimized { self.racks } else { self.gpus_per_rack }
    }

    pub fn nvlink(&self, rack: usize, slot: usize) -> usize {
        rack * self.gpus_per_rack + slot
    }

    pub fn nic(&self, rack: usize, slot: usize) -> usize {
        self.gpus() + rack * self.gpus_per_rack + slot
    }

    pub fn uplink(&self, leaf: usize, spine: usize) -> usize {
        2 * self.gpus() + leaf * self.spines + spine
    }

    /// Total bandwidth from one leaf switch up to the spine, bytes per second.
    pub fn leaf_uplink_capacity(&self) -> f64 {
        self.links
            .iter()
            .find(|l| l.kind == LinkKind::Uplink)
            .map_or(0.0, |l| l.capacity * self.spines as f64)
    }

    pub fn node_name(&self, node: NodeId) -> String {
        match node {
            NodeId::Gpu { rack, slot } => format!("GPU {slot} in rack {rack}"),
            NodeId::NvSwitch { rack } => format!("NVLink switch of rack {rack}"),
            NodeId::Leaf(leaf) => self.leaf_name(leaf),
            NodeId::Spine(spine) => format!("Spine {spine}"),
        }
    }

    /// "Rack 1 switch" (top-of-rack) or "Rail 3 switch".
    pub fn leaf_name(&self, leaf: usize) -> String {
        if self.rail_optimized {
            format!("Rail {leaf} switch")
        } else {
            format!("Rack {leaf} switch")
        }
    }

    /// A plain-English name for one direction of a link, e.g. "Rack 0 switch to Spine 1".
    pub fn link_name(&self, link: usize, dir: Dir) -> String {
        let l = &self.links[link];
        let (from, to) = match dir {
            Dir::Up => (l.lower, l.upper),
            Dir::Down => (l.upper, l.lower),
        };
        match l.kind {
            LinkKind::NvLink => match dir {
                Dir::Up => format!("NVLink out of {}", self.node_name(from)),
                Dir::Down => format!("NVLink into {}", self.node_name(to)),
            },
            LinkKind::Nic => match dir {
                Dir::Up => format!("NIC of {} to {}", self.node_name(from), self.node_name(to)),
                Dir::Down => format!("{} to NIC of {}", self.node_name(from), self.node_name(to)),
            },
            LinkKind::Uplink => format!("{} to {}", self.node_name(from), self.node_name(to)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn link_indices_point_at_the_right_cables() {
        let s = Scenario { racks: 3, gpus_per_rack: 4, ..Scenario::default() };
        let t = Topology::build(&s, &Fixes::default());
        assert_eq!(t.links[t.nvlink(2, 1)].lower, NodeId::Gpu { rack: 2, slot: 1 });
        assert_eq!(t.links[t.nic(1, 3)].lower, NodeId::Gpu { rack: 1, slot: 3 });
        assert_eq!(t.links[t.nic(1, 3)].upper, NodeId::Leaf(1));
        assert_eq!(t.links[t.uplink(2, 0)].lower, NodeId::Leaf(2));
        assert_eq!(t.links.len(), 2 * 12 + t.leaves * t.spines);
    }

    #[test]
    fn uplink_capacity_follows_oversubscription() {
        let s = Scenario::default(); // 8 GPUs x 400 Gb/s, 4:1
        let t = Topology::build(&s, &Fixes::default());
        assert_eq!(t.spines, 2);
        let expected = 8.0 * 50e9 / 4.0;
        assert!((t.leaf_uplink_capacity() - expected).abs() < 1.0);
    }

    #[test]
    fn single_rack_has_no_spine() {
        let s = Scenario { racks: 1, ..Scenario::default() };
        let t = Topology::build(&s, &Fixes::default());
        assert_eq!(t.spines, 0);
        assert!(t.links.iter().all(|l| l.kind != LinkKind::Uplink));
    }
}
