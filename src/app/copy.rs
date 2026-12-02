//! Every sentence the app shows, and the number formats it uses.

use crate::model::{Dir, Fix, LinkKind, PhaseKind, StepReport};

pub const APP_TITLE: &str = "Rack Network Bottleneck Lab";
pub const INTRO: &str = "In data-parallel training every GPU learns from its own batch, then all GPUs \
add up their gradients before the next step can start. That sync crosses the network between racks, \
and that is where GPUs end up waiting.";
pub const BASELINE_NOTE: &str = "Baseline: all fixes off. Ranks were placed round-robin across racks, \
so a plain ring all-reduce sends every hop from one rack to the next.";

pub struct FixText {
    pub title: &'static str,
    pub short: &'static str,
    pub summary: &'static str,
    pub how: &'static str,
}

pub fn fix_text(fix: Fix) -> FixText {
    match fix {
        Fix::Hierarchical => FixText {
            title: "Topology-aware all-reduce",
            short: "Topology-aware",
            summary: "Add up gradients inside each rack over NVLink first, so only a slice per GPU crosses racks.",
            how: "Three phases instead of one ring. 1) Inside each rack the GPUs reduce-scatter over NVLink: \
GPU k ends up holding the rack's sum for slice k. 2) GPU k of every rack all-reduces slice k with the \
other racks. 3) Inside each rack the GPUs all-gather the finished slices. NCCL does this automatically \
when it can see the topology.",
        },
        Fix::Overlap => FixText {
            title: "Overlap sync with backward",
            short: "Overlap",
            summary: "Start sending gradients while the backward pass is still computing the rest.",
            how: "Gradients are grouped into buckets (8 here). As soon as a bucket is ready it is synced, \
while backward keeps computing. PyTorch DDP and FSDP work this way. It hides network time, but never \
more than the backward pass lasts.",
        },
        Fix::Compression => FixText {
            title: "Gradient compression",
            short: "Compression",
            summary: "Send smaller gradients over the network: 8-bit (2× smaller) or 4-bit (4× smaller).",
            how: "Gradients are quantized before they go on the network and decoded after. Encoding costs \
about 4% extra GPU time here, and in real training too much compression can slow down learning. \
NVLink traffic inside a rack is left uncompressed.",
        },
        Fix::NonBlocking => FixText {
            title: "Non-blocking fabric (1:1)",
            short: "Non-blocking",
            summary: "Buy enough spine switches and uplinks that each rack can send as fast as its GPUs.",
            how: "With 4:1 oversubscription, the GPU NICs of a rack share a quarter of their bandwidth \
to the spine. A 1:1 fat-tree removes that sharing, at the cost of more switches and optics. With ECMP \
hashing, flows can still pile up on one uplink.",
        },
        Fix::AdaptiveRouting => FixText {
            title: "Adaptive routing",
            short: "Adaptive routing",
            summary: "Spread every flow over all spine paths instead of hashing it onto one.",
            how: "Plain ECMP picks one spine per flow by hashing its addresses. A few large flows often land \
on the same uplink while another sits idle. Adaptive routing and packet spraying (InfiniBand adaptive \
routing, NVIDIA Spectrum-X) balance the load across all paths.",
        },
        Fix::Sharp => FixText {
            title: "In-network reduction (SHARP)",
            short: "SHARP",
            summary: "Let the switches add up the gradients, so each GPU sends its data once instead of almost twice.",
            how: "In a ring all-reduce each GPU sends about 2× the gradient size. With SHARP each GPU sends \
its gradients to the switch once and receives the sum once. Each leaf switch forwards one combined \
stream to the spine. It needs switches that support it, such as InfiniBand with SHARP. \
Switches add full-precision numbers, so compressed gradients are not used for this step.",
        },
        Fix::RailOptimized => FixText {
            title: "Rail-optimized wiring",
            short: "Rail-optimized",
            summary: "Wire GPU k of every rack to the same rail switch, so same-slot traffic skips the spine.",
            how: "Instead of one switch per rack, there is one switch per GPU slot: GPU 0 of every rack \
plugs into rail switch 0, GPU 1 into rail switch 1, and so on. Traffic between GPUs in the same slot \
takes one switch hop and never reaches the spine. Large NVIDIA DGX SuperPOD clusters are wired this way.",
        },
    }
}

pub struct MetricText {
    pub label: &'static str,
    pub caption: &'static str,
    pub detail: &'static str,
}

pub const STEP_TIME: MetricText = MetricText {
    label: "Step time",
    caption: "one training step",
    detail: "Forward and backward compute, plus the part of the gradient sync the GPUs have to wait for.",
};
pub const GPU_BUSY: MetricText = MetricText {
    label: "GPU busy",
    caption: "share of the step spent computing",
    detail: "The rest of the step, GPUs sit idle waiting for the network to finish the gradient sync.",
};
pub const USEFUL_GPUS: MetricText = MetricText {
    label: "Useful GPUs",
    caption: "GPUs' worth of real work",
    detail: "Number of GPUs times GPU busy. You pay for all of them; this is how many you actually get.",
};
pub const SPINE_TRAFFIC: MetricText = MetricText {
    label: "Spine traffic",
    caption: "data sent up to the spine per step",
    detail: "Bytes the leaf switches send up to the spine switches each step. The spine is the shared, \
oversubscribed part of the network between racks.",
};

/// A short name for a sync phase, for the timeline.
pub fn phase_short(kind: PhaseKind, name: &str) -> &'static str {
    match kind {
        PhaseKind::InRack if name.starts_with("Reduce") => "in-rack sum",
        PhaseKind::InRack if name.starts_with("All-gather") => "in-rack share",
        PhaseKind::InRack => "in-rack sync",
        PhaseKind::Network => "network sync",
        PhaseKind::InNetwork => "switches sum",
    }
}

/// One or two sentences on what limits the current setup.
pub fn why(r: &StepReport) -> String {
    let Some(b) = r.bottleneck else {
        return "Nothing moves over the network in this setup.".to_owned();
    };
    let topo = &r.topology;
    let s = &r.scenario;
    let phase = &r.phases[b.phase];
    let mut text = String::new();
    if r.gpu_busy >= 0.9 {
        text.push_str(&format!(
            "GPUs compute {} of the time, so the network is barely in the way. ",
            percent(r.gpu_busy)
        ));
    }
    match topo.links[b.link].kind {
        LinkKind::Uplink => {
            let place = if topo.rail_optimized { "rail switch" } else { "rack" };
            let way = if b.dir == Dir::Up { "leave" } else { "enter" };
            text.push_str(&format!(
                "The uplinks between a {place} and the spine set the pace. {} GPUs × {} want to {way} each \
{place}, but it has only {} of uplink ({}:1 oversubscription).",
                topo.gpus_on_leaf(),
                gbps(s.nic_gbps),
                gbps(topo.leaf_uplink_capacity() * 8.0 / 1e9),
                ratio(topo.oversubscription),
            ));
            if !r.fixes.adaptive_routing && topo.spines > 1 {
                let leaf_uplinks: Vec<u32> = (0..topo.spines)
                    .map(|spine| phase.loads.flows[topo.uplink(leaf_of(topo, b.link), spine)][b.dir.index()])
                    .collect();
                let (lo, hi) = (leaf_uplinks.iter().min(), leaf_uplinks.iter().max());
                if let (Some(&lo), Some(&hi)) = (lo, hi)
                    && hi > lo
                {
                    text.push_str(&format!(
                        " ECMP hashing also stacked {hi} flows on one uplink and {lo} on another."
                    ));
                }
            }
        }
        LinkKind::Nic => text.push_str(&format!(
            "Each GPU's {} network card is the limit now: the switches keep up. To go faster, send fewer \
bytes (compression, SHARP) or hide the sync behind compute (overlap).",
            gbps(s.nic_gbps)
        )),
        LinkKind::NvLink => text.push_str(
            "NVLink inside the rack is the slowest part of the sync now; the network between racks is \
not the problem.",
        ),
    }
    if r.compression_skipped_for_sharp {
        text.push_str(" Compression is skipped for the SHARP step: switches add full-precision numbers.");
    }
    text
}

fn leaf_of(topo: &crate::model::Topology, uplink: usize) -> usize {
    match topo.links[uplink].lower {
        crate::model::NodeId::Leaf(l) => l,
        _ => 0,
    }
}

pub fn duration(seconds: f64) -> String {
    if seconds >= 1.0 {
        format!("{seconds:.2} s")
    } else if seconds >= 0.01 {
        format!("{:.0} ms", seconds * 1e3)
    } else {
        format!("{:.1} ms", seconds * 1e3)
    }
}

pub fn bytes(b: f64) -> String {
    if b >= 1e12 {
        format!("{:.1} TB", b / 1e12)
    } else if b >= 1e9 {
        format!("{:.0} GB", b / 1e9)
    } else if b >= 1e6 {
        format!("{:.0} MB", b / 1e6)
    } else if b > 0.0 {
        format!("{:.0} kB", b / 1e3)
    } else {
        "0 GB".to_owned()
    }
}

pub fn gbps(g: f64) -> String {
    if g >= 1000.0 {
        format!("{:.1} Tb/s", g / 1000.0)
    } else {
        format!("{g:.0} Gb/s")
    }
}

pub fn percent(share: f64) -> String {
    format!("{:.0}%", share * 100.0)
}

pub fn ratio(r: f64) -> String {
    if r.fract().abs() < 1e-9 { format!("{r:.0}") } else { format!("{r:.1}") }
}

/// "3.2× faster", "same", or "1.4× slower".
pub fn speedup(baseline_s: f64, now_s: f64) -> String {
    let x = baseline_s / now_s;
    if (x - 1.0).abs() < 0.005 {
        "same as baseline".to_owned()
    } else if x > 1.0 {
        format!("{x:.1}× faster")
    } else {
        format!("{:.1}× slower", 1.0 / x)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Fixes, Scenario, simulate};

    #[test]
    fn formats_read_naturally() {
        assert_eq!(duration(3.0252), "3.03 s");
        assert_eq!(duration(0.4272), "427 ms");
        assert_eq!(duration(0.0035), "3.5 ms");
        assert_eq!(bytes(420e9), "420 GB");
        assert_eq!(bytes(0.0), "0 GB");
        assert_eq!(gbps(800.0), "800 Gb/s");
        assert_eq!(gbps(3200.0), "3.2 Tb/s");
        assert_eq!(speedup(3.0, 1.0), "3.0× faster");
        assert_eq!(speedup(1.0, 1.0), "same as baseline");
    }

    #[test]
    fn baseline_explanation_names_oversubscription_and_ecmp() {
        let r = simulate(&Scenario::default(), &Fixes::default());
        let text = why(&r);
        assert!(text.contains("4:1 oversubscription"), "{text}");
        assert!(text.contains("8 GPUs × 400 Gb/s"), "{text}");
        assert!(text.contains("ECMP hashing also stacked 5 flows"), "{text}");
    }

    #[test]
    fn nic_bound_explanation_points_at_fewer_bytes() {
        let mut f = Fixes::only(Fix::NonBlocking);
        f.adaptive_routing = true;
        let text = why(&simulate(&Scenario::default(), &f));
        assert!(text.contains("network card is the limit"), "{text}");
    }

    #[test]
    fn every_fix_has_all_its_text() {
        for fix in Fix::ALL {
            let t = fix_text(fix);
            assert!(!t.title.is_empty() && !t.short.is_empty() && t.summary.len() > 20 && t.how.len() > 80);
        }
    }
}
