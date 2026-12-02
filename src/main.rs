use rack_net_lab::model::*;
fn main() {
    let s = Scenario::default();
    let show = |name: &str, f: Fixes| {
        let r = simulate(&s, &f);
        let b = r.bottleneck.unwrap();
        println!("{name:<16} step {:>7.1} ms  comm {:>7.1} ms  busy {:>5.1}%  eff {:>5.1}/16  spine {:>6.1} GB  bn: {} ({:.0}%)",
            r.step_s*1e3, r.comm_s*1e3, r.gpu_busy*100.0, r.effective_gpus, r.spine_bytes/1e9, r.topology.link_name(b.link,b.dir), b.busy_share*100.0);
    };
    show("baseline", Fixes::default());
    for f in Fix::ALL { show(&format!("{f:?}"), Fixes::only(f)); }
    show("all", Fixes::all());
}
