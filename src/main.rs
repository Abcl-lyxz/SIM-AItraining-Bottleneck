fn main() {
    let r = rack_net_lab::model::simulate(&Default::default(), &Default::default());
    println!("step {:.3} s", r.step_s);
}
