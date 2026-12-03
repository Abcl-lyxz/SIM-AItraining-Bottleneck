# Rack Network Bottleneck Lab

A simulator, written in Rust with egui, of why GPUs sit idle in
data-parallel AI training when gradients have to cross the network between
racks, and of seven ways to fix it.

## Try it in your browser

**[abcl-lyxz.github.io/SIM-AItraining-Bottleneck](https://abcl-lyxz.github.io/SIM-AItraining-Bottleneck/)**:
the same app compiled to WebAssembly, nothing to install. It needs a desktop or
laptop browser with WebGL 2 or WebGPU, in a window at least about 950 pixels wide.

## Download

Ready-to-run builds for Linux and Windows (x86_64) are on the
[Releases page](https://github.com/Abcl-lyxz/SIM-AItraining-Bottleneck/releases/latest).

- **Linux:** extract the `.tar.gz` and run `./rack_net_lab`. Needs a desktop
  session (Wayland or X11) with OpenGL.
- **Windows:** extract the `.zip` and run `rack_net_lab.exe`. The program is not
  code-signed, so SmartScreen may ask you to confirm ("More info", then
  "Run anyway").

## Build from source

With [Rust](https://rustup.rs) installed:

```sh
cargo run --release
```

The web version is built with [trunk](https://trunkrs.dev):

```sh
rustup target add wasm32-unknown-unknown
trunk serve --release     # then open http://127.0.0.1:8080
```

Every push to `main` rebuilds it and publishes it on GitHub Pages
(`.github/workflows/pages.yml`).

## What you see

- **Left:** the cluster (racks, GPUs per rack, NIC speed, uplink
  oversubscription, NVLink speed), the training job (model size, compute time
  per step), and the seven fixes. Each fix has a one-line summary and a
  "How it works" note.
- **Middle:** the cluster as it runs one training step in slow motion. GPUs are
  teal while computing and outlined in coral while waiting. Links are coloured
  by how busy they are right now, with dots flowing along the ones carrying
  data. The link that sets the pace is called out as the **Bottleneck**. Hover a
  link to see its speed, how busy it is and how many flows share it.
- **Bottom:** step time, GPU busy, useful GPUs and spine traffic, each against
  the baseline; the step timeline (click it to jump); a sentence on what limits
  your setup; and how much each fix helps on its own.

## The fixes

| Fix | What changes in the model |
|---|---|
| Topology-aware all-reduce | Reduce-scatter over NVLink in each rack, all-reduce one slice per GPU across racks, all-gather over NVLink. Only 1/G of the data crosses racks. |
| Overlap sync with backward | Gradients go out in 8 buckets while backward runs; the step ends when the last bucket is synced. |
| Gradient compression | Network bytes shrink 2× (8-bit) or 4× (4-bit); compute grows 4% for encoding. |
| Non-blocking fabric (1:1) | Leaf switches get as much uplink as their GPUs have NIC bandwidth, with more spine switches. |
| Adaptive routing | Every flow is spread over all spines instead of ECMP hashing it onto one. |
| In-network reduction (SHARP) | Each GPU sends its data to the switch once and gets the sum back once; each leaf sends one combined stream to the spine. |
| Rail-optimized wiring | GPU k of every rack plugs into rail switch k, so same-slot traffic never reaches the spine. |

## How the model works

One step = forward + backward compute, then the gradient all-reduce. The
all-reduce is a list of phases; each phase is a set of GPU-to-GPU transfers
routed over the topology. **A phase lasts as long as its busiest link needs to
move its bytes**, plus a small latency per algorithm step (2 µs on NVLink, 6 µs
over the network, 10 µs for a SHARP reduction).

Simplifications to keep in mind:

- Each rack is one NVLink domain, and every GPU has its own NIC to a leaf switch.
- The baseline is a topology-unaware ring: ranks placed round-robin across
  racks, so every ring hop crosses racks. NCCL normally avoids this when it can
  see the topology; that is what the first fix shows.
- Flow-level, not packet-level: no congestion control, queueing or packet loss.
  ECMP is a deterministic hash per flow; "Re-roll ECMP hash" draws another one.
- Gradients are BF16 (2 bytes per parameter). Compute time is a knob of its own
  and does not change with model size.
- Compression is not applied to the SHARP step, because switches add
  full-precision numbers.

## Code

- `src/main.rs`: opens the app in a desktop window, or in the browser page
  `index.html` when built for the web.
- `src/model/`: the simulation (topology, all-reduce phases, step timeline). No
  UI code.
- `src/app/`: the egui app: `controls.rs` (left panel), `network_view.rs`
  (cluster drawing), `step_view.rs` (bottom panel), `copy.rs` (all text),
  `theme.rs` (colours).
- `tests/model_behaviour.rs`: each fix moves its metric the way the real
  technique does.
- `tests/ui.rs`: the app driven through its widgets with egui_kittest.
- `examples/screenshots.rs`: renders the app offscreen to PNGs:
  `cargo run --example screenshots -- <folder>`.

## Checks

```sh
cargo build --release
cargo test
cargo clippy --all-targets -- -D warnings
```

Pushing a tag such as `v0.1.0` runs `.github/workflows/release.yml`, which tests
and builds on Linux and Windows and publishes the downloads as a GitHub release.

## Licence

Licensed under either of [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at
your option.

