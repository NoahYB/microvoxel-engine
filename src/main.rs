//! Procedural Breton-village scene.
//!
//! Rust builds all of the geometry and paints every vertex with colours sampled
//! from the reference painting, writes it to `out/scene.json`, then runs Blender
//! headless (`blender -b -P blender/render_scene.py`) to light and render it.
//!
//! Usage: cargo run --release [-- --no-render] [--seed N] [--samples N] [--gpu]

use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;
use std::process::Command;


use village::*;

// ---------------------------------------------------------------------------
// JSON
// ---------------------------------------------------------------------------

fn jvec(s: &mut String, v: [f32; 3]) {
    let _ = write!(s, "[{:.5},{:.5},{:.5}]", v[0], v[1], v[2]);
}

fn emit_json(objs: &[Obj], cfg: &str) -> String {
    let mut s = String::with_capacity(16 << 20);
    s.push_str("{");
    s.push_str(cfg);
    s.push_str(",\"objects\":[");
    for (k, o) in objs.iter().enumerate() {
        if k > 0 {
            s.push(',');
        }
        let _ = write!(s, "{{\"name\":\"{}\",\"camera_visible\":{},\"verts\":[", o.name, o.camera_visible);
        for (i, v) in o.verts.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            let _ = write!(s, "{:.3},{:.3},{:.3}", v[0], v[1], v[2]);
        }
        s.push_str("],\"cols\":[");
        for (i, c) in o.cols.iter().enumerate() {
            let l = srgb_to_linear(*c);
            if i > 0 {
                s.push(',');
            }
            let _ = write!(s, "{:.4},{:.4},{:.4}", l[0], l[1], l[2]);
        }
        s.push_str("],\"faces\":[");
        for (i, f) in o.faces.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            s.push('[');
            for (j, idx) in f.iter().enumerate() {
                if j > 0 {
                    s.push(',');
                }
                let _ = write!(s, "{idx}");
            }
            s.push(']');
        }
        s.push_str("]}");
    }
    s.push_str("]}");
    s
}

// ---------------------------------------------------------------------------

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let flag = |name: &str| args.iter().position(|a| a == name);
    let seed: u64 = flag("--seed").and_then(|i| args.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(7);
    let samples: u32 = flag("--samples").and_then(|i| args.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(96);
    let render = flag("--no-render").is_none();
    let gpu = flag("--gpu").is_some();

    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let out_dir = root.join("out");
    fs::create_dir_all(&out_dir).expect("create out/");

    let rng = Rng::new(seed);
    let cam = [3.0f32, -42.0, 1.6];
    let target = [4.0f32, 8.0, 2.6];

    let mut objs = vec![build_ground(cam)];

    objs.extend(village_objects(&rng));
    let tree_pal = TREE_PAL;

    let (grass, flowers) = build_foreground(&rng, cam);
    objs.push(grass);
    objs.push(flowers);

    // invisible clump off to the front-right whose shadow darkens the corner, as in the painting
    let mut casters = Obj::new("shadow_casters");
    casters.camera_visible = false;
    for i in 0..4 {
        let c = [cam[0] + rng.range(7.0, 10.0), cam[1] + rng.range(2.0, 4.5), rng.range(2.5, 4.0)];
        add_blob(&mut casters, &rng, c, rng.range(1.3, 2.0), [1.0, 1.0, 1.0], &tree_pal, 400 + i);
    }
    objs.push(casters);

    let lin = |h: u32| srgb_to_linear(hex(h));
    let mut cfg = String::new();
    cfg.push_str("\"camera\":{\"loc\":");
    jvec(&mut cfg, cam);
    cfg.push_str(",\"target\":");
    jvec(&mut cfg, target);
    cfg.push_str(",\"lens\":30},\"sun\":{\"dir\":");
    jvec(&mut cfg, [-0.62, 0.55, -0.56]);
    let _ = write!(cfg, ",\"strength\":3.2,\"angle\":1.5,\"color\":");
    jvec(&mut cfg, srgb_to_linear(hex(0xfff0d8)));
    cfg.push_str("},\"sky\":{\"top\":");
    jvec(&mut cfg, lin(pal::SKY_TOP));
    cfg.push_str(",\"mid\":");
    jvec(&mut cfg, lin(pal::SKY_MID));
    cfg.push_str(",\"horizon\":");
    jvec(&mut cfg, lin(pal::SKY_HORIZON));
    cfg.push_str(",\"cloud\":");
    jvec(&mut cfg, lin(pal::CLOUD));
    cfg.push_str(",\"cloud_shade\":");
    jvec(&mut cfg, lin(pal::CLOUD_SHADE));
    let _ = write!(cfg, ",\"light_strength\":0.55,\"seed\":{}}}", seed % 1000);
    let out_png = out_dir.join("village.png");
    let _ = write!(
        cfg,
        ",\"render\":{{\"w\":1540,\"h\":1050,\"samples\":{samples},\"gpu\":{gpu},\"out\":\"{}\"}}",
        out_png.display()
    );

    let json = emit_json(&objs, &cfg);
    let json_path = out_dir.join("scene.json");
    fs::write(&json_path, &json).expect("write scene.json");
    let tris: usize = objs.iter().map(|o| o.faces.len()).sum();
    eprintln!("wrote {} ({:.1} MB, {} faces)", json_path.display(), json.len() as f64 / 1e6, tris);

    if !render {
        return;
    }
    let blender = std::env::var("BLENDER").unwrap_or_else(|_| "blender".into());
    let status = Command::new(blender)
        .args(["-b", "--factory-startup", "-P"])
        .arg(root.join("blender/render_scene.py"))
        .arg("--")
        .arg(&json_path)
        .status()
        .expect("failed to launch blender (set BLENDER=/path/to/blender)");
    if !status.success() {
        eprintln!("blender exited with {status}");
        std::process::exit(1);
    }
    eprintln!("rendered {}", out_png.display());
}
