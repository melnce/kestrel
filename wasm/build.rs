//! Walk `../cards/sets/**/*.json` and `../decks/**` recursively and emit one bundle
//! plus a git SHA (or `"dev"`) into `OUT_DIR`.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let cards_sets = manifest.join("../cards/sets");
    let decks = manifest.join("../decks");
    println!("cargo:rerun-if-changed={}", cards_sets.display());
    println!("cargo:rerun-if-changed={}", decks.display());
    println!(
        "cargo:rerun-if-changed={}",
        manifest.join("../.git/HEAD").display()
    );

    let mut map = serde_json::Map::new();
    walk_json(&cards_sets, &manifest.join(".."), &mut map);
    walk_json(&decks, &manifest.join(".."), &mut map);

    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let text = serde_json::to_string(&serde_json::Value::Object(map)).expect("bundle json");
    fs::write(out.join("bundle.json"), text).expect("write bundle");
    fs::write(out.join("version.txt"), git_sha(&manifest)).expect("write version");

    // Closed-deck prior. Kept out of `decks/` so it is not a selectable sandbox deck.
    let prior = manifest.join("../priors/closed-decks.json");
    println!("cargo:rerun-if-changed={}", prior.display());
    fs::copy(&prior, out.join("closed-decks.json")).expect("copy priors/closed-decks.json");

    // Optional sandbox value net. Drop `wasm/nets/strongest.json` and rebuild to
    // bake it into the wasm module. Absent or empty → `strongest` stays matrix-only.
    let net_path = manifest.join("nets/strongest.json");
    println!("cargo:rerun-if-changed={}", net_path.display());
    println!("cargo:rerun-if-changed={}", manifest.join("nets").display());
    println!("cargo:rustc-check-cfg=cfg(kestrel_bundled_net)");
    if net_path.is_file() {
        let bytes = fs::read(&net_path).expect("read wasm/nets/strongest.json");
        if !bytes.is_empty() {
            fs::write(out.join("strongest.json"), &bytes).expect("write strongest.json");
            println!("cargo:rustc-cfg=kestrel_bundled_net");
        }
    }

    // Optional sandbox policy net. Drop `wasm/nets/strongest_pnet.json` and rebuild
    // to bake it into the wasm module. Absent or empty → strongest has no pnet
    // (rank_anchors stays evaluator-ranked). Do not put `pnet=` in STRONGEST_OPTS.
    let pnet_path = manifest.join("nets/strongest_pnet.json");
    println!("cargo:rerun-if-changed={}", pnet_path.display());
    println!("cargo:rustc-check-cfg=cfg(kestrel_bundled_pnet)");
    if pnet_path.is_file() {
        let bytes = fs::read(&pnet_path).expect("read wasm/nets/strongest_pnet.json");
        if !bytes.is_empty() {
            fs::write(out.join("strongest_pnet.json"), &bytes).expect("write strongest_pnet.json");
            println!("cargo:rustc-cfg=kestrel_bundled_pnet");
        }
    }
}

fn git_sha(manifest: &Path) -> String {
    if let Ok(sha) = env::var("GITHUB_SHA") {
        let t = sha.trim();
        if !t.is_empty() {
            return t.to_string();
        }
    }
    if let Ok(out) = Command::new("git")
        .args(["rev-parse", "HEAD"])
        .current_dir(manifest)
        .output()
    {
        if out.status.success() {
            if let Ok(s) = String::from_utf8(out.stdout) {
                let t = s.trim();
                if !t.is_empty() {
                    return t.to_string();
                }
            }
        }
    }
    "dev".into()
}

fn walk_json(dir: &Path, repo_root: &Path, map: &mut serde_json::Map<String, serde_json::Value>) {
    if !dir.exists() {
        return;
    }
    let mut stack = vec![dir.to_path_buf()];
    while let Some(cur) = stack.pop() {
        let Ok(rd) = fs::read_dir(&cur) else { continue };
        let mut ents: Vec<PathBuf> = rd.filter_map(|e| e.ok().map(|e| e.path())).collect();
        ents.sort();
        for p in ents {
            if p.is_dir() {
                stack.push(p);
            } else if p.extension().and_then(|s| s.to_str()) == Some("json") {
                let Ok(text) = fs::read_to_string(&p) else {
                    continue;
                };
                let Ok(value) = serde_json::from_str::<serde_json::Value>(&text) else {
                    continue;
                };
                let rel = p
                    .strip_prefix(repo_root)
                    .map(|r| r.display().to_string())
                    .unwrap_or_else(|_| p.display().to_string());
                map.insert(rel.replace('\\', "/"), value);
            }
        }
    }
}
