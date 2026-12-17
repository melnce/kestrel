"""Local-only debug instrumentation for the hang hunt (never committed)."""
from pathlib import Path

g = Path(r"C:\projects\kestrel-hunt\engine\src\game.rs")
s = g.read_text(encoding="utf-8")
if "pub mod kdbg" not in s:
    s += '''

/// HUNT-ONLY debug ring buffer (local instrumentation, not for commit).
pub mod kdbg {
    use std::collections::VecDeque;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::Mutex;
    pub static BUF: Mutex<VecDeque<String>> = Mutex::new(VecDeque::new());
    pub static ROUND_APPLIES: AtomicU64 = AtomicU64::new(0);
    pub static TOTAL: AtomicU64 = AtomicU64::new(0);
    pub fn push(mut s: String) {
        if s.len() > 400 {
            let mut cut = 400;
            while !s.is_char_boundary(cut) { cut -= 1; }
            s.truncate(cut);
        }
        TOTAL.fetch_add(1, Ordering::Relaxed);
        let mut b = BUF.lock().unwrap();
        if b.len() >= 300 { b.pop_front(); }
        b.push_back(s);
    }
    pub fn dump(why: &str) {
        eprintln!("KDBG DUMP ({why}); total lines {}", TOTAL.load(Ordering::Relaxed));
        if let Ok(b) = BUF.lock() { for l in b.iter() { eprintln!("{l}"); } }
    }
}
'''
    old = "fn apply(db: &CardDb, st: &mut State, e: &Effect, ctx: &mut Ctx) {\n    let p = ctx.player;\n"
    assert s.count(old) == 1
    s = s.replace(old, old + '''    kdbg::push(format!("r{} p{} card={} depth={} {:?}", st.round, p, db.card(ctx.card).id, ctx.depth, e));
    if kdbg::ROUND_APPLIES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) > 2_000_000 {
        kdbg::dump("over 2M effect applications in one resolve_round");
        std::process::exit(3);
    }
''')
    old = "    assert_eq!(st.phase, Phase::Plan);\n    let mut accepted = [0usize; 2];\n"
    assert s.count(old) == 1
    s = s.replace(old, '''    kdbg::ROUND_APPLIES.store(0, std::sync::atomic::Ordering::Relaxed);
    kdbg::push(format!("ROUND r{} plans {:?}", st.round, plans));
''' + old)
    old = "    mark_ability_fired(st, ctx, first_only, once_per_round, loc_global);\n    run(db, st, effects, ctx);\n"
    assert s.count(old) == 1
    s = s.replace(old, '''    kdbg::push(format!("TRIGGER r{} p{} card={} depth={} n_effects={}", st.round, ctx.player, db.card(ctx.card).id, ctx.depth, effects.len()));
''' + old)
    g.write_text(s, encoding="utf-8")

b = Path(r"C:\projects\kestrel-hunt\engine\src\bin\datagen.rs")
s = b.read_text(encoding="utf-8")
old = "fn main() -> Result<(), Box<dyn std::error::Error>> {\n"
if "KDBG_SECS" not in s:
    assert s.count(old) == 1
    s = s.replace(old, old + '''    if let Ok(secs) = std::env::var("KDBG_SECS") {
        let secs: u64 = secs.parse().unwrap_or(150);
        std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_secs(secs));
            kestrel_engine::game::kdbg::dump("watchdog timeout");
            std::process::exit(4);
        });
    }
''')
    b.write_text(s, encoding="utf-8")
print("instrumented")
