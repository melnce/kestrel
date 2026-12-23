//! Timing / mutate stats for the PR. Ignored so the default suite stays fast.
#![cfg(test)]

use std::sync::Arc;

use kestrel_engine::bot::{play_game, DeckInfo, MatrixPolicy, Policy, RandomPolicy, ValueNet};
use kestrel_engine::db::{CardDb, CardId, LocId};
use kestrel_engine::plan;
use kestrel_engine::state::*;

fn load() -> (CardDb, [Vec<CardId>; 2], Vec<LocId>) {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../cards/sets");
    let db = CardDb::load_dir(&dir).unwrap();
    let load_deck = |db: &CardDb, f: &str| {
        let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../decks")
            .join(f);
        db.deck(&serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap())
            .unwrap()
    };
    let pigs = load_deck(&db, "three-pigs.json");
    let arthur = load_deck(&db, "king-arthur.json");
    let pool = db.supported_locations();
    (db, [pigs, arthur], pool)
}

fn median(xs: &mut [f64]) -> f64 {
    if xs.is_empty() {
        return 0.0;
    }
    xs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    xs[xs.len() / 2]
}

fn mean(xs: &[f64]) -> f64 {
    if xs.is_empty() {
        return 0.0;
    }
    xs.iter().sum::<f64>() / xs.len() as f64
}

#[test]
#[ignore]
fn measure_midgame_phases() {
    std::env::set_var("KESTREL_MATRIX_LOG", "1");
    let (db, decks, pool) = load();
    let net_path =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../wasm/nets/strongest.json");
    let net = Arc::new(ValueNet::load_with_db(&net_path, Some(&db)).expect("strongest.json"));
    let names = [
        "det", "ours", "opp", "fill", "oracle", "mutate", "solve", "prune",
    ];

    for (mutate, mutate_opp) in [(8usize, None), (8usize, Some(0usize))] {
        let mut phase_ms: [Vec<f64>; 8] = Default::default();
        let mut phase_res: [Vec<f64>; 8] = Default::default();
        let mut totals = Vec::new();
        let mut rows_added = Vec::new();
        let mut cols_added = Vec::new();
        let mut mix_share = Vec::new();
        let mut deltas = Vec::new();
        let mut n = 0usize;
        let mut game = 1u64;

        while n < 40 && game <= 80 {
            struct Rec<'a> {
                inner: &'a mut MatrixPolicy,
                n: &'a mut usize,
                phase_ms: &'a mut [Vec<f64>; 8],
                phase_res: &'a mut [Vec<f64>; 8],
                totals: &'a mut Vec<f64>,
                rows_added: &'a mut Vec<f64>,
                cols_added: &'a mut Vec<f64>,
                mix_share: &'a mut Vec<f64>,
                deltas: &'a mut Vec<f64>,
                want: usize,
            }
            impl Policy for Rec<'_> {
                fn name(&self) -> String {
                    self.inner.name()
                }
                fn mulligan(
                    &mut self,
                    st: &State,
                    db: &CardDb,
                    me: usize,
                    loc_pool: &[LocId],
                ) -> u8 {
                    self.inner.mulligan(st, db, me, loc_pool)
                }
                fn plan(
                    &mut self,
                    st: &State,
                    db: &CardDb,
                    me: usize,
                    loc_pool: &[LocId],
                ) -> plan::Plan {
                    let p = self.inner.plan(st, db, me, loc_pool);
                    if st.round >= 3 && *self.n < self.want {
                        *self.n += 1;
                        let ms = self.inner.last_phase_ms();
                        let rs = self.inner.last_phase_resolves();
                        for i in 0..8 {
                            self.phase_ms[i].push(ms[i]);
                            self.phase_res[i].push(rs[i] as f64);
                        }
                        self.totals.push(self.inner.last_total_ms());
                        self.rows_added.push(self.inner.last_mutate_rows() as f64);
                        self.cols_added.push(self.inner.last_mutate_cols() as f64);
                        self.mix_share.push(self.inner.last_mutate_mix() as f64);
                        if let Some(d) = self.inner.last_mutate_delta() {
                            self.deltas.push(d as f64);
                        }
                    }
                    p
                }
            }

            let mut m = MatrixPolicy::new(50_000 + game);
            m.deterministic = true;
            m.worlds = 8;
            m.cands = 48;
            m.anchors = 24;
            m.oracle_iters = 2;
            m.mutate = mutate;
            m.mutate_opp = mutate_opp;
            m.cstats = true;
            m.value = Some(net.clone());
            m.deck_info = DeckInfo::Closed;

            let mut rec = Rec {
                inner: &mut m,
                n: &mut n,
                phase_ms: &mut phase_ms,
                phase_res: &mut phase_res,
                totals: &mut totals,
                rows_added: &mut rows_added,
                cols_added: &mut cols_added,
                mix_share: &mut mix_share,
                deltas: &mut deltas,
                want: 40,
            };
            let mut rand = RandomPolicy::new(60_000 + game);
            let _ = play_game(
                &db,
                decks.clone(),
                &pool,
                400 + game,
                10,
                [&mut rec, &mut rand],
            );
            game += 1;
        }

        let mut report = String::new();
        let push = |report: &mut String, s: String| {
            println!("{s}");
            report.push_str(&s);
            report.push('\n');
        };
        push(
            &mut report,
            format!("=== mutate={mutate} mutate_opp={mutate_opp:?} n={n} games={game} ==="),
        );
        push(
            &mut report,
            format!(
                "total ms: mean {:.1} median {:.1}",
                mean(&totals),
                median(&mut totals.clone())
            ),
        );
        for i in 0..8 {
            push(
                &mut report,
                format!(
                    "  {:<8} ms mean {:.2} median {:.2}  resolves mean {:.1} median {:.1}",
                    names[i],
                    mean(&phase_ms[i]),
                    median(&mut phase_ms[i].clone()),
                    mean(&phase_res[i]),
                    median(&mut phase_res[i].clone()),
                ),
            );
        }
        push(
            &mut report,
            format!(
                "rows added: mean {:.3} median {:.3}",
                mean(&rows_added),
                median(&mut rows_added.clone())
            ),
        );
        push(
            &mut report,
            format!(
                "cols added: mean {:.3} median {:.3}",
                mean(&cols_added),
                median(&mut cols_added.clone())
            ),
        );
        push(
            &mut report,
            format!(
                "mutate mix share: mean {:.4} median {:.4}",
                mean(&mix_share),
                median(&mut mix_share.clone())
            ),
        );
        push(
            &mut report,
            format!(
                "value delta: mean {:+.5} median {:+.5} (n={})",
                mean(&deltas),
                median(&mut deltas.clone()),
                deltas.len()
            ),
        );
        let tag = match mutate_opp {
            None => format!("{mutate}"),
            Some(k) => format!("{mutate}-opp{k}"),
        };
        let out = format!("/opt/cursor/artifacts/mutate-measure-{tag}.txt");
        let _ = std::fs::create_dir_all("/opt/cursor/artifacts");
        std::fs::write(&out, &report).unwrap();
        assert!(n >= 40, "only {n} mid-game decisions");
    }
}
