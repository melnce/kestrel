# yard5 play-out labels (range mode of sibeval gen)

`sibeval.rs` is `engine/src/bin/sibeval.rs` of commit a4797bb646a1bb28768ee6fa66d2f892fd402c56 (rules of main 0c31b796 plus the
test option `lean`) with three additions to `gen`:

- `--playout-spec SPEC`: policy for both seats of every play-out. Without it the play-outs are the old fixed matrix search
  (worlds=2, cands=8, the `--net` net), so yards made without it are unchanged.
- Every finished game index is saved at once to `OUT/parts` and reloaded by a rerun with the same settings
  (`OUT/parts/params.json` refuses other settings). Each game is reported on stderr.
- `--game-start G --game-count N`: exactly the game indices G..G+N-1 of the normal sequence, one pass, no yard files.
  Every computed game appends to `OUT/labels.txt` at once:
  `game plan round seat hash results` per plan, or `game none` for a game index that gives no root.
  `hash` = FNV-1a 64 over the leaf's encoded features (`leaf_hash`); `results` = one character per play-out
  (`1` win, `0` loss, `d` draw = 0.5), or `v:` with all values if any is something else.
  A game can appear twice if a run is stopped between writing its lines and saving its part; keep one.

`yard4_first300_hashes.txt`: for the first 300 roots of yard4 (engine 0c31b796, `--roots 1200 --plans 5 --playouts 32
--seed 7797 --net nets/sibD_big.json`): root, game index, the hashes of its 5 positions. The 300 roots come from game indices
0..304; indices 87, 95, 223, 234 and 239 give no root.

Build and run (Linux, from the repository root of a4797bb):

```
git checkout a4797bb646a1bb28768ee6fa66d2f892fd402c56
git checkout origin/claude/project-thread-0558xg -- yard5/sibeval.rs nets/sibD_big.json nets/sibD_dist.json
cp yard5/sibeval.rs engine/src/bin/sibeval.rs
cargo build --release --bin sibeval
./target/release/sibeval gen --game-start 0 --game-count 10 --plans 5 --playouts 32 --seed 7797 --threads 8 \
  --net nets/sibD_big.json \
  --playout-spec "matrix-net:nets/sibD_dist.json@worlds=8,cands=16,anchors=8,mutate=8,oppm=100,omown=1" \
  --out out/g0000
```
