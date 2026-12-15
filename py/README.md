# Value-net training (Windows)

Python 3.10+ with PyTorch and NumPy. The owner's box is Windows, RTX 3060, 6 cores / 12 threads, 32 GB RAM.

```powershell
cd <repo>
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r py\requirements.txt
# GPU wheel if needed:
# pip install torch --index-url https://download.pytorch.org/whl/cu124
```

## One generation of the loop

```powershell
# gen 0: matrix vs matrix self-play, then train nets\gen0.json, then gate
python py\loop.py --gen 0 --games 4000 --threads 12 --device cuda

# gen K uses matrix-net:nets\gen{K-1}.json for both seats, trains on the last 3 gens
python py\loop.py --gen 1 --games 4000 --threads 12 --device cuda
```

`loop.py` writes shards under `data\genK\`, the net to `nets\genK.json`, and appends `nets\ladder.csv`. Data is gitignored; commit a net only after it has been gated.

## Manual pieces

```powershell
cargo run --release --bin datagen -- --games 300 --threads 12 --seed 1 --out data\smoke --worlds 4 --cands 8

python py\train_value.py --data data\smoke --out nets\smoke.json --epochs 5 --device cuda --id-dropout 0.2

cargo run --release --bin matchup -- --a matrix-net:nets\smoke.json --b matrix --games 50 --seed 1 --threads 12
```

`train_value.py` exports `net.json` then runs `netcheck` (if `cargo` is on PATH) and fails if Rust and Python disagree by more than `1e-4`.

Layout v2 shards include `card_features.npy` / `loc_features.npy`. Retrain from scratch when switching to v2 (do not `--init` a v1 net). `--id-dropout` (default 0.2) replaces slot ids with `<unknown>` while still applying `W_f · feat`.

Init from a previous net (same layout only):

```powershell
python py\train_value.py --data data\gen1 data\gen0 --out nets\gen1.json --init nets\gen0.json --device cuda
```
