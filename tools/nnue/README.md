# AetherZ NNUE Tooling

Generate training positions with self-play:

```sh
./build/aetherz datagen data/aetherz-train.txt --games 100000 --threads 22 --nodes 5000
```

- Each game starts with 8 or 9 random moves (`--random-plies`) and is then
  played by the engine at a fixed node budget per move (`--nodes`), so the
  data does not depend on machine speed or load.
- Games are played to a real result: mate, stalemate, repetition, fifty
  moves, insufficient material, or adjudication once one side leads by 2000
  cp for six plies (or the score stays within 10 cp for twelve plies after
  ply 80). Openings scored beyond 1000 cp are replayed.
- A position is kept when the side to move is not in check, the move played
  from it is not a capture or promotion, and its score is not a mate score.
- `--syzygy <folder>` ends a game with the tablebase result as soon as a
  capture or pawn move reaches a position in the Syzygy tables (cursed wins
  and blessed losses count as draws), and lets the searches use the tables.
  Mate and tablebase scores are never written as samples.
- `--eval-file <quantised.bin>` plays the games with a network instead of
  the classical evaluation (`<embedded>` selects a built-in network), for
  training the next network on the previous one's games.
- Every game depends only on `--seed` and its game number, so the output is
  the same whatever the thread count. Use a new seed for every new batch.
  Output is appended to the file.

The output format is Bullet's simple text shape:

```text
<FEN> | <white-relative centipawn score> | <white-relative result>
```

The result is written as `1.0`, `0.5`, or `0.0`, matching Bullet's text
converter. Convert it to BulletFormat with Bullet's utilities:

```sh
bullet-utils convert --from text --input data/aetherz-train.txt --output data/aetherz-train.bf
```

## Training

`tools/nnue/trainer/` uses a pinned commit of [Bullet](https://github.com/jw1912/bullet).
The engine accepts two network layouts at the same compiled width.

- The plain trainer uses `Chess768` inputs and a single output.
- `--bucketed` uses `ChessBucketsMirrored`. Each side sees its own king
  on files a–d after reflecting the board if needed. There are five groups
  for the king's location in that view — a1/b1, c1, d1, rank 2, and ranks
  3–8. The trainer learns both shared and group-specific piece-square
  weights and adds them together before quantisation. The engine updates
  only the affected perspective from scratch when a king changes groups
  or crosses the d/e boundary.
- The bucketed trainer learns eight outputs. The engine evaluates just one
  per position, selected by `(piece_count - 2) / 4` with integer division.
- Both layouts use SCReLU, side to move first, `QA = 255`, `QB = 64` and
  `SCALE = 400`. Set the width with `--hidden-size` (default 256). The
  engine derives it from the built-in network, or uses `-DAETHERZ_NNUE_HIDDEN=N`
  when built without one (`-DAETHERZ_EVALFILE=`).

Bullet needs a GPU backend. The crate enables `cuda` by default; use
`--no-default-features --features rocm` (or `metal` on a Mac) otherwise.
CUDA builds need `CUDA_PATH` pointing at the toolkit (with `lib64/`).

```sh
cd tools/nnue/trainer
cargo run --release -- --help
cargo run --release -- data/train.bf --output-dir checkpoints --net-id aetherz \
    --superbatches 40 --start-lr 0.001 --final-lr 0.0000081 --wdl 0.75
```

Without arguments other than the data the defaults are those of `simple`:
40 superbatches of 6104 batches of 16384 positions, AdamW, LR 0.001 dropping
10x every 18 superbatches, WDL 0.75, a checkpoint every 10 superbatches and
at the end. `--final-lr` switches to cosine decay to that LR.

### Continuing a run

`--checkpoint` loads the full-precision weights and AdamW state from a
checkpoint directory. Keep the same width and layout. To continue from
superbatch 20, repeat the original command with the same data, batch sizes,
schedule and final superbatch, adding the following options.

```sh
--checkpoint checkpoints/aetherz-20 --start-superbatch 21
```

`--start-superbatch` alone only changes the schedule and data offset.
For fine-tuning, use a fresh net ID, start at superbatch 1 and choose a
lower learning rate. For example, starting from a bucketed checkpoint
and a shuffled file of 100M recent positions, this runs about four passes.

```sh
cargo run --release -- recent.bf --bucketed --checkpoint checkpoints/k5-40 \
    --net-id k5ft --superbatches 16 --batches-per-superbatch 1552 --threads 8 \
    --start-lr 0.0002 --final-lr 0.000004 --wdl 0.15 --save-rate 8
```

Keep the entire checkpoint directory for future training. The engine
only needs `quantised.bin`.

## Full pipeline (WSL2 + RTX 5080)

The training PC runs everything inside WSL2 Ubuntu 24.04, user-local:
CUDA 12.9.1 in `~/cuda-12.9.1`, Rust via rustup, Bullet in `~/bullet`.
`~/.nnue_env.sh` (sourced from `~/.profile` and `~/.bashrc`) sets
`CUDA_PATH`, `CUDA_HOME`, `PATH` and `LD_LIBRARY_PATH` (including
`/usr/lib/wsl/lib`, where the Windows driver puts `libcuda`).

```sh
# 0. Tools (once)
cmake -S . -B build-datagen -G Ninja -DCMAKE_BUILD_TYPE=Release -DAETHERZ_NATIVE=ON
cmake --build build-datagen
(cd ~/bullet && cargo build -r --package bullet-utils)
(cd tools/nnue/trainer && cargo build -r)
U=~/bullet/target/release/bullet-utils

# 1. Self-play data, a new seed for every batch. Survives the shell closing.
setsid nohup ./build-datagen/aetherz datagen ~/nnue-data/batch02.txt \
    --threads 20 --seed 2 --games 400000 > ~/nnue-data/batch02.log 2>&1 < /dev/null &

# 2. Text -> BulletFormat (32 bytes a position), then shuffle each batch.
#    Datagen writes whole games in order, so never train on unshuffled data.
$U convert --from text --input ~/nnue-data/batch02.txt --output ~/nnue-data/batch02.bf --threads 8
$U shuffle --input ~/nnue-data/batch02.bf --output ~/nnue-data/batch02-shuf.bf --mem-used-mb 8192

# 3. Merge shuffled batches into one training file.
$U interleave ~/nnue-data/batch01-shuf.bf ~/nnue-data/batch02-shuf.bf --output ~/nnue-data/train.bf

# 4. Train (or pass several .bf files directly).
tools/nnue/trainer/target/release/aetherz-trainer ~/nnue-data/train.bf \
    --output-dir ~/nnue-checkpoints --net-id aetherz-v1 \
    --superbatches 40 --batches-per-superbatch 610 --final-lr 0.0000081

# 5. Load in the engine (UCI).
#    setoption name EvalFile value /home/<user>/nnue-checkpoints/aetherz-v1-40/quantised.bin
```

Rough numbers on this machine: datagen with 20 threads makes about 3000
games (about 275k positions) a minute, 91 positions a game; training runs at
20-26M positions a second, so a 40 x 100M-position run takes about 3 minutes
of GPU time. Data is the bottleneck: size `--batches-per-superbatch` so a run
sees each position a handful of times (`610` x 16384 x 40 is about 400M
positions, about 10 passes over 40M positions), and add data before adding
superbatches.

## Networks

| File | Data | Training | Result |
|---|---|---|---|
| `networks/aetherz-v1-w30.bin` | 39.1M positions, 430k classical self-play games at 5000 nodes (seed 1) | 40 superbatches x 610 batches x 16384, WDL 0.3, cosine LR 0.001 -> 8.1e-6 | +330 Elo [255, 443] vs classical, 100 games at 8+0.08 (WDL 0.75: +118) |
| `networks/aetherz-v2c2-w30.bin` | 70.9M positions: the v1 data plus 31.8M from 340k games played by v1-w30 at 5000 nodes (seed 2) | 40 x 1106 x 16384, WDL 0.3, cosine LR 0.001 -> 8.1e-6 | +100 Elo [63, 139] vs v1-w30, SPRT [0, 10] passed after 232 games at 8+0.08 (WDL 0.5: +66) |
| `networks/aetherz-v4-k5.bin` | 204,391,756 positions from the first six shuffled self-play batches | Five mirrored king buckets, eight material outputs, 40 × 3119 × 16384, WDL 0.20, cosine LR 0.001 → 8.1e-6 | +38 Elo [17, 59] vs v3c5, SPRT [0, 10] passed after 688 games at 2+0.02 |
| `networks/aetherz-v4-k5ft.bin` | K5 fine-tuned on batches 04–06 | 16 × 1552 × 16384, WDL 0.15, cosine LR 0.0002 → 4e-6 | +24 Elo [8, 40] vs K5, SPRT [0, 10] passed after 1,106 games at 2+0.02 |

Reproduce the base K5 training schedule using the six-batch interleave.

```sh
tools/nnue/trainer/target/release/aetherz-trainer ~/nnue-data/train-6.bf \
    --bucketed --hidden-size 256 --net-id k5 --output-dir checkpoints \
    --superbatches 40 --batches-per-superbatch 3119 --batch-size 16384 \
    --wdl 0.20 --start-lr 0.001 --final-lr 0.0000081 --save-rate 10 --threads 8
```

The v3c5 opponent is available on the `nnue/net-v3c5-file` branch.
Both engines used the same executable with different `EvalFile` settings,
one thread each, 5 ms move overhead and no tablebases. The runner used
seed 212603, 600 opening pairs and concurrency 18. The first 344 completed
pairs gave K5 288 wins, 213 losses and 187 draws.

For K5ft, interleave the shuffled fourth, fifth and sixth batches into
`recent.bf` (101,735,932 positions) and run the fine-tuning command above
with the paths adjusted to the K5 checkpoint and data. This continues
training for another 406,847,488 samples.

K5ft played K5 under the same clock and engine options. At the initial
500-pair limit (seed 212606), the log-likelihood ratio was 2.30. The test
continued on fresh openings (seed 212608), keeping all previous results
and the same thresholds. It crossed 2.94 at pair 553 with 392 wins,
316 losses and 398 draws. The remaining 447 pairs of the fixed extension
were outside the decision and scored 314 wins, 272 losses and 308 draws
for K5ft. These are engine self-play estimates.

## Using a network

Each checkpoint's `quantised.bin` holds little-endian int16 weights padded
to a multiple of 64 bytes. Plain files have no header. The eight ASCII
bytes `AZNNUE01` mark the bucketed layout. In order, the tensors are
`l0w` and `l0b` (scaled by QA), `l1w` (scaled by QB, each output's weights
contiguous), then `l1b` (scaled by QA × QB). Load either file directly.

```text
setoption name EvalFile value checkpoints/simple-40/quantised.bin
```

New builds embed `networks/aetherz-v4-k5ft.bin` by default. Configure
with `-DAETHERZ_EVALFILE=path/to/quantised.bin` to embed another network,
or leave the value empty to build without one. The engine and `bench`
use the embedded network at startup. Set `EvalFile` to another file to
replace it in a UCI session. Use `setoption name EvalFile value <embedded>`
to switch back.

The engine answers `info string loaded NNUE <path>`, or
`info string failed to load NNUE: <reason>` if the file does not have the
size of this architecture. `UseNNUE false` switches back to the classical
evaluation, which is also used when no network is loaded.
