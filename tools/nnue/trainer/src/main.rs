//! Trainer for AetherZ's plain and king-bucketed NNUEs, with a
//! configurable hidden size (256 by default) and command-line options.
//!
//! The architecture and quantisation must match `src/engine/nnue/network.hpp`:
//! inputs `Chess768`, `(768 -> N)x2 -> 1`, SCReLU, side to move's accumulator
//! first, `QA = 255`, `QB = 64`, `SCALE = 400`. Each checkpoint directory
//! `<output-dir>/<net-id>-<superbatch>/` contains `quantised.bin`, which the
//! engine loads with `setoption name EvalFile value <path>`.

use std::{env, fs, path::Path, process};

use bullet::{
    game::{
        formats::bulletformat::ChessBoard,
        inputs::{Chess768, ChessBucketsMirrored, SparseInputType, get_num_buckets},
        outputs::{MaterialCount, OutputBuckets},
    },
    nn::{
        InitSettings, Shape,
        optimiser::{AdamW, AdamWOptimiser, AdamWParams},
    },
    trainer::{
        save::SavedFormat,
        schedule::{TrainingSchedule, TrainingSteps, lr, wdl},
        settings::LocalSettings,
    },
    value::{ValueTrainer, ValueTrainerBuilder, loader},
};

const SCALE: i32 = 400;
const QA: i16 = 255;
const QB: i16 = 64;

const USAGE: &str = "\
Usage: aetherz-trainer [OPTIONS] <DATA.bf>...

Trains AetherZ's NNUE network on BulletFormat data
(convert `aetherz datagen` output with `bullet-utils convert`, then shuffle).

Options (defaults are those of bullet's `simple` example):
  --data <FILE>                  Training data (repeatable; positional arguments work too)
  --checkpoint <DIR>             Restore weights and AdamW state before training
  --output-dir <DIR>             Checkpoint directory                    [checkpoints]
  --net-id <ID>                  Network name; checkpoints are <ID>-<N>  [simple]
  --hidden-size <N>              Hidden layer size; the engine must be
                                 built for it (CMake AETHERZ_NNUE_HIDDEN) [256]
  --bucketed                     Use mirrored king inputs and 8 material outputs
  --superbatches <N>             Last superbatch                         [40]
  --start-superbatch <N>         First superbatch                        [1]
  --start-lr <LR>                Initial learning rate                   [0.001]
  --final-lr <LR>                Cosine-decay to this LR by the last superbatch.
                                 Without it the LR drops 10x every --lr-step
                                 superbatches, as in `simple`.
  --lr-step <N>                  StepLR step                             [18]
  --wdl <P>                      Game-result share of the target         [0.75]
  --batch-size <N>               Positions per batch                     [16384]
  --batches-per-superbatch <N>   Batches per superbatch                  [6104]
  --save-rate <N>                Save every N superbatches (and the last) [10]
  --threads <N>                  Data-loading threads                    [4]
  -h, --help                     Show this help
";

struct Args {
    data: Vec<String>,
    checkpoint: Option<String>,
    output_dir: String,
    net_id: String,
    hidden_size: usize,
    bucketed: bool,
    superbatches: usize,
    start_superbatch: usize,
    start_lr: f32,
    final_lr: Option<f32>,
    lr_step: usize,
    wdl: f32,
    batch_size: usize,
    batches_per_superbatch: usize,
    save_rate: usize,
    threads: usize,
}

fn fail(msg: &str) -> ! {
    eprintln!("error: {msg}\n\n{USAGE}");
    process::exit(2);
}

fn parse<T: std::str::FromStr>(flag: &str, value: Option<String>) -> T {
    let value = value.unwrap_or_else(|| fail(&format!("{flag} needs a value")));
    value.parse().unwrap_or_else(|_| fail(&format!("invalid value for {flag}: {value}")))
}

fn parse_args() -> Args {
    let mut args = Args {
        data: Vec::new(),
        checkpoint: None,
        output_dir: "checkpoints".to_string(),
        net_id: "simple".to_string(),
        hidden_size: 256,
        bucketed: false,
        superbatches: 40,
        start_superbatch: 1,
        start_lr: 0.001,
        final_lr: None,
        lr_step: 18,
        wdl: 0.75,
        batch_size: 16_384,
        batches_per_superbatch: 6104,
        save_rate: 10,
        threads: 4,
    };

    let mut it = env::args().skip(1);
    while let Some(arg) = it.next() {
        // Accept both `--flag value` and `--flag=value`.
        let (flag, inline) = match arg.split_once('=') {
            Some((f, v)) if f.starts_with("--") => (f.to_string(), Some(v.to_string())),
            _ => (arg.clone(), None),
        };
        let mut value = || inline.clone().or_else(|| it.next());
        match flag.as_str() {
            "-h" | "--help" => {
                print!("{USAGE}");
                process::exit(0);
            }
            "--data" => args.data.push(parse(&flag, value())),
            "--checkpoint" => args.checkpoint = Some(parse(&flag, value())),
            "--output-dir" => args.output_dir = parse(&flag, value()),
            "--net-id" => args.net_id = parse(&flag, value()),
            "--bucketed" if inline.is_none() => args.bucketed = true,
            "--hidden-size" => args.hidden_size = parse(&flag, value()),
            "--superbatches" => args.superbatches = parse(&flag, value()),
            "--start-superbatch" => args.start_superbatch = parse(&flag, value()),
            "--start-lr" => args.start_lr = parse(&flag, value()),
            "--final-lr" => args.final_lr = Some(parse(&flag, value())),
            "--lr-step" => args.lr_step = parse(&flag, value()),
            "--wdl" => args.wdl = parse(&flag, value()),
            "--batch-size" => args.batch_size = parse(&flag, value()),
            "--batches-per-superbatch" => args.batches_per_superbatch = parse(&flag, value()),
            "--save-rate" => args.save_rate = parse(&flag, value()),
            "--threads" => args.threads = parse(&flag, value()),
            f if f.starts_with('-') => fail(&format!("unknown option {f}")),
            _ => args.data.push(arg),
        }
    }

    if args.data.is_empty() {
        fail("no training data given");
    }
    if args.start_superbatch == 0 || args.superbatches < args.start_superbatch {
        fail("need 1 <= --start-superbatch <= --superbatches");
    }
    if args.save_rate == 0 || args.lr_step == 0 || args.batch_size == 0 || args.batches_per_superbatch == 0 {
        fail("--save-rate, --lr-step, --batch-size and --batches-per-superbatch must be non-zero");
    }
    if args.hidden_size == 0 || args.hidden_size % 16 != 0 {
        fail("--hidden-size must be a positive multiple of 16");
    }
    if !(0.0..=1.0).contains(&args.wdl) {
        fail("--wdl must be in [0, 1]");
    }
    args
}

fn main() {
    let args = parse_args();
    if args.bucketed {
        train(&args, bucketed_network(args.hidden_size));
        return;
    }

    let hidden_size = args.hidden_size;
    let trainer = ValueTrainerBuilder::default()
        // makes `ntm_inputs` available below
        .dual_perspective()
        // the default AdamW params include clipping to range [-1.98, 1.98]
        .optimiser(AdamW)
        .inputs(Chess768)
        // the layout `src/engine/nnue/network.hpp` reads
        .save_format(&[
            SavedFormat::id("l0w").round().quantise::<i16>(QA),
            SavedFormat::id("l0b").round().quantise::<i16>(QA),
            SavedFormat::id("l1w").round().quantise::<i16>(QB),
            SavedFormat::id("l1b").round().quantise::<i16>(QA * QB),
        ])
        // target = wdl * game_result + (1 - wdl) * sigmoid(score / SCALE)
        .loss_fn(|output, target| output.sigmoid().squared_error(target))
        .build(|builder, stm_inputs, ntm_inputs| {
            let l0 = builder.new_affine("l0", 768, hidden_size);
            let l1 = builder.new_affine("l1", 2 * hidden_size, 1);

            // side to move's accumulator first, as the engine expects
            let stm_hidden = l0.forward(stm_inputs).screlu();
            let ntm_hidden = l0.forward(ntm_inputs).screlu();
            l1.forward(stm_hidden.concat(ntm_hidden))
        });

    train(&args, trainer);
}

// Index by rank relative to our own king's home rank, then by file after
// reflecting files e-h to d-a. Keep in sync with features.hpp.
#[rustfmt::skip]
const KING_LAYOUT: [usize; 32] = [
    0, 0, 1, 2,
    3, 3, 3, 3,
    4, 4, 4, 4,
    4, 4, 4, 4,
    4, 4, 4, 4,
    4, 4, 4, 4,
    4, 4, 4, 4,
    4, 4, 4, 4,
];
const KING_BUCKETS: usize = get_num_buckets(&KING_LAYOUT);
const OUTPUTS: usize = 8;

fn bucketed_network(
    hidden: usize,
) -> ValueTrainer<AdamWOptimiser, ChessBucketsMirrored, MaterialCount<OUTPUTS>> {
    let mut trainer = ValueTrainerBuilder::default()
        .dual_perspective()
        .optimiser(AdamW)
        .inputs(ChessBucketsMirrored::new(KING_LAYOUT))
        .output_buckets(MaterialCount::<OUTPUTS>)
        .save_format(&[
            SavedFormat::custom(*b"AZNNUE01"),
            // Fold the shared piece-square weights into each bucket before
            // quantising. The engine only needs one lookup per piece.
            SavedFormat::id("l0w")
                .transform(|store, mut weights| {
                    let shared = store.get("shared").values.f32();
                    for bucket in weights.chunks_exact_mut(shared.len()) {
                        for (weight, common) in bucket.iter_mut().zip(shared) {
                            *weight += common;
                        }
                    }
                    weights
                })
                .round()
                .quantise::<i16>(QA),
            SavedFormat::id("l0b").round().quantise::<i16>(QA),
            SavedFormat::id("l1w").transpose().round().quantise::<i16>(QB),
            SavedFormat::id("l1b").round().quantise::<i16>(QA * QB),
        ])
        .loss_fn(|output, target| output.sigmoid().squared_error(target))
        .build(|builder, stm, ntm, material| {
            let shared = builder.new_weights("shared", Shape::new(hidden, 768), InitSettings::Zeroed);
            let mut l0 = builder.new_affine("l0", 768 * KING_BUCKETS, hidden);
            l0.weights = l0.weights + shared.repeat(KING_BUCKETS);
            let l1 = builder.new_affine("l1", 2 * hidden, OUTPUTS);
            let inputs = l0.forward(stm).screlu().concat(l0.forward(ntm).screlu());
            l1.forward(inputs).select(material)
        });

    // The sum of the two input matrices must stay within the original clip.
    for name in ["l0w", "shared"] {
        let clip = AdamWParams { max_weight: 0.99, min_weight: -0.99, ..Default::default() };
        trainer.optimiser.set_params_for_weight(name, clip);
    }
    trainer
}

fn train<I, O>(args: &Args, mut trainer: ValueTrainer<AdamWOptimiser, I, O>)
where
    I: SparseInputType<RequiredDataType = ChessBoard>,
    O: OutputBuckets<ChessBoard>,
{
    if let Some(path) = &args.checkpoint {
        // All three files use the same named-tensor layout. Bullet would
        // silently leave any missing trailing tensors at their initial values.
        let mut layout = Vec::new();
        trainer.optimiser.cpu_weights().unwrap().write_into(&mut layout).unwrap();
        let state = Path::new(path).join("optimiser_state");
        for name in ["weights.bin", "momentum.bin", "velocity.bin"] {
            let file = state.join(name);
            let info = fs::metadata(&file).unwrap_or_else(|e| fail(&format!("{}: {e}", file.display())));
            if !info.is_file() || info.len() != layout.len() as u64 {
                fail(&format!("{} is incomplete or does not match this network", file.display()));
            }
        }
        trainer.load_from_checkpoint(path);
        println!("Loaded weights and AdamW state from {path}");
    }

    let steps = TrainingSteps {
        batch_size: args.batch_size,
        batches_per_superbatch: args.batches_per_superbatch,
        start_superbatch: args.start_superbatch,
        end_superbatch: args.superbatches,
    };
    let wdl_scheduler = wdl::ConstantWDL { value: args.wdl };

    let settings = LocalSettings {
        threads: args.threads,
        test_set: None,
        output_directory: &args.output_dir,
        batch_queue_size: 64,
    };

    let files: Vec<&str> = args.data.iter().map(String::as_str).collect();
    let data_loader = loader::DirectSequentialDataLoader::new(&files);

    // The LR scheduler is a type parameter of `TrainingSchedule`, hence two arms.
    match args.final_lr {
        Some(final_lr) => {
            let schedule = TrainingSchedule {
                net_id: args.net_id.clone(),
                eval_scale: SCALE as f32,
                steps,
                wdl_scheduler,
                lr_scheduler: lr::CosineDecayLR {
                    initial_lr: args.start_lr,
                    final_lr,
                    final_superbatch: args.superbatches,
                },
                save_rate: args.save_rate,
            };
            trainer.run(&schedule, &settings, &data_loader);
        }
        None => {
            let schedule = TrainingSchedule {
                net_id: args.net_id.clone(),
                eval_scale: SCALE as f32,
                steps,
                wdl_scheduler,
                lr_scheduler: lr::StepLR { start: args.start_lr, gamma: 0.1, step: args.lr_step },
                save_rate: args.save_rate,
            };
            trainer.run(&schedule, &settings, &data_loader);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bucketed_features_match_engine_fixture() {
        // Same white queen as test_bucketed_nnue in tests/engine_tests.cpp.
        let inputs = ChessBucketsMirrored::new(KING_LAYOUT);
        let material = MaterialCount::<OUTPUTS>;
        let start: ChessBoard =
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 | 0 | 0.5".parse().unwrap();
        let mut features = Vec::new();
        inputs.map_features(&start, |stm, ntm| features.push((stm, ntm)));
        assert_eq!(inputs.num_inputs(), 5 * 768);
        assert!(features.contains(&(2 * 768 + 4 * 64 + 4, 2 * 768 + 384 + 4 * 64 + 60)));
        assert_eq!(material.bucket(&start), 7);

        let ending: ChessBoard = "4k3/8/8/8/8/8/8/3QK3 w - - 0 1 | 0 | 0.5".parse().unwrap();
        assert_eq!(material.bucket(&ending), 0);
    }
}
