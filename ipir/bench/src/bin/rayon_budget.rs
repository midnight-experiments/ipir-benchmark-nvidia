//! One chain block's work on the CPU alone, while the same CPU answers calls: the counterpart of `cuda_budget` and
//! `metal_budget` for a server without a GPU.
//!
//!   rayon_budget <ROWSxCOLS,...> [--set NAME] [--rate 2] [--blocks 30] [--interval-ms 6000] [--baseline-s 20]
//!     [--pool-threads N] [--edit cells49|mixed|row|dense] [--update full|fast]
//!
//! The tables named (six for a set of `bench/gpu-build-sets.ts`) stay in memory (`rayon_fetch`) and answer calls of
//! 32 requests at `--rate` calls a second, round robin over the tables, open loop: call k is due at k / rate
//! seconds. The answers run on Rayon's global pool (all logical cores). First `--baseline-s` seconds of calls alone.
//! Then every `--interval-ms` a chain block arrives and changes one column block of every table; its work is:
//!
//! 1. compile: each table's block built from its new cells by the vendored crates with patch 0002 (the hint columns'
//!    public dot products, then the packing preprocessing), the six tables at once as tasks of a pool of
//!    `--pool-threads` threads (default: half the logical cores), each thread at the lowest priority, as
//!    `block_worker` runs them for the CPU column;
//! 2. install: each built block's compiled matrix written out as the fetch reads it, and the block (its cells and
//!    that matrix) put into its table by swapping a pointer. The table goes on answering: a call that is running
//!    keeps the old block.
//!
//! The tables' cells and first matrices are synthetic (the time does not depend on them): what the answers equal is
//! checked by `rayon_fetch`, not here.
//!
//! With `--edit`, a chain block does not bring a column block of new cells: it changes a few cells of each table's
//! last column block, the one a growing table writes to. `cells49` changes one record of 49 cells in a row of every
//! table; `mixed` one record of each table's own width (49, 17, 16, 16, 32 and 16 cells, the six tables in order);
//! `row` one row across the block's 2,048 columns; `dense` every cell. The edits are synthetic and depend only on
//! the chain block's number, so both updates replay the same ones. `--update full` is today's update (every hint
//! from the cells, the matrix converted); `--update fast` keeps the block's hints and hands the matrix over
//! (`column_update`). Each table's update runs whole (hints, packing, matrix, publication) as one task of the pool,
//! so `compileMs` is the six updates' wall time and `uploadMs` the longest publication among them; `hintsMs` and
//! `packMs` are the longest of the six. After the run each table's last block is compared with a whole compile of
//! its cells (`editChecked`).
//!
//! Prints one JSON line in the shape of `budget.ts`'s result: `runs` holds the baseline (`mode: "none"`) and the
//! run with block work (`mode: "rayon"`), with the block work's times (`blockWorkMs`, `compileMs`, `uploadMs`: the
//! install) and the calls' latency from the moment a call is due to its answer's bytes, during block work and
//! outside it. `residentBytes`: what the tables hold in memory.
#[path = "../packing.rs"]
mod packing;
#[path = "../rayon_fetch.rs"]
#[allow(dead_code)]
mod rayon_fetch;
#[path = "../column_update.rs"]
#[allow(dead_code)]
mod column_update;

use ipir_bench::*;
use ipir_sp::native::NativePublicSetup;
use column_update::{update_block, Compiler, Plan};
use packing::{for_packing_blocks, matrix_words};
use rayon::prelude::*;
use rayon_fetch::{Block, CpuTuning, RayonFetch, KEY_WORDS};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const GOAL_MS: f64 = 1000.0;
const BUDGET_MS: f64 = 3000.0;

struct Table {
    fetch: RayonFetch,
    requests: Vec<u8>,
    /// The setup of one column block of this table's rows, and the cells every chain block builds from.
    setup: NativePublicSetup,
    new_cells: Vec<u16>,
}

struct Call {
    due: f64,
    end: f64,
}

/// `{n, min, p50, p90, p99, max}` of `xs`, as `stats` in `bench/lib.ts`.
fn stats(xs: &[f64]) -> String {
    let mut s = xs.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let at = |p: f64| -> String {
        if s.is_empty() {
            return "null".into();
        }
        let rank = p / 100.0 * (s.len() - 1) as f64;
        let (lo, hi) = (rank.floor() as usize, rank.ceil() as usize);
        format!("{:.3}", s[lo] + (s[hi] - s[lo]) * (rank - lo as f64))
    };
    format!("{{\"n\":{},\"min\":{},\"p50\":{},\"p90\":{},\"p99\":{},\"max\":{}}}", s.len(), at(0.0), at(50.0), at(90.0), at(99.0), at(100.0))
}

/// Answers calls of 32 at `rate` a second, round robin over the tables, until `stop`. Times are milliseconds since
/// `origin`. Returns the calls, how many were issued, and the first failure.
fn answer_calls(tables: &[Table], rate: f64, origin: Instant, stop: &AtomicBool) -> (Vec<Call>, usize, Option<String>) {
    let t0 = origin.elapsed();
    let mut done = Vec::new();
    let mut k = 0usize;
    loop {
        let due = t0 + Duration::from_secs_f64(k as f64 / rate);
        while origin.elapsed() < due && !stop.load(Ordering::Relaxed) {
            std::thread::sleep((due - origin.elapsed()).min(Duration::from_millis(20)));
        }
        if stop.load(Ordering::Relaxed) {
            return (done, k, None);
        }
        let t = &tables[k % tables.len()];
        k += 1;
        match t.fetch.respond(&t.requests, 32) {
            Ok((answers, _)) if answers.len() == 32 => done.push(Call { due: ms(due), end: ms(origin.elapsed()) }),
            Ok(_) => return (done, k, Some("a call gave fewer than 32 answers".into())),
            Err(e) => return (done, k, Some(e)),
        }
    }
}

/// Cells a chain block changes in each table's last column block (`--edit`).
#[derive(Clone, Copy, PartialEq)]
enum Edit {
    Cells49,
    Mixed,
    Row,
    Dense,
}

/// The widths of the six tables' records, in the order of `bench/gpu-build-sets.ts`: read, nullifier, shielded
/// groups, Dust groups, first coins, generation groups.
const RECORD_CELLS: [usize; 6] = [49, 17, 16, 16, 32, 16];

/// Table `i`'s last block's cells after chain block `b`'s edit of `prior`.
fn edited(edit: Edit, i: usize, b: usize, rows: usize, prior: &[u16]) -> Vec<u16> {
    let mut rng = Xorshift::new(0xed17 ^ ((b as u32) << 8) ^ i as u32);
    let mut odd = || (rng.next() as u16) | 1;
    let mut next = prior.to_vec();
    let row = [0usize, 2047, 2048, rows - 1, 401, 321, 1555, 355, 599, 344, 734, 1600][b % 12] % rows;
    let width = match edit {
        Edit::Cells49 => 49,
        Edit::Mixed => RECORD_CELLS[i % 6],
        Edit::Row => BLOCK_COLS,
        Edit::Dense => {
            next.iter_mut().for_each(|x| *x ^= odd());
            return next;
        }
    };
    let start = (b * 137) % (BLOCK_COLS - width + 1);
    (0..width).for_each(|j| next[(start + j) * rows + row] ^= odd());
    next
}

struct Options {
    edit: Option<Edit>,
    fast: bool,
    shapes: Vec<(usize, usize)>,
    set: String,
    rate: f64,
    blocks: usize,
    interval_ms: f64,
    baseline_s: f64,
    pool_threads: usize,
}

fn run(o: &Options) -> Result<String, String> {
    let tuning = CpuTuning::from_env()?;
    let priority = Arc::new(Mutex::new(String::new()));
    let set_priority = priority.clone();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(o.pool_threads)
        .thread_name(|i| format!("lowprio-{i}"))
        .start_handler(move |_| *set_priority.lock().unwrap() = lower_thread_priority().to_string())
        .build()
        .map_err(|e| e.to_string())?;
    pool.broadcast(|_| ()); // every thread has started, so its priority is set

    let mut rng = Xorshift::new(0x6b10c);
    // One synthetic compiled matrix, copied into every block of every table: 26-bit signed entries.
    let matrix: Vec<i32> = (0..BLOCK_COLS * KEY_WORDS).map(|_| (rng.next() as i32) >> 6).collect();
    let mut tables = Vec::new();
    let mut resident = 0usize;
    let mut call_bytes = 0usize;
    for (i, &(rows, cols)) in o.shapes.iter().enumerate() {
        let id = setup_cols(rows, cols).id();
        let block = cells(rows, 1 + i as u64);
        let fetch = RayonFetch::empty(rows, cols, id, tuning);
        for k in 0..cols / BLOCK_COLS {
            fetch.write_block(k, &block, &matrix)?;
        }
        resident += fetch.resident_bytes();
        call_bytes += fetch.call_bytes(32);
        let requests = synthetic_requests(request_bytes(rows), 32, &id, &mut rng);
        tables.push(Table { fetch, requests, setup: setup(rows), new_cells: cells(rows, 100 + i as u64) });
    }
    let simd = tables[0].fetch.simd.label();
    let compilers: Vec<Compiler> = tables.iter().map(|t| Compiler::new(&t.setup)).collect();
    let plan = if o.fast { Plan::FAST } else { Plan::FULL };
    let parts = Mutex::new(Vec::<(f64, f64)>::new()); // per chain block: the longest hints and packing of the six
    let last = |t: &Table| t.fetch.shape.cols / BLOCK_COLS - 1;
    if o.edit.is_some() {
        // Each table's last block compiled from its cells, so that both updates start from the same block (and the
        // fast one from its hints).
        pool.install(|| tables.par_iter().zip(compilers.par_iter()).try_for_each(|(t, c)| update_block(&t.fetch, c, last(t), t.new_cells.clone(), plan).map(|_| ())))?;
    }

    // One chain block's work; `b` picks the column block each table replaces.
    let block_work = |b: usize| -> Result<(f64, f64), String> {
        if let Some(edit) = o.edit {
            let next: Vec<Vec<u16>> = tables.iter().enumerate().map(|(i, t)| Ok(edited(edit, i, b, t.fetch.shape.rows, &t.fetch.block(last(t))?.cells))).collect::<Result<_, String>>()?;
            let t = Instant::now();
            let done: Vec<_> = pool.install(|| {
                (tables.par_iter().zip(compilers.par_iter()).zip(next.par_iter()))
                    .map(|((table, compiler), cells)| update_block(&table.fetch, compiler, last(table), cells.clone(), plan))
                    .collect::<Result<_, String>>()
            })?;
            let wall = ms(t.elapsed());
            if done.iter().any(|u| !u.published) {
                return Err("an update was not published".into());
            }
            let longest = |of: fn(&column_update::Update) -> f64| done.iter().map(of).fold(0.0, f64::max);
            parts.lock().unwrap().push((longest(|u| u.hints_ms), longest(|u| u.pack_ms)));
            return Ok((wall, longest(|u| u.install_ms)));
        }
        let t = Instant::now();
        let built: Vec<_> = pool.install(|| {
            tables
                .par_iter()
                .map(|table| {
                    let mut pre = None;
                    for_packing_blocks(&table.setup, &table.new_cells, |_, p| pre = Some(p));
                    pre.unwrap()
                })
                .collect()
        });
        let compile = ms(t.elapsed());
        let t = Instant::now();
        pool.install(|| {
            tables.par_iter().zip(built.par_iter()).try_for_each(|(table, pre)| {
                let q = table.setup.profile().packing().q();
                let k = b % (table.fetch.shape.cols / BLOCK_COLS);
                table.fetch.install_block(k, Arc::new(Block::new(table.new_cells.clone(), matrix_words(pre, q), table.fetch.tuning.matrix)))
            })
        })?;
        Ok((compile, ms(t.elapsed())))
    };
    // Before the clock: the build's first run, and a call on every table.
    block_work(0)?;
    parts.lock().unwrap().clear();
    for t in &tables {
        t.fetch.respond(&t.requests, 32)?;
    }

    let origin = Instant::now();
    // The baseline: calls alone.
    let stop = AtomicBool::new(false);
    let (base, base_issued, base_failure) = std::thread::scope(|sc| {
        let caller = sc.spawn(|| answer_calls(&tables, o.rate, origin, &stop));
        std::thread::sleep(Duration::from_secs_f64(o.baseline_s));
        stop.store(true, Ordering::Relaxed);
        caller.join().unwrap()
    });
    if let Some(e) = base_failure {
        return Err(e);
    }

    // Calls and a chain block every interval.
    let stop = AtomicBool::new(false);
    let mut work: Vec<(f64, f64, f64, f64)> = Vec::new(); // start, end, compile, install
    let (calls, issued, failure) = std::thread::scope(|sc| -> Result<_, String> {
        let caller = sc.spawn(|| answer_calls(&tables, o.rate, origin, &stop));
        let phase = Instant::now();
        let mut outcome = Ok(());
        for b in 0..o.blocks {
            let due = Duration::from_secs_f64(b as f64 * o.interval_ms / 1e3);
            if phase.elapsed() < due {
                std::thread::sleep(due - phase.elapsed());
            }
            let start = ms(origin.elapsed());
            match block_work(b + 1) {
                Ok((compile, install)) => work.push((start, ms(origin.elapsed()), compile, install)),
                Err(e) => {
                    outcome = Err(e);
                    break;
                }
            }
        }
        if outcome.is_ok() {
            std::thread::sleep(Duration::from_secs_f64((o.interval_ms / 1e3).min(2.0)));
        }
        stop.store(true, Ordering::Relaxed);
        let r = caller.join().unwrap();
        outcome.map(|_| r)
    })?;
    if let Some(e) = failure {
        return Err(e);
    }

    // Not timed: after an edited run, each table's last block is the block a whole compile of its cells gives.
    let mut edit_json = String::new();
    if let Some(edit) = o.edit {
        for (t, c) in tables.iter().zip(&compilers) {
            let block = t.fetch.block(last(t))?;
            let whole = c.hints(&block.cells);
            let matrix = rayon_fetch::Matrix::new(matrix_words(&c.pack(&whole)?, c.q), t.fetch.tuning.matrix);
            if matrix.words(0, matrix.len()) != block.matrix.words(0, block.matrix.len()) || t.fetch.hints_of(last(t)).is_some_and(|kept| kept != whole) {
                return Err("after the edits a table's last block is not the block its cells compile to".into());
            }
        }
        let parts = parts.lock().unwrap();
        edit_json = format!(
            "\"edit\":{:?},\"update\":{:?},\"editChecked\":true,\"hintBytes\":{},\"hintsMs\":{},\"packMs\":{},",
            match edit {
                Edit::Cells49 => "cells49",
                Edit::Mixed => "mixed",
                Edit::Row => "row",
                Edit::Dense => "dense",
            },
            if o.fast { "fast" } else { "full" },
            tables.iter().filter_map(|t| t.fetch.hints_kept()).map(|(_, bytes)| bytes).sum::<usize>(),
            stats(&parts.iter().map(|p| p.0).collect::<Vec<_>>()),
            stats(&parts.iter().map(|p| p.1).collect::<Vec<_>>()),
        );
    }

    let latency = |cs: &[&Call]| stats(&cs.iter().map(|c| c.end - c.due).collect::<Vec<_>>());
    let overlaps = |c: &Call| work.iter().any(|w| c.due < w.1 && c.end > w.0);
    let all: Vec<&Call> = calls.iter().collect();
    let during: Vec<&Call> = calls.iter().filter(|c| overlaps(c)).collect();
    let outside: Vec<&Call> = calls.iter().filter(|c| !overlaps(c)).collect();
    let work_ms: Vec<f64> = work.iter().map(|w| w.1 - w.0).collect();
    let shapes: Vec<String> = o.shapes.iter().map(|(r, c)| format!("{{\"rows\":{r},\"cols\":{c}}}")).collect();
    Ok(format!(
        "{{\"ok\":true,\"backend\":\"rayon\",{edit_json}\"simd\":{simd:?},\"set\":{:?},\"tables\":[{}],\"rates\":[{rate}],\"modes\":[\"rayon\"],\"blocks\":{},\
         \"intervalMs\":{},\"baselineS\":{},\"budgetMs\":{BUDGET_MS},\"goalMs\":{GOAL_MS},\"residentBytes\":{resident},\"callBytes\":{call_bytes},\
         \"rayonThreads\":{},\"logicalCpus\":{},\"poolThreads\":{},\"poolPriority\":{:?},\
         \"tuning\":{:?},\"runs\":[{{\"rate\":{rate},\"mode\":\"none\",\"issued\":{base_issued},\"calls\":{},\"answerLatencyMs\":{}}},\
         {{\"rate\":{rate},\"mode\":\"rayon\",\"blocks\":{},\"blockWorkMs\":{},\"compileMs\":{},\"uploadMs\":{},\"overBudget\":{},\"overGoal\":{},\
         \"issued\":{issued},\"calls\":{},\"answerLatencyMs\":{{\"all\":{},\"duringBlockWork\":{},\"outsideBlockWork\":{}}}}}]}}",
        o.set,
        shapes.join(","),
        o.blocks,
        o.interval_ms,
        o.baseline_s,
        rayon::current_num_threads(),
        logical_cpus(),
        o.pool_threads,
        priority.lock().unwrap().as_str(),
        tuning.label(),
        base.len(),
        latency(&base.iter().collect::<Vec<_>>()),
        work.len(),
        stats(&work_ms),
        stats(&work.iter().map(|w| w.2).collect::<Vec<_>>()),
        stats(&work.iter().map(|w| w.3).collect::<Vec<_>>()),
        work_ms.iter().filter(|&&x| x > BUDGET_MS).count(),
        work_ms.iter().filter(|&&x| x > GOAL_MS).count(),
        calls.len(),
        latency(&all),
        latency(&during),
        latency(&outside),
        rate = o.rate,
    ))
}

fn main() {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let mut take = |name: &str| -> Option<String> {
        let i = args.iter().position(|a| a == name)?;
        let v = args.get(i + 1).cloned();
        args.drain(i..(i + 2).min(args.len()));
        v
    };
    let number = |v: Option<String>, default: f64| v.map_or(default, |x| x.parse().expect("a number"));
    let set = take("--set").unwrap_or_else(|| "custom".into());
    let rate = number(take("--rate"), 2.0);
    let blocks = number(take("--blocks"), 30.0) as usize;
    let interval_ms = number(take("--interval-ms"), 6000.0);
    let baseline_s = number(take("--baseline-s"), 20.0);
    let pool_threads = number(take("--pool-threads"), (logical_cpus() / 2).max(1) as f64) as usize;
    let edit = take("--edit").map(|e| match e.as_str() {
        "cells49" => Edit::Cells49,
        "mixed" => Edit::Mixed,
        "row" => Edit::Row,
        "dense" => Edit::Dense,
        _ => panic!("--edit is cells49, mixed, row or dense"),
    });
    let fast = match take("--update").as_deref() {
        None | Some("full") => false,
        Some("fast") => true,
        _ => panic!("--update is full or fast"),
    };
    if args.len() != 1 {
        eprintln!("usage: rayon_budget <ROWSxCOLS,...> [--set NAME] [--rate 2] [--blocks 30] [--interval-ms 6000] [--baseline-s 20] [--pool-threads N] [--edit cells49|mixed|row|dense] [--update full|fast]");
        std::process::exit(2);
    }
    let shapes: Vec<(usize, usize)> = args[0]
        .split(',')
        .map(|x| {
            let (r, c) = x.to_lowercase().split_once('x').map(|(r, c)| (r.parse().unwrap(), c.parse().unwrap())).expect("ROWSxCOLS");
            (r, c)
        })
        .collect();
    let o = Options { edit, fast, shapes, set, rate, blocks, interval_ms, baseline_s, pool_threads };
    match run(&o) {
        Ok(line) => println!("{line}"),
        Err(e) => {
            println!("{{\"ok\":false,\"backend\":\"rayon\",\"set\":{:?},\"doesNotFit\":false,\"error\":{e:?}}}", o.set);
            std::process::exit(1);
        }
    }
}
