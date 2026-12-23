//! A whole answer on the CPU alone with this benchmark's own fetch on a Rayon pool (`rayon_fetch`): the first pass
//! for all the requests of a call in one pass over the cells, and the packing of every column block in one pass
//! over the compiled matrices. `cpu_fetch` is the other CPU path: upstream's `NativeServer::respond`, one request
//! after another.
//!
//!   rayon_fetch <rows> <cols> [runs] [--expect DIR] [--sweep] [--throughput SECONDS] [--threads N]
//!   rayon_fetch <rows> <cols> --ways all|WAY,... [--calls 1,2,4,8,16,32] [--rounds N] [--group MS] [--load SECONDS]
//!     [--load-rounds N] [--callers N] [--probe] [--no-write-check] [--threads N]
//!
//! The table and the 32 requests are those of `cpu_fetch` for the shape (the same xorshift cells, setup and
//! requests). Checked before any timing, each against upstream's result; a difference ends the program with exit
//! code 1:
//!
//! - the answers to a call of 32, of 1 and of 5, byte for byte with `NativeServer::respond`'s (and with `DIR/answers.bin`, which `cpu_fetch --dump DIR` wrote, when
//!   `--expect DIR` is given);
//! - the first pass alone and the packing product alone, unrounded, with upstream's `PreparedU16Query::dot` and
//!   `NativePreprocessed::prepare_pack`;
//! - after `write_block` of a changed column block (its cells and the matrix the CPU compiled), the answers of a
//!   table built whole by upstream with those cells; after the original block is installed back, the first answers
//!   again.
//!
//! Prints one JSON line in the shape of `cuda_fetch_native`'s, with `backend: "rayon"`: the table's bytes in memory
//! and those of a call's buffers, one changed column block copied in (`writeBlockMs`) and installed from buffers
//! handed over (`installMs`), and for calls of 1 and 32 requests (`calls`) the wall time of the whole answer (min,
//! median, max of `runs`, default 9, after a warm-up call) with the medians of its parts: `scanMs` (the first pass),
//! `packMs` (the packing and the rounding), `parseMs`, `hashMs` (the SHA-256 of the requests, which runs beside the
//! two passes) and `serializeMs`.
//!
//! `--throughput SECONDS` adds the calls answered per second (`throughput`): for calls of 1 and of 32, callers that
//! each send their next call when their last one is answered, for SECONDS, with 1, 2, 4, 8 and 16 callers (stopping
//! at a number that is a tenth slower than the best). Every caller's tiles share Rayon's pool.
//!
//! `--sweep` times the tilings a call of 32 can have on this CPU, checks every one's answers, lists them on
//! standard error and reports the fastest as `best` (a value for `IPIR_RAYON_FETCH`). `--threads N` sizes Rayon's pool (default: all logical cores).
//!
//! `--ways` compares, in one process and by turns, the ways the packing can read the compiled matrices, and upstream's
//! whole answer (`all`: those this CPU can run):
//!
//! | Way | `IPIR_RAYON_FETCH` | |
//! |---|---|---|
//! | `one-pass` | `matrix=27,pack=tile` | a bit-packed tile unpacked one entry at a time |
//! | `cells-once` | `pack=each` | the cells read once for the call, the packing by upstream's product, one request after another |
//! | `unpack-8` | `matrix=27,pack=tile8` | as `one-pass`, unpacked eight entries at a time |
//! | `words` | `matrix=32,pack=tile` | one pass on 32-bit words |
//! | `direct` | `matrix=27,pack=direct` | one pass on the packed entries where they are |
//! | `upstream` | | `NativeServer::respond`, one request after another |
//!
//! Every way passes the checks above first (`--no-write-check` leaves out the changed column block, whose table
//! upstream has to build again: for a timed run after one that made the check). Then, for each number of requests in
//! `--calls`, `--rounds` rounds (default 5): each way in turn makes one call whose answers are checked, then calls for
//! about `--group` ms (default 80, at least 2 calls), checked as well. Reported per way and call size (`calls`): the
//! wall time of a call (min, median, max), the processor time of a call over the whole process (`cpuMs`: the median
//! of the rounds, and the lowest and highest), and the medians of the two passes. `--load SECONDS` then gives the
//! calls a second, and the processor time of a call, with `--callers` callers (default 8) that each send their next
//! call when their last one is answered, `--load-rounds` times (default 2), the ways by turns (`load`). `--probe` adds what the
//! ways are made of: the time to unpack an entry on one thread from the cache, and the rate at which 1, 2, 4, …
//! threads read the packed matrices.
#[path = "../packing.rs"]
mod packing;
#[path = "../rayon_fetch.rs"]
#[allow(dead_code)]
mod rayon_fetch;

use ipir_bench::*;
use ipir_sp::native::NativeServer;
use packing::{for_packing_blocks, matrix_words};
use rayon::prelude::*;
use rayon_fetch::{host_matrix_bits, unpack27, unpack27_eight, Block, CallTiming, CpuTuning, Matrix, Pack, PassTiming, RayonFetch, KEY_WORDS, PACKED_BITS};
use reinspiring::native::NativeKeys;
use reinspiring::native_kernel::PreparedU16Query;
use std::sync::Arc;
use std::time::Instant;

fn median(xs: &[f64]) -> f64 {
    let mut s = xs.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = s.len();
    if n % 2 == 1 { s[n / 2] } else { (s[n / 2 - 1] + s[n / 2]) / 2.0 }
}

struct Shape {
    rows: usize,
    cols: usize,
}

fn fail(s: &Shape, stage: &str, error: &str) -> ! {
    println!("{{\"ok\":false,\"backend\":\"rayon\",\"rows\":{},\"cols\":{},\"stage\":\"{stage}\",\"doesNotFit\":false,\"error\":{:?}}}", s.rows, s.cols, error);
    std::process::exit(1);
}

/// `bits` bits of `bytes` from bit `offset`, one bit at a time: the reference reader, apart from the fast one the
/// fetch uses.
fn slow_bits(bytes: &[u8], offset: usize, bits: usize) -> u64 {
    (0..bits).fold(0u64, |v, i| v | (u64::from((bytes[(offset + i) >> 3] >> ((offset + i) & 7)) & 1) << i))
}

/// A table built whole by upstream, and its answers, one per request.
fn cpu_answers(s: &Shape, cells: &[u16], requests: &[u8], each: usize) -> (NativeServer, Vec<Vec<u8>>) {
    let server = match NativeServer::build_with_concurrency(setup_cols(s.rows, s.cols), cells.to_vec(), 1) {
        Ok(x) => x,
        Err(e) => fail(s, "building the table", &format!("{e:?}")),
    };
    let answers = requests.chunks_exact(each).map(|r| server.respond(r).unwrap().0).collect();
    (server, answers)
}

/// The changed column block of the write check: which, its new cells and its compiled matrix, and upstream's answers
/// for the table with it.
struct Changed {
    k: usize,
    cells: Vec<u16>,
    matrix: Vec<i32>,
    expected: Vec<Vec<u8>>,
}

/// The shape's table and requests, and upstream's results for them: what a way of answering has to equal.
struct Known {
    s: Shape,
    each: usize,
    cells: Vec<u16>,
    matrices: Vec<Vec<i32>>,
    requests: Vec<u8>,
    expected: Vec<Vec<u8>>,
    /// Upstream's first pass and packing product of every request, unrounded: `[request][column]`.
    first: Vec<u64>,
    packing: Vec<u64>,
    changed: Option<Changed>,
}

impl Known {
    fn answer(&self, table: &RayonFetch, count: usize, stage: &str) -> (Vec<Vec<u8>>, CallTiming) {
        table.respond(&self.requests[..count * self.each], count).unwrap_or_else(|e| fail(&self.s, stage, &e))
    }

    /// Ends the program when `got` is not `want`.
    fn must(&self, got: &[Vec<u8>], want: &[Vec<u8>], stage: &str) {
        let equal = got.iter().zip(want).filter(|(a, b)| a == b).count();
        if equal != want.len() || got.len() != want.len() {
            fail(&self.s, stage, &format!("{equal} of {} answers equal", want.len()));
        }
    }

    /// Every check of the program's head on `table`; `way` names it in a failure. Gives the times to copy the
    /// changed block in and to install the first one back.
    fn check(&self, table: &RayonFetch, way: &str) -> (Vec<f64>, f64) {
        let (s, each, cols) = (&self.s, self.each, self.s.cols);
        for count in [32usize, 1, 5] {
            self.must(&self.answer(table, count, "answering").0, &self.expected[..count], &format!("{way}: comparing a call of {count} with the CPU's answers"));
        }
        for count in [32usize, 1, 5] {
            let first = table.first_pass(&self.requests[..count * each], count).unwrap_or_else(|e| fail(s, "the first pass alone", &e));
            if first != self.first[..count * cols] {
                fail(s, &format!("{way}: comparing the first pass with the CPU's"), &format!("a call of {count}: the unrounded sums differ"));
            }
            let packing = table.packing_product(&self.requests[..count * each], count).unwrap_or_else(|e| fail(s, "the packing alone", &e));
            if packing != self.packing[..count * cols] {
                fail(s, &format!("{way}: comparing the packing product with the CPU's"), &format!("a call of {count}: the unrounded products differ"));
            }
        }
        let Some(changed) = &self.changed else { return (Vec::new(), 0.0) };
        let mut write = Vec::new();
        for _ in 0..3 {
            let w = table.write_block(changed.k, &changed.cells, &changed.matrix).unwrap_or_else(|e| fail(s, "writing a column block", &e));
            write.push(w.copy + w.layout);
        }
        self.must(&self.answer(table, 32, "answering").0, &changed.expected, &format!("{way}: comparing the answers after write_block with the CPU's"));
        // The original block back, from buffers handed over: nothing is copied.
        let range = changed.k * BLOCK_COLS * s.rows..(changed.k + 1) * BLOCK_COLS * s.rows;
        let original = Arc::new(Block::new(self.cells[range].to_vec(), self.matrices[changed.k].clone(), &table.tuning));
        let t = Instant::now();
        table.install_block(changed.k, original).unwrap_or_else(|e| fail(s, "installing a column block", &e));
        let install_ms = ms(t.elapsed());
        self.must(&self.answer(table, 32, "answering").0, &self.expected, &format!("{way}: comparing the answers after the block was installed back"));
        (write, install_ms)
    }
}

fn main() {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let mut value = |name: &str| -> Option<String> {
        let i = args.iter().position(|a| a == name)?;
        let v = args[i + 1].clone();
        args.drain(i..i + 2);
        Some(v)
    };
    let expect = value("--expect");
    let throughput_s: Option<f64> = value("--throughput").map(|v| v.parse().unwrap());
    let threads: Option<usize> = value("--threads").map(|v| v.parse().unwrap());
    let ways = value("--ways");
    let number = |v: Option<String>, default: f64| v.map_or(default, |v| v.parse().unwrap());
    let counts: Vec<usize> = value("--calls").map_or(vec![1, 2, 4, 8, 16, 32], |v| v.split(',').map(|n| n.parse().unwrap()).collect());
    let plan = Plan {
        rounds: number(value("--rounds"), 5.0) as usize,
        group_ms: number(value("--group"), 80.0),
        load_s: number(value("--load"), 0.0),
        load_rounds: number(value("--load-rounds"), 2.0) as usize,
        callers: number(value("--callers"), 8.0) as usize,
        counts,
    };
    let mut flag = |name: &str| args.iter().position(|a| a == name).map(|i| args.remove(i)).is_some();
    let (sweep, probe, no_write_check) = (flag("--sweep"), flag("--probe"), flag("--no-write-check"));
    if args.len() < 2 {
        eprintln!("usage: rayon_fetch <rows> <cols> [runs] [--expect DIR] [--sweep] [--throughput SECONDS] [--threads N]");
        eprintln!("       rayon_fetch <rows> <cols> --ways all|WAY,... [--calls 1,2,4,8,16,32] [--rounds N] [--group MS] [--load SECONDS]");
        eprintln!("         [--load-rounds N] [--callers N] [--probe] [--no-write-check] [--threads N]");
        std::process::exit(2);
    }
    if let Some(n) = threads {
        rayon::ThreadPoolBuilder::new().num_threads(n).build_global().unwrap();
    }
    let rows: usize = args[0].parse().unwrap();
    let cols: usize = args[1].parse().unwrap();
    let runs: usize = args.get(2).map_or(9, |x| x.parse().unwrap());
    let s = Shape { rows, cols };
    let blocks = cols / BLOCK_COLS;
    let tuning = CpuTuning::from_env().unwrap_or_else(|e| fail(&s, "reading IPIR_RAYON_FETCH", &e));

    let mut rng = Xorshift::new(0x5eed ^ rows as u32 ^ cols as u32);
    let cells = xorshift_cells(rows, cols, &mut rng);
    let setup = setup_cols(rows, cols);
    let id = setup.id();
    let q = setup.profile().packing().q();
    let each = request_bytes(rows);
    let requests = synthetic_requests(each, 32, &id, &mut rng);

    // Upstream's answers: what this path has to equal.
    let t = Instant::now();
    let (server, expected) = cpu_answers(&s, &cells, &requests, each);
    // Only `--ways` times upstream's table.
    let server = ways.is_some().then_some(server);
    let build_ms = ms(t.elapsed());
    if let Some(dir) = &expect {
        let dumped = std::fs::read(format!("{dir}/answers.bin")).unwrap();
        if dumped != expected.concat() {
            fail(&s, "comparing with the dumped CPU answers", "the answers differ from cpu_fetch's");
        }
    }

    // The requests' words, read apart from the fetch's own reader.
    let key_words: Vec<Vec<u64>> =
        requests.chunks_exact(each).map(|r| (0..KEY_WORDS).map(|i| slow_bits(r, 36 * 8 + i * 54, 54)).collect()).collect();
    let selection = 36 * 8 + KEY_WORDS * 54;
    let query_words: Vec<Vec<u64>> =
        requests.chunks_exact(each).map(|r| (0..rows).map(|i| slow_bits(r, selection + i * 49, 49) << 5).collect()).collect();

    // Each block's compiled matrix, and upstream's packing product of every request with it.
    let keys: Vec<NativeKeys> = key_words.iter().map(|w| NativeKeys::from_kg_words(setup.packing_setup(), w).unwrap()).collect();
    let mut matrices: Vec<Vec<i32>> = Vec::with_capacity(blocks);
    let mut cpu_packing = vec![0u64; 32 * cols];
    let zeros = vec![0u64; BLOCK_COLS];
    for_packing_blocks(&setup, &cells, |k, pre| {
        matrices.push(matrix_words(&pre, q));
        for (g, key) in keys.iter().enumerate() {
            let prepared = pre.prepare_keys(key).unwrap();
            let body = pre.prepare_pack(&prepared).unwrap().finish_two_mask(&zeros).unwrap();
            cpu_packing[g * cols + k * BLOCK_COLS..g * cols + (k + 1) * BLOCK_COLS].copy_from_slice(body.rows().2);
        }
    });
    // Upstream's first pass of every request.
    let mut cpu_first = vec![0u64; 32 * cols];
    for (g, words) in query_words.iter().enumerate() {
        let query = PreparedU16Query::new(words, q).unwrap();
        cpu_first[g * cols..(g + 1) * cols].par_iter_mut().zip(cells.par_chunks_exact(rows)).for_each(|(out, col)| *out = query.dot(col));
    }

    // A changed column block: new cells for one block, upstream's answers for the table with them.
    let changed = (!no_write_check).then(|| {
        let k = blocks / 2;
        let range = k * BLOCK_COLS * rows..(k + 1) * BLOCK_COLS * rows;
        let mut changed_cells = cells.clone();
        for c in &mut changed_cells[range.clone()] {
            *c = rng.next() as u16;
        }
        let changed_expected = cpu_answers(&s, &changed_cells, &requests, each).1;
        if changed_expected == expected {
            fail(&s, "changing a column block", "the changed block left the answers the same");
        }
        let mut matrix = Vec::new();
        for_packing_blocks(&setup, &changed_cells[range.clone()], |_, pre| matrix = matrix_words(&pre, q));
        Changed { k, cells: changed_cells[range].to_vec(), matrix, expected: changed_expected }
    });
    let known = Known { s, each, cells, matrices, requests, expected, first: cpu_first, packing: cpu_packing, changed };
    if let (Some(names), Some(server)) = (&ways, &server) {
        println!("{}", compare_ways(&known, names, tuning, id, server, &plan, probe));
        return;
    }

    let t = Instant::now();
    let mut table = RayonFetch::new(rows, cols, id, tuning, &known.cells, &known.matrices).unwrap_or_else(|e| fail(&known.s, "copying the table", &e));
    let upload_ms = ms(t.elapsed());
    // Equality, before any timing.
    let (write, install_ms) = known.check(&table, "rayon");
    let Known { s, requests, expected, .. } = &known;
    let answer = |table: &RayonFetch, count: usize, stage: &str| known.answer(table, count, stage);
    let must = |got: &[Vec<u8>], want: &[Vec<u8>], stage: &str| known.must(got, want, stage);

    let mut best = String::new();
    if sweep {
        best = run_sweep(s, &mut table, requests, each, expected);
        for count in [32usize, 1, 5] {
            must(&answer(&table, count, "answering").0, &expected[..count], "comparing a call with the swept tuning with the CPU's answers");
        }
    }

    // The times: a call of 1 and a call of 32.
    let mut calls = Vec::new();
    for count in [1usize, 32] {
        answer(&table, count, "answering");
        let mut t: Vec<CallTiming> = Vec::new();
        for _ in 0..runs {
            let (got, timing) = answer(&table, count, "answering");
            must(&got, &expected[..count], "comparing a timed call with the CPU's answers");
            t.push(timing);
        }
        let of = |f: fn(&CallTiming) -> f64| median(&t.iter().map(f).collect::<Vec<_>>());
        let wall: Vec<f64> = t.iter().map(|x| x.wall).collect();
        calls.push(format!(
            "\"{count}\":{{\"wallMs\":{{\"min\":{:.3},\"median\":{:.3},\"max\":{:.3}}},\"kernelMs\":{:.3},\"scanMs\":{:.3},\"packMs\":{:.3},\
             \"parseMs\":{:.3},\"hashMs\":{:.3},\"serializeMs\":{:.3}}}",
            wall.iter().cloned().fold(f64::INFINITY, f64::min),
            median(&wall),
            wall.iter().cloned().fold(0.0, f64::max),
            of(|x| x.device),
            of(|x| x.scan),
            of(|x| x.pack),
            of(|x| x.parse),
            of(|x| x.hash),
            of(|x| x.serialize),
        ));
    }
    let throughput = throughput_s.map_or(String::new(), |seconds| {
        let line = throughput_json(seconds, &CALLERS, &mut |count, callers| {
            calls_per_second(callers, seconds, &|| table.respond(&requests[..count * each], count).map(|_| ()))
        });
        format!("{},", line.unwrap_or_else(|e| fail(s, "measuring the calls per second", &e)))
    });
    println!(
        "{{\"ok\":true,\"backend\":\"rayon\",\"simd\":{:?},\"rows\":{rows},\"cols\":{cols},\"cells\":{},\"colBlocks\":{blocks},\
         \"tableBytes\":{},\"residentBytes\":{},\"callBytes\":{},\"rayonThreads\":{},\"logicalCpus\":{},\"tuning\":{:?},\"matrixStorage\":{:?},\"buildMs\":{build_ms:.2},\
         \"uploadMs\":{upload_ms:.2},\"writeBlockMs\":{:.3},\"installMs\":{install_ms:.4},\
         \"runs\":{runs},\"answersEqual\":32,\"comparedWithDump\":{},\"checked\":[\"answers of a call of 32, of 1 and of 5\",\"first pass unrounded\",\
         \"packing product unrounded\",\"write_block of a changed block\",\"block installed back\"],\
         {}{}\"calls\":{{{}}}}}",
        table.simd.label(),
        rows * cols,
        rows * cols * 2,
        table.resident_bytes(),
        table.call_bytes(32),
        rayon::current_num_threads(),
        logical_cpus(),
        table.tuning.label(),
        table.matrix_storage(),
        median(&write),
        expect.is_some(),
        best,
        throughput,
        calls.join(","),
    );
}

/// What `--ways` measures (the program's head says how).
struct Plan {
    counts: Vec<usize>,
    rounds: usize,
    group_ms: f64,
    load_s: f64,
    load_rounds: usize,
    callers: usize,
}

/// The processor time this process has used, all its threads together, in milliseconds.
fn cpu_ms() -> f64 {
    let mut t = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: `t` is a timespec to write to.
    assert_eq!(unsafe { libc::clock_gettime(libc::CLOCK_PROCESS_CPUTIME_ID, &mut t) }, 0, "the process's processor time");
    t.tv_sec as f64 * 1e3 + t.tv_nsec as f64 / 1e6
}

/// `"min":…,"median":…,"max":…` of `xs`.
fn spread(xs: &[f64]) -> String {
    let (low, high) = xs.iter().fold((f64::INFINITY, 0.0f64), |(l, h), &x| (l.min(x), h.max(x)));
    format!("{{\"min\":{low:.3},\"median\":{:.3},\"max\":{high:.3}}}", median(xs))
}

/// One way of answering a call: a table and its tuning, or upstream's.
struct Way {
    name: &'static str,
    /// The table it reads, by its place in the list of tables, and how; `None` for upstream's.
    on: Option<(usize, CpuTuning)>,
}

/// `--ways`: every way checked, then timed by turns. Returns the JSON line.
fn compare_ways(known: &Known, names: &str, base: CpuTuning, id: [u8; 32], server: &NativeServer, plan: &Plan, probe: bool) -> String {
    let (s, each) = (&known.s, known.each);
    let packed = host_matrix_bits() == PACKED_BITS;
    // The ways this CPU can run. `one-pass`, `unpack-8` and `direct` read one table; the others keep the matrix apart.
    let mut list: Vec<(&'static str, Option<CpuTuning>)> = Vec::new();
    if packed {
        list.push(("one-pass", Some(CpuTuning { matrix: PACKED_BITS, pack: Pack::Tile, ..base })));
    }
    list.push(("cells-once", Some(CpuTuning { matrix: host_matrix_bits(), pack: Pack::Each, ..base })));
    if packed {
        list.push(("unpack-8", Some(CpuTuning { matrix: PACKED_BITS, pack: Pack::Tile8, ..base })));
    }
    list.push(("words", Some(CpuTuning { matrix: 32, pack: Pack::Tile, ..base })));
    if packed {
        list.push(("direct", Some(CpuTuning { matrix: PACKED_BITS, pack: Pack::Direct, ..base })));
    }
    list.push(("upstream", None));
    if names != "all" {
        let wanted: Vec<&str> = names.split(',').collect();
        if let Some(unknown) = wanted.iter().find(|w| !list.iter().any(|(name, _)| name == *w)) {
            fail(s, "reading --ways", &format!("`{unknown}` is not a way this CPU can run"));
        }
        list.retain(|(name, _)| wanted.contains(name));
    }
    let mut tables: Vec<RayonFetch> = Vec::new();
    let ways: Vec<Way> = list
        .into_iter()
        .map(|(name, tuning)| {
            let on = tuning.map(|t| {
                let storage = |t: &CpuTuning| (t.matrix, t.pack == Pack::Each);
                let at = tables.iter().position(|x| storage(&x.tuning) == storage(&t)).unwrap_or_else(|| {
                    tables.push(RayonFetch::new(s.rows, s.cols, id, t, &known.cells, &known.matrices).unwrap_or_else(|e| fail(s, "copying the table", &e)));
                    tables.len() - 1
                });
                (at, t)
            });
            Way { name, on }
        })
        .collect();
    // Equality, before any timing.
    for way in &ways {
        if let Some((at, t)) = way.on {
            tables[at].tuning = t;
            known.check(&tables[at], way.name);
            eprintln!("{}: equal", way.name);
        }
    }

    // A call: its answers, and the time of its two passes.
    let upstream = |count: usize| -> Result<(Vec<Vec<u8>>, f64, f64), String> {
        let (mut answers, mut scan, mut pack) = (Vec::with_capacity(count), 0.0, 0.0);
        for r in known.requests[..count * each].chunks_exact(each) {
            let (a, t) = server.respond(r).map_err(|e| format!("{e:?}"))?;
            answers.push(a);
            scan += ms(t.matrix_vector);
            pack += ms(t.packing);
        }
        Ok((answers, scan, pack))
    };
    let call = |tables: &[RayonFetch], way: &Way, count: usize| -> Result<(Vec<Vec<u8>>, f64, f64), String> {
        match way.on {
            Some((at, _)) => tables[at].respond(&known.requests[..count * each], count).map(|(a, t)| (a, t.scan, t.pack)),
            None => upstream(count),
        }
    };
    #[derive(Clone, Default)]
    struct Times {
        wall: Vec<f64>,
        scan: Vec<f64>,
        pack: Vec<f64>,
        cpu: Vec<f64>,
        rate: Vec<f64>,
        load_cpu: Vec<f64>,
    }
    let n = ways.len();
    let mut times = vec![vec![Times::default(); plan.counts.len()]; n];
    for (c, &count) in plan.counts.iter().enumerate() {
        for i in 0..plan.rounds * n {
            // Another way first in every round.
            let w = (i + i / n) % n;
            let way = &ways[w];
            if let Some((at, t)) = way.on {
                tables[at].tuning = t;
            }
            let stage = format!("{}: a call of {count}", way.name);
            let run = || call(&tables, way, count).unwrap_or_else(|e| fail(s, &stage, &e));
            let t = Instant::now();
            known.must(&run().0, &known.expected[..count], &stage);
            let calls = (plan.group_ms / ms(t.elapsed())).ceil().clamp(2.0, 200.0) as usize;
            let mut answers = Vec::with_capacity(calls);
            let x = &mut times[w][c];
            let cpu = cpu_ms();
            for _ in 0..calls {
                let t = Instant::now();
                let (a, scan, pack) = run();
                x.wall.push(ms(t.elapsed()));
                x.scan.push(scan);
                x.pack.push(pack);
                answers.push(a);
            }
            x.cpu.push((cpu_ms() - cpu) / calls as f64);
            answers.iter().for_each(|a| known.must(a, &known.expected[..count], &stage));
        }
        let line = |times: &[Vec<Times>], f: fn(&Times) -> &Vec<f64>| ways.iter().zip(times).map(|(w, t)| format!("{} {:.1}", w.name, median(f(&t[c])))).collect::<Vec<_>>().join(", ");
        eprintln!("call of {count}: wall ms: {}; processor ms: {}", line(&times, |t| &t.wall), line(&times, |t| &t.cpu));
        if plan.load_s > 0.0 {
            for i in 0..plan.load_rounds * n {
                let w = (i + i / n) % n;
                let way = &ways[w];
                if let Some((at, t)) = way.on {
                    tables[at].tuning = t;
                }
                let (t, cpu) = (Instant::now(), cpu_ms());
                let rate = calls_per_second(plan.callers, plan.load_s, &|| call(&tables, way, count).map(|_| ())).unwrap_or_else(|e| fail(s, "measuring the calls per second", &e));
                times[w][c].load_cpu.push((cpu_ms() - cpu) / (rate * t.elapsed().as_secs_f64()));
                times[w][c].rate.push(rate);
            }
            eprintln!("call of {count}, {} callers: calls a second: {}; processor ms: {}", plan.callers, line(&times, |t| &t.rate), line(&times, |t| &t.load_cpu));
        }
    }
    let list = |xs: &[f64]| xs.iter().map(|x| format!("{x:.2}")).collect::<Vec<_>>().join(",");
    let of_way = |(way, times): (&Way, &Vec<Times>)| {
        let (tuning, storage, bytes) = match way.on {
            Some((at, t)) => (t.label(), tables[at].matrix_storage(), tables[at].resident_bytes()),
            None => (String::new(), server.matrix_storage()[0].label(), server.database_bytes() + server.coefficient_bytes()),
        };
        let calls = plan.counts.iter().zip(times).map(|(count, t)| {
            format!("\"{count}\":{{\"calls\":{},\"wallMs\":{},\"cpuMs\":{},\"scanMs\":{:.3},\"packMs\":{:.3}}}", t.wall.len(), spread(&t.wall), spread(&t.cpu), median(&t.scan), median(&t.pack))
        });
        let mut out = format!("\"{}\":{{\"tuning\":{tuning:?},\"matrixStorage\":{storage:?},\"tableBytes\":{bytes},\"calls\":{{{}}}", way.name, calls.collect::<Vec<_>>().join(","));
        if plan.load_s > 0.0 {
            let load = plan.counts.iter().zip(times).map(|(count, t)| {
                format!("\"{count}\":{{\"callsPerSecond\":{:.2},\"cpuMs\":{:.3},\"rounds\":[{}]}}", median(&t.rate), median(&t.load_cpu), list(&t.rate))
            });
            out += &format!(",\"load\":{{{}}}", load.collect::<Vec<_>>().join(","));
        }
        out + "}"
    };
    format!(
        "{{\"ok\":true,\"backend\":\"rayon\",\"mode\":\"ways\",\"simd\":{:?},\"rows\":{},\"cols\":{},\"colBlocks\":{},\"rayonThreads\":{},\"logicalCpus\":{},\"hostMatrixBits\":{},\
         \"rounds\":{},\"loadSeconds\":{},\"loadCallers\":{},\"checked\":[\"answers of a call of 32, of 1 and of 5\",\"first pass unrounded\",\"packing product unrounded\"{}],{}\
         \"ways\":{{{}}}}}",
        rayon_fetch::Simd::detect().label(),
        s.rows,
        s.cols,
        s.cols / BLOCK_COLS,
        rayon::current_num_threads(),
        logical_cpus(),
        host_matrix_bits(),
        plan.rounds,
        plan.load_s,
        plan.callers,
        if known.changed.is_some() { ",\"write_block of a changed block\",\"block installed back\"" } else { "" },
        if probe { format!("\"probe\":{},", run_probe(known)) } else { String::new() },
        ways.iter().zip(&times).map(of_way).collect::<Vec<_>>().join(","),
    )
}

/// What the ways are made of. `unpackNs`: the time to unpack one entry on one thread, from a tile of 16 rows that stays
/// in its cache. `readGBs`: the rate at which 1, 2, 4, … threads read the shape's packed matrices, over and over.
fn run_probe(known: &Known) -> String {
    let packed: Vec<Vec<u8>> = known
        .matrices
        .iter()
        .map(|m| match Matrix::new(m.clone(), PACKED_BITS) {
            Matrix::Packed27(bytes) => bytes,
            _ => fail(&known.s, "the probe", "a matrix entry outside 27 bits"),
        })
        .collect();
    let mut out = vec![0i32; 16 * KEY_WORDS];
    let mut unpack = |f: fn(&[u8], usize, &mut [i32])| -> f64 {
        let xs: Vec<f64> = (0..5)
            .map(|_| {
                let t = Instant::now();
                for _ in 0..100 {
                    f(std::hint::black_box(&packed[0]), 0, &mut out);
                    std::hint::black_box(&mut out);
                }
                ms(t.elapsed()) * 1e6 / (100 * out.len()) as f64
            })
            .collect();
        median(&xs)
    };
    let one = unpack(unpack27);
    let eight = (host_matrix_bits() == PACKED_BITS).then(|| unpack(unpack27_eight));
    let bytes: usize = packed.iter().map(Vec::len).sum();
    let read = |threads: usize| -> f64 {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        let once = || {
            let t = Instant::now();
            let sum: u64 = pool.install(|| {
                packed.par_iter().flat_map(|m| m.par_chunks(1 << 18)).map(|c| c.chunks_exact(8).fold(0u64, |a, w| a ^ u64::from_le_bytes(w.try_into().unwrap()))).reduce(|| 0, |a, b| a ^ b)
            });
            std::hint::black_box(sum);
            bytes as f64 / t.elapsed().as_secs_f64() / 1e9
        };
        once();
        median(&(0..7).map(|_| once()).collect::<Vec<_>>())
    };
    let rates: Vec<String> = (0..).map(|i| 1usize << i).take_while(|&t| t <= rayon::current_num_threads()).map(|t| format!("\"{t}\":{:.1}", read(t))).collect();
    format!(
        "{{\"unpackNs\":{{\"one\":{one:.3},\"eight\":{}}},\"matrixBytes\":{bytes},\"readGBs\":{{{}}}}}",
        eight.map_or("null".into(), |x| format!("{x:.3}")),
        rates.join(",")
    )
}

/// Times the tilings of a call of 32; every one's answers are checked. Leaves the table on the fastest and returns
/// `"best":"...","sweep":{...},`. Also times a call of 1 with that tiling and with whole columns.
fn run_sweep(s: &Shape, table: &mut RayonFetch, requests: &[u8], each: usize, expected: &[Vec<u8>]) -> String {
    let base = table.tuning;
    // One pass's time for a tuning: the median of five calls after a warm-up.
    let mut time = |t: CpuTuning, count: usize, stage: fn(&PassTiming) -> f64| -> f64 {
        table.tuning = t;
        let mut xs = Vec::new();
        for i in 0..6 {
            let (got, timing) = table.time_passes(&requests[..count * each], count).unwrap_or_else(|e| fail(s, "the sweep", &format!("{}: {e}", t.label())));
            if got.iter().zip(expected).filter(|(a, b)| a == b).count() != count {
                fail(s, "the sweep", &format!("{}: the answers differ from the CPU's", t.label()));
            }
            if i > 0 {
                xs.push(stage(&timing));
            }
        }
        median(&xs)
    };
    let bands = [1usize, 4, 8, 16, 32, 64];
    let mut scan = (f64::INFINITY, base);
    for band in bands {
        for seg in [256usize, 512, 1024, 2048, 4096, 0] {
            if seg >= s.rows {
                continue;
            }
            let t = CpuTuning { band, seg, ..base };
            let x = time(t, 32, |p| p.scan);
            eprintln!("sweep scan 32: band={band} seg={seg}: {x:.3} ms");
            if x < scan.0 {
                scan = (x, t);
            }
        }
    }
    let mut pack = (f64::INFINITY, base);
    for pband in bands {
        for pseg in [256usize, 512, 1024, 2048, 0] {
            let t = CpuTuning { pband, pseg, ..base };
            let x = time(t, 32, |p| p.pack);
            eprintln!("sweep pack 32: pband={pband} pseg={pseg}: {x:.3} ms");
            if x < pack.0 {
                pack = (x, t);
            }
        }
    }
    let best = CpuTuning { band: scan.1.band, seg: scan.1.seg, pband: pack.1.pband, pseg: pack.1.pseg, ..base };
    let one = time(best, 1, |p| p.scan + p.pack);
    let whole = time(CpuTuning { seg: 0, pseg: 0, ..best }, 1, |p| p.scan + p.pack);
    eprintln!("sweep call of 1: {one:.3} ms with the best tiling, {whole:.3} ms with whole columns");
    table.tuning = best;
    format!(
        "\"best\":{:?},\"sweep\":{{\"scan32Ms\":{:.3},\"pack32Ms\":{:.3},\"passes1Ms\":{one:.3},\"passes1WholeColumnsMs\":{whole:.3}}},",
        best.label(),
        scan.0,
        pack.0
    )
}
