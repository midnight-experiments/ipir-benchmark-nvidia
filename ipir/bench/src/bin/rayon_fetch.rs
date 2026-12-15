//! A whole answer on the CPU alone with this benchmark's own fetch on a Rayon pool (`rayon_fetch`): the first pass
//! for all the requests of a call in one pass over the cells, and the packing of every column block in one pass
//! over the compiled matrices. `cpu_fetch` is the other CPU path: upstream's `NativeServer::respond`, one request
//! after another.
//!
//!   rayon_fetch <rows> <cols> [runs] [--expect DIR] [--sweep] [--throughput SECONDS] [--threads N]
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
#[path = "../packing.rs"]
mod packing;
#[path = "../rayon_fetch.rs"]
#[allow(dead_code)]
mod rayon_fetch;

use ipir_bench::*;
use ipir_sp::native::NativeServer;
use packing::{for_packing_blocks, matrix_words};
use rayon::prelude::*;
use rayon_fetch::{Block, CallTiming, CpuTuning, PassTiming, RayonFetch, KEY_WORDS};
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

/// The answers of a table built whole by upstream, one per request.
fn cpu_answers(s: &Shape, cells: &[u16], requests: &[u8], each: usize) -> Vec<Vec<u8>> {
    let server = match NativeServer::build_with_concurrency(setup_cols(s.rows, s.cols), cells.to_vec(), 1) {
        Ok(x) => x,
        Err(e) => fail(s, "building the table", &format!("{e:?}")),
    };
    requests.chunks_exact(each).map(|r| server.respond(r).unwrap().0).collect()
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
    let sweep = args.iter().position(|a| a == "--sweep").map(|i| args.remove(i)).is_some();
    if args.len() < 2 {
        eprintln!("usage: rayon_fetch <rows> <cols> [runs] [--expect DIR] [--sweep] [--throughput SECONDS] [--threads N]");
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
    let expected = cpu_answers(&s, &cells, &requests, each);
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

    let t = Instant::now();
    let mut table = RayonFetch::new(rows, cols, id, tuning, &cells, &matrices).unwrap_or_else(|e| fail(&s, "copying the table", &e));
    let upload_ms = ms(t.elapsed());

    // Equality, before any timing.
    let answer = |table: &RayonFetch, count: usize, stage: &str| -> (Vec<Vec<u8>>, CallTiming) {
        table.respond(&requests[..count * each], count).unwrap_or_else(|e| fail(&s, stage, &e))
    };
    let must = |got: &[Vec<u8>], want: &[Vec<u8>], stage: &str| {
        let equal = got.iter().zip(want).filter(|(a, b)| a == b).count();
        if equal != want.len() || got.len() != want.len() {
            fail(&s, stage, &format!("{equal} of {} answers equal", want.len()));
        }
    };
    for count in [32usize, 1, 5] {
        must(&answer(&table, count, "answering").0, &expected[..count], &format!("comparing a call of {count} with the CPU's answers"));
    }
    for count in [32usize, 1] {
        let first = table.first_pass(&requests[..count * each], count).unwrap_or_else(|e| fail(&s, "the first pass alone", &e));
        if first != cpu_first[..count * cols] {
            fail(&s, "comparing the first pass with the CPU's", &format!("a call of {count}: the unrounded sums differ"));
        }
        let packing = table.packing_product(&requests[..count * each], count).unwrap_or_else(|e| fail(&s, "the packing alone", &e));
        if packing != cpu_packing[..count * cols] {
            fail(&s, "comparing the packing product with the CPU's", &format!("a call of {count}: the unrounded products differ"));
        }
    }

    // A changed column block: new cells for one block, upstream's answers for the table with them.
    let kb = blocks / 2;
    let block_range = kb * BLOCK_COLS * rows..(kb + 1) * BLOCK_COLS * rows;
    let mut changed_cells = cells.clone();
    for c in &mut changed_cells[block_range.clone()] {
        *c = rng.next() as u16;
    }
    let expected_changed = cpu_answers(&s, &changed_cells, &requests, each);
    if expected_changed == expected {
        fail(&s, "changing a column block", "the changed block left the answers the same");
    }
    let mut changed_matrix = Vec::new();
    for_packing_blocks(&setup, &changed_cells[block_range.clone()], |_, pre| changed_matrix = matrix_words(&pre, q));
    let mut write = Vec::new();
    for _ in 0..3 {
        let w = table.write_block(kb, &changed_cells[block_range.clone()], &changed_matrix).unwrap_or_else(|e| fail(&s, "writing a column block", &e));
        write.push(w.copy + w.layout);
    }
    must(&answer(&table, 32, "answering").0, &expected_changed, "comparing the answers after write_block with the CPU's");
    // The original block back, from buffers handed over: nothing is copied.
    let original = Arc::new(Block::new(cells[block_range].to_vec(), matrices[kb].clone(), table.tuning.matrix));
    let t = Instant::now();
    table.install_block(kb, original).unwrap_or_else(|e| fail(&s, "installing a column block", &e));
    let install_ms = ms(t.elapsed());
    must(&answer(&table, 32, "answering").0, &expected, "comparing the answers after the block was installed back");

    let mut best = String::new();
    if sweep {
        best = run_sweep(&s, &mut table, &requests, each, &expected);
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
        format!("{},", line.unwrap_or_else(|e| fail(&s, "measuring the calls per second", &e)))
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
