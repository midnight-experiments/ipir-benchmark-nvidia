//! The first pass of an answer on the CPU, three ways, on one table: upstream's scan over columns, upstream's scan over
//! re-tiled cells, and the plain 64-bit dot product.
//!
//!   cpu_scan <rows> <cols> [runs] [--threads LIST]
//!
//! The first pass is `out[c] = sum over r of cell[r, c] * query[r]` modulo 2^54, for every column. Upstream has two
//! layouts for it (`reinspiring::native_kernel::PreparedU16Query`):
//!
//! - `column`: `dot` on each column of the column-major cells. On an x86-64 CPU with AVX-512 VNNI it multiplies bytes
//!   of the cells by signed bytes of the query words; elsewhere it is the plain dot product below.
//! - `tiled`: `multiply_interleaved` on cells rearranged by `interleave_columns` (bands of 16 columns, four rows of
//!   each band in one 64-byte tile of low bytes and one of high bytes). `NativeServer` rearranges its cells and scans
//!   this way when the CPU has AVX-512 VNNI and the table has rows divisible by 4 and columns by 16; without AVX-512
//!   VNNI the call runs upstream's portable loop over the same layout.
//! - `plain`: `dot_u16` on each column, the 64-bit dot product without the query's byte digits (AVX-512 or AVX2 on
//!   x86-64).
//!
//! Each is run as the servers run it, on a Rayon pool: `column` and `plain` over the columns of each 2,048-column block
//! (as UmbraDB's CPU answer and `NativeServer` on a CPU without AVX-512 VNNI), `tiled` over bands of 16 columns (as
//! `NativeServer` with it). A call of 32 is 32 requests one after another. The queries are prepared before the clock
//! starts: preparing is the same work for every way.
//!
//! Before any timing the three results are compared for every one of 32 queries. Then, for each number of threads in
//! LIST (default 1, 4, 8 and all logical cores, those the machine has), the median and minimum of `runs` (default 9)
//! calls after one warm-up, the three ways taking turns inside a run. Also the time to rearrange the whole table and
//! one 2,048-column block. One JSON line.
use ipir_bench::*;
use rayon::prelude::*;
use reinspiring::native_kernel::{dot_u16, PreparedU16Query};
use std::time::Instant;

const Q: u64 = 1 << 54;
const REQUESTS: usize = 32;

fn column(query: &PreparedU16Query, cells: &[u16], rows: usize, out: &mut [u64]) {
    out.par_chunks_mut(BLOCK_COLS).zip(cells.par_chunks(rows * BLOCK_COLS)).for_each(|(out, block)| {
        out.par_iter_mut().zip(block.par_chunks_exact(rows)).for_each(|(out, column)| *out = query.dot(column))
    });
}

fn plain(words: &[u64], cells: &[u16], rows: usize, out: &mut [u64]) {
    out.par_chunks_mut(BLOCK_COLS).zip(cells.par_chunks(rows * BLOCK_COLS)).for_each(|(out, block)| {
        out.par_iter_mut()
            .zip(block.par_chunks_exact(rows))
            .for_each(|(out, column)| *out = dot_u16(column, words) & (Q - 1))
    });
}

fn tiled(query: &PreparedU16Query, tiles: &[u16], rows: usize, out: &mut [u64]) {
    out.par_chunks_mut(16).zip(tiles.par_chunks(rows * 16)).for_each(|(out, band)| query.multiply_interleaved(band, out));
}

fn retile(cells: &mut [u16], rows: usize) {
    cells.par_chunks_mut(rows * 16).for_each(|band| PreparedU16Query::interleave_columns(band, rows));
}

fn stats(xs: &mut [f64]) -> String {
    xs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = xs.len();
    let median = if n % 2 == 1 { xs[n / 2] } else { (xs[n / 2 - 1] + xs[n / 2]) / 2.0 };
    format!("{{\"min\":{:.3},\"median\":{:.3},\"max\":{:.3}}}", xs[0], median, xs[n - 1])
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut plain_args = Vec::new();
    let mut threads: Option<Vec<usize>> = None;
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--threads" {
            threads = Some(args[i + 1].split(',').map(|x| x.parse().expect("--threads takes numbers")).collect());
            i += 2;
        } else {
            plain_args.push(args[i].clone());
            i += 1;
        }
    }
    if plain_args.len() < 2 {
        eprintln!("usage: cpu_scan <rows> <cols> [runs] [--threads LIST]");
        std::process::exit(2);
    }
    let rows: usize = plain_args[0].parse().expect("rows");
    let cols: usize = plain_args[1].parse().expect("cols");
    let runs: usize = plain_args.get(2).map(|x| x.parse().expect("runs")).unwrap_or(9);
    assert!(rows % 4 == 0 && cols % BLOCK_COLS == 0, "rows must divide by 4 and columns by 2,048");
    let logical = logical_cpus();
    let threads = threads.unwrap_or_else(|| {
        let mut t: Vec<usize> = [1, 4, 8].into_iter().filter(|&n| n < logical).collect();
        t.push(logical);
        t
    });

    let mut rng = Xorshift::new(0x5ca9 ^ rows as u32 ^ cols as u32);
    let cells = xorshift_cells(rows, cols, &mut rng);
    // A selection word is 49 bits, lifted to 54 by a shift of 5 (gpu/ipir-wire.ts).
    let words: Vec<Vec<u64>> = (0..REQUESTS)
        .map(|_| (0..rows).map(|_| ((((rng.next() as u64) << 32 | rng.next() as u64) >> 15) << 5) & (Q - 1)).collect())
        .collect();
    let queries: Vec<PreparedU16Query> = words.iter().map(|w| PreparedU16Query::new(w, Q).unwrap()).collect();

    let mut tiles = cells.clone();
    let t = Instant::now();
    retile(&mut tiles, rows);
    let tile_all = ms(t.elapsed());
    let mut one_block = cells[..rows * BLOCK_COLS].to_vec();
    let mut tile_block = Vec::new();
    for _ in 0..5 {
        one_block.copy_from_slice(&cells[..rows * BLOCK_COLS]);
        let t = Instant::now();
        retile(&mut one_block, rows);
        tile_block.push(ms(t.elapsed()));
    }

    // The check: the three ways agree on every column, for every query.
    let (mut a, mut b, mut c) = (vec![0u64; cols], vec![0u64; cols], vec![0u64; cols]);
    for (query, words) in queries.iter().zip(&words) {
        column(query, &cells, rows, &mut a);
        tiled(query, &tiles, rows, &mut b);
        plain(words, &cells, rows, &mut c);
        assert!(a == c, "upstream's column scan differs from the plain dot product");
        assert!(b == c, "upstream's tiled scan differs from the plain dot product");
    }

    let mut levels = Vec::new();
    for &n in &threads {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(n).build().unwrap();
        let mut by_size = Vec::new();
        for each in [1usize, REQUESTS] {
            let time = |way: usize, out: &mut [u64]| {
                let t = Instant::now();
                pool.install(|| {
                    for r in 0..each {
                        match way {
                            0 => column(&queries[r], &cells, rows, out),
                            1 => tiled(&queries[r], &tiles, rows, out),
                            _ => plain(&words[r], &cells, rows, out),
                        }
                    }
                });
                ms(t.elapsed())
            };
            let mut samples = [Vec::new(), Vec::new(), Vec::new()];
            for run in 0..=runs {
                for turn in 0..3 {
                    let way = (turn + run) % 3;
                    let took = time(way, &mut a);
                    if run > 0 {
                        samples[way].push(took);
                    }
                }
            }
            by_size.push(format!(
                "\"{each}\":{{\"column\":{},\"tiled\":{},\"plain\":{}}}",
                stats(&mut samples[0]),
                stats(&mut samples[1]),
                stats(&mut samples[2])
            ));
        }
        levels.push(format!("{{\"threads\":{n},{}}}", by_size.join(",")));
    }

    println!(
        "{{\"ok\":true,\"rows\":{rows},\"cols\":{cols},\"runs\":{runs},\"cellBytes\":{},\"logicalCpus\":{logical},\
         \"avx512Vnni\":{},\"queryDigitPlanesSkipped\":{},\"equal\":true,\"tileAllMs\":{:.3},\"tileBlockMs\":{},\
         \"unit\":\"ms\",\"levels\":[{}]}}",
        rows * cols * 2,
        PreparedU16Query::supports_interleaved(),
        queries[0].skipped_low_digits(),
        tile_all,
        stats(&mut tile_block),
        levels.join(",")
    );
}
