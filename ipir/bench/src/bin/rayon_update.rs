//! A column block's update and a table's build on the CPU alone: today's way against the two changes of
//! `column_update` (the block's hints kept and changed in place; the compiled matrix handed over), each alone and
//! both together, on the same cells.
//!
//!   rayon_update <ROWS> <COLS> [--pairs 12] [--builds 4] [--crossover N] [--sweep] [--skip-check]
//!
//! 1. **Checks** (not timed, a 4,096-row table of two column blocks): after every kind of update, the block the
//!    changes give equals the block today's way gives from the same cells: its cells, every word of its compiled
//!    matrix, the hints kept (against all 2,048 columns computed from the cells), both public masks, and the answers
//!    to calls of 1, 5 and 32 requests. The kinds: no change, cells set to 0 and 65,535 at the first and last rows
//!    and columns and on both sides of a polynomial's edge (rows 2,047 and 2,048), many cells in one column, every
//!    cell, all changes undone, another block in between, a block replaced without the hints, an update that fails
//!    and is tried again, a wrong length, two writers of one block, and writers racing while a reader checks every
//!    answer against a whole state. Then the hints alone at seven row counts and on the pattern of appended leaves.
//! 2. **Updates** (timed, one column block of `ROWS` rows): `--pairs` successive edits, each applied by every variant
//!    to its own table from the same cells, the order rotated. The time is from the new cells being there to the
//!    block being published: copying the cells, finding what changed, the hints, the packing, the matrix and the
//!    swap. After every edit the variants' blocks and answers are compared, and the hints kept with a whole
//!    computation. The edits are synthetic.
//! 3. **Builds** (timed, the whole `ROWS × COLS` table): from the cells in memory to a table ready to answer,
//!    `--builds` pairs, today's way and with the matrix handed over. The 32 answers are compared afterwards.
//! 4. `--sweep`: the time to bring every column's hint to n changed cells in place, against computing every column
//!    again, for n from 1 to the rows: where the two meet is the crossover.
//!
//! Prints one JSON line. The fetch is not touched: it is `rayon_fetch`'s, measured by that program.
#[path = "../packing.rs"]
mod packing;
#[path = "../rayon_fetch.rs"]
#[allow(dead_code)]
mod rayon_fetch;
#[path = "../column_update.rs"]
mod column_update;

use column_update::{build_table, update_block, Compiler, Plan, Update, CROSSOVER};
use ipir_bench::*;
use rayon_fetch::{CpuTuning, HintLookup, RayonFetch};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Instant;

const D: usize = BLOCK_COLS;
const HINT_BYTES: usize = D * D * 8;

/// `{n, min, p50, max}` of `xs`.
fn stats(xs: &[f64]) -> String {
    let mut s = xs.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    if s.is_empty() {
        return "null".into();
    }
    let mid = if s.len() % 2 == 1 { s[s.len() / 2] } else { (s[s.len() / 2 - 1] + s[s.len() / 2]) / 2.0 };
    format!("{{\"n\":{},\"min\":{:.3},\"p50\":{:.3},\"max\":{:.3}}}", s.len(), s[0], mid, s[s.len() - 1])
}

fn odd(rng: &mut Xorshift) -> u16 {
    (rng.next() as u16) | 1
}

// ---------------------------------------------------------------------------------------------------------------
// Checks

struct Check<'a> {
    compiler: &'a Compiler<'a>,
    /// The table the changes update, and the one today's way updates from the same cells.
    fast: RayonFetch,
    reference: RayonFetch,
    state: Vec<Vec<u16>>,
    requests: Vec<u8>,
    each: usize,
    compared: usize,
}

impl Check<'_> {
    /// Both tables hold the same blocks and give the same answers, and the hints kept are those of the cells.
    fn same(&mut self, what: &str) -> Result<(), String> {
        for k in 0..self.state.len() {
            let (a, b) = (self.fast.block(k)?, self.reference.block(k)?);
            if a.cells != self.state[k] || b.cells != self.state[k] {
                return Err(format!("{what}: block {k} does not hold the cells written"));
            }
            if a.matrix.words(0, a.matrix.len()) != b.matrix.words(0, b.matrix.len()) {
                return Err(format!("{what}: block {k}'s compiled matrix differs from today's"));
            }
            if let Some(kept) = self.fast.hints_of(k) {
                let whole = self.compiler.hints(&self.state[k]);
                if kept != whole {
                    return Err(format!("{what}: block {k}'s hints differ from the hints of its cells"));
                }
                let (x, y) = (self.compiler.pack(&kept)?, self.compiler.pack(&whole)?);
                if x.mask() != y.mask() || x.other_mask() != y.other_mask() {
                    return Err(format!("{what}: block {k}'s public masks differ"));
                }
            }
        }
        for n in [1, 5, 32] {
            if self.fast.respond(&self.requests[..n * self.each], n)?.0 != self.reference.respond(&self.requests[..n * self.each], n)?.0 {
                return Err(format!("{what}: the answers to a call of {n} differ"));
            }
        }
        self.compared += 1;
        Ok(())
    }

    /// Block `k` becomes `next` in both tables (`plan` on the first, today's way on the second), then `same`.
    fn apply(&mut self, what: &str, k: usize, next: Vec<u16>, plan: Plan) -> Result<Update, String> {
        let u = update_block(&self.fast, self.compiler, k, next.clone(), plan)?;
        update_block(&self.reference, self.compiler, k, next.clone(), Plan::FULL)?;
        if !u.published {
            return Err(format!("{what}: the block was not published"));
        }
        self.state[k] = next;
        self.same(what)?;
        Ok(u)
    }
}

fn expect(what: &str, u: &Update, lookup: HintLookup) -> Result<(), String> {
    if u.lookup != lookup || u.change.is_some() != (lookup == HintLookup::Hit) {
        return Err(format!("{what}: the hints were `{}`, not `{}`", u.lookup.label(), lookup.label()));
    }
    Ok(())
}

fn check(tuning: CpuTuning) -> Result<String, String> {
    let (rows, cols) = (4096, 2 * D);
    let s = setup(rows);
    let compiler = Compiler::new(&s);
    let id = setup_cols(rows, cols).id();
    let mut rng = Xorshift::new(0xc0ffee);
    let each = request_bytes(rows);
    let mut c = Check {
        compiler: &compiler,
        fast: RayonFetch::empty(rows, cols, id, tuning),
        reference: RayonFetch::empty(rows, cols, id, tuning),
        state: vec![vec![0; rows * D]; 2],
        requests: synthetic_requests(each, 32, &id, &mut rng),
        each,
        compared: 0,
    };
    let fast = Plan::FAST;
    expect("first write", &c.apply("first write", 0, cells(rows, 1), fast)?, HintLookup::Cold)?;
    expect("other block", &c.apply("other block", 1, cells(rows, 2), fast)?, HintLookup::OtherBlock)?;
    expect("back to the first block", &c.apply("back to the first block", 0, cells(rows, 3), fast)?, HintLookup::OtherBlock)?;
    let original = c.state[0].clone();
    let gold = c.fast.respond(&c.requests, 32)?.0;

    let u = c.apply("no change", 0, original.clone(), fast)?;
    expect("no change", &u, HintLookup::Hit)?;
    if u.change != Some(Default::default()) {
        return Err("no change: something was counted as changed".into());
    }
    // The first and last rows and columns, and both sides of a polynomial's edge, at both ends of a cell's range.
    for value in [0u16, 65535, 0, 1] {
        let mut next = c.state[0].clone();
        for col in [0, 1, D - 2, D - 1] {
            for row in [0, 1, 2046, 2047, 2048, 2049, rows - 2, rows - 1] {
                next[col * rows + row] = value;
            }
        }
        expect("edges", &c.apply("edges", 0, next, fast)?, HintLookup::Hit)?;
    }
    // One record of 49 cells in a row; one column with more changed cells than the crossover beside one with three.
    let mut next = c.state[0].clone();
    for col in 700..749 {
        next[col * rows + 2047] ^= odd(&mut rng);
    }
    for row in (0..rows).step_by(rows / (CROSSOVER + 5)) {
        next[9 * rows + row] ^= odd(&mut rng);
    }
    for row in [5, 2048, 4000] {
        next[10 * rows + row] ^= odd(&mut rng);
    }
    let u = c.apply("a row and a column", 0, next, fast)?;
    expect("a row and a column", &u, HintLookup::Hit)?;
    if u.change.map(|x| x.recomputed) != Some(1) {
        return Err("a row and a column: one column was to be computed again whole".into());
    }
    // Every cell.
    let next: Vec<u16> = c.state[0].iter().map(|&x| x ^ odd(&mut rng)).collect();
    let u = c.apply("every cell", 0, next, fast)?;
    expect("every cell", &u, HintLookup::Hit)?;
    if u.change.map(|x| (x.columns, x.recomputed)) != Some((D, D)) {
        return Err("every cell: every column was to be computed again whole".into());
    }
    // All of it undone: the first answers again.
    expect("undone", &c.apply("undone", 0, original.clone(), fast)?, HintLookup::Hit)?;
    if c.fast.respond(&c.requests, 32)?.0 != gold {
        return Err("undone: the answers are not the first answers".into());
    }
    // Blocks in turn: the table keeps one block's hints, never more.
    for turn in 0..5 {
        let k = (turn + 1) % 2;
        let mut next = c.state[k].clone();
        next[(turn * 311) * rows + turn] ^= odd(&mut rng);
        expect("blocks in turn", &c.apply("blocks in turn", k, next, fast)?, HintLookup::OtherBlock)?;
        if c.fast.hints_kept() != Some((k, HINT_BYTES)) {
            return Err("blocks in turn: the table keeps more or less than one block's hints".into());
        }
    }
    // A block replaced without the hints (today's update, then a direct install): the next update finds none.
    let mut next = c.state[1].clone();
    next[77] ^= odd(&mut rng);
    c.apply("today's update", 1, next, Plan::FULL)?;
    if c.fast.hints_kept().is_some() {
        return Err("today's update: the replaced block's hints were kept".into());
    }
    let mut next = c.state[1].clone();
    next[78] ^= odd(&mut rng);
    expect("after today's update", &c.apply("after today's update", 1, next, fast)?, HintLookup::Cold)?;
    let replaced = cells(rows, 4);
    update_block(&c.reference, &compiler, 1, replaced.clone(), Plan::FULL)?;
    c.fast.install_block(1, c.reference.block(1)?)?;
    c.state[1] = replaced;
    c.same("direct install")?;
    let mut next = c.state[1].clone();
    next[79] ^= odd(&mut rng);
    expect("after a direct install", &c.apply("after a direct install", 1, next, fast)?, HintLookup::Cold)?;
    // Hints of other cells give other hints: the comparison with a whole computation sees a stale state.
    let mut other = c.state[1].clone();
    other[2047] ^= 1;
    let mut wrong = compiler.hints(&c.state[1]);
    compiler.update_hints(&other, &c.state[1], &mut wrong, CROSSOVER);
    if wrong == compiler.hints(&c.state[1]) {
        return Err("stale hints: hints changed from the wrong cells passed the comparison".into());
    }
    // A failed update leaves the last block answering, and its retry equals a whole compile.
    let mut next = c.state[1].clone();
    next[80] ^= odd(&mut rng);
    if update_block(&c.fast, &compiler, 1, next.clone(), Plan { fail: true, ..fast }).is_ok() {
        return Err("failed update: it did not fail".into());
    }
    c.same("failed update")?;
    expect("retry", &c.apply("retry", 1, next, fast)?, HintLookup::Cold)?;
    if update_block(&c.fast, &compiler, 1, vec![0; rows * D - 1], fast).is_ok() || update_block(&c.fast, &compiler, 2, vec![0; rows * D], fast).is_ok() {
        return Err("wrong input: it was accepted".into());
    }
    c.same("wrong input")?;
    // Two writers of one block: the second to publish is turned away.
    let (base, kept, found) = c.fast.take_hints(1)?;
    let (base2, kept2, found2) = c.fast.take_hints(1)?;
    if found != HintLookup::Hit || kept.is_none() || found2 != HintLookup::Cold || kept2.is_some() {
        return Err("two writers: the hints went to both, or to neither".into());
    }
    let mut won = c.state[1].clone();
    won[81] ^= odd(&mut rng);
    update_block(&c.reference, &compiler, 1, won.clone(), Plan::FULL)?;
    let winner = c.reference.block(1)?;
    if !c.fast.publish(1, &base2, winner.clone(), None)? || c.fast.publish(1, &base, base.clone(), kept)? {
        return Err("two writers: the first was turned away, or the second was let in".into());
    }
    c.state[1] = won;
    c.same("two writers")?;
    // Writers racing while a reader checks every answer against a whole state.
    let (a, mut b) = (c.state[0].clone(), c.state[0].clone());
    for col in 100..149 {
        b[col * rows + 2048] ^= odd(&mut rng);
    }
    expect("state b", &c.apply("state b", 0, b.clone(), fast)?, HintLookup::Cold)?;
    let answers_b = c.fast.respond(&c.requests, 32)?.0;
    expect("state a", &c.apply("state a", 0, a.clone(), fast)?, HintLookup::Hit)?;
    let answers_a = c.fast.respond(&c.requests, 32)?.0;
    let (stop, turned_away, read) = (AtomicBool::new(false), AtomicUsize::new(0), AtomicUsize::new(0));
    let raced: Result<(), String> = std::thread::scope(|sc| {
        let writers: Vec<_> = (0..2)
            .map(|w| {
                let (table, compiler, a, b, turned_away) = (&c.fast, &compiler, &a, &b, &turned_away);
                sc.spawn(move || -> Result<(), String> {
                    for i in 0..6 {
                        let next = if (i + w) % 2 == 0 { b.clone() } else { a.clone() };
                        if !update_block(table, compiler, 0, next, fast)?.published {
                            turned_away.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    Ok(())
                })
            })
            .collect();
        let reader = sc.spawn(|| -> Result<(), String> {
            while !stop.load(Ordering::Relaxed) {
                let got = c.fast.respond(&c.requests, 32)?.0;
                if got != answers_a && got != answers_b {
                    return Err("racing writers: an answer belongs to neither state".into());
                }
                read.fetch_add(1, Ordering::Relaxed);
            }
            Ok(())
        });
        let wrote: Result<(), String> = writers.into_iter().try_for_each(|w| w.join().unwrap());
        stop.store(true, Ordering::Relaxed);
        reader.join().unwrap().and(wrote)
    });
    raced?;
    let last = c.fast.block(0)?.cells.clone();
    if last != a && last != b {
        return Err("racing writers: the block holds neither state".into());
    }
    update_block(&c.reference, &compiler, 0, last.clone(), Plan::FULL)?;
    c.state[0] = last;
    c.same("racing writers")?;

    // The hints alone, at seven row counts: 13 columns of zeros through no change, both ends of a cell's range at
    // a polynomial's edges, scattered values, repeated writes, and back to zeros.
    let mut hints_compared = 0;
    for rows in [2048, 4096, 8192, 10240, 14336, 16384, 32768] {
        let s = setup(rows);
        let compiler = Compiler::new(&s);
        let n = 13 * rows;
        let mut prior = vec![0u16; n];
        let mut kept: Vec<Vec<u64>> = prior.chunks_exact(rows).map(|col| compiler.hint(col)).collect();
        for turn in 0..6 {
            let mut next = prior.clone();
            match turn {
                1 => [0, 6, 12].iter().for_each(|c| (0..rows).filter(|r| matches!(r % D, 0 | 1 | 2046 | 2047)).for_each(|r| next[c * rows + r] = 65535)),
                2 => next.iter_mut().enumerate().for_each(|(i, v)| {
                    if i % 117 == 0 {
                        *v = (i * 71) as u16
                    } else if *v != 0 {
                        *v = 1
                    }
                }),
                3 => {
                    next[0] = 34;
                    next[n - 1] = 65535;
                    next[rows + 3] = 0;
                }
                4 => next.fill(0),
                _ => {}
            }
            compiler.update_hints(&prior, &next, &mut kept, if turn % 2 == 0 { CROSSOVER } else { usize::MAX });
            let whole: Vec<Vec<u64>> = next.chunks_exact(rows).map(|col| compiler.hint(col)).collect();
            if kept != whole {
                return Err(format!("hints at {rows} rows, turn {turn}: they differ from the hints of the cells"));
            }
            hints_compared += 1;
            prior = next;
        }
    }
    // Leaves of 16 cells appended one, one, one and four at a time, then all seven taken away again.
    let rows = 10240;
    let s = setup(rows);
    let compiler = Compiler::new(&s);
    let mut old = vec![0u16; rows * D];
    let mut kept = compiler.hints(&old);
    let mut count = 310_247usize;
    for step in [1isize, 1, 1, 4, -7] {
        let mut next = old.clone();
        let end = count.checked_add_signed(step).unwrap();
        for leaf in end.min(count)..end.max(count) {
            for j in 0..16 {
                next[((leaf % 128) * 16 + j) * rows + leaf / 256] = if step < 0 { 0 } else { (leaf * 31 + j) as u16 };
            }
        }
        compiler.update_hints(&old, &next, &mut kept, CROSSOVER);
        if kept != compiler.hints(&next) {
            return Err(format!("appended leaves at {end}: the hints differ from the hints of the cells"));
        }
        hints_compared += 1;
        (old, count) = (next, end);
    }
    if old.iter().any(|&x| x != 0) {
        return Err("appended leaves: taking them away did not give zeros".into());
    }
    Ok(format!(
        "{{\"blocksCompared\":{},\"hintsCompared\":{hints_compared},\"writersTurnedAway\":{},\"answersReadWhileRacing\":{}}}",
        c.compared,
        turned_away.load(Ordering::Relaxed),
        read.load(Ordering::Relaxed)
    ))
}

// ---------------------------------------------------------------------------------------------------------------
// Timed updates

#[derive(Clone, Copy, PartialEq)]
enum Edit {
    /// 49 adjacent columns of one row: one record of the read table.
    Cells49,
    /// One row across all 2,048 columns of the block.
    Row,
    /// One record of each width the six tables hold (49, 17, 32 and 16 cells), each in a row of its own.
    Mixed,
    /// Every cell.
    Dense,
    /// 49 cells, the table keeping no hints (the first change to a block after another block's).
    Cold,
}

const EDITS: [(Edit, &str); 5] = [(Edit::Cells49, "cells49"), (Edit::Row, "row"), (Edit::Mixed, "mixed"), (Edit::Dense, "dense"), (Edit::Cold, "cold")];
const VARIANTS: [(&str, bool, bool); 4] = [("fullConvert", false, false), ("fullTransfer", false, true), ("hintsConvert", true, false), ("hintsTransfer", true, true)];

fn edited(edit: Edit, i: usize, rows: usize, prior: &[u16], rng: &mut Xorshift) -> Vec<u16> {
    let mut next = prior.to_vec();
    let row = [0usize, 2047, 2048, rows - 1, 401, 321, 1555, 355, 599, 344, 734, 1600][i % 12] % rows;
    match edit {
        Edit::Cells49 | Edit::Cold => (0..49).for_each(|j| next[((i * 137) % (D - 49) + j) * rows + row] ^= odd(rng)),
        Edit::Row => (0..D).for_each(|col| next[col * rows + row] ^= odd(rng)),
        Edit::Mixed => {
            for width in [49, 17, 32, 16] {
                let (row, start) = (rng.next() as usize % rows, rng.next() as usize % (D - width));
                (0..width).for_each(|j| next[(start + j) * rows + row] ^= odd(rng));
            }
        }
        Edit::Dense => next.iter_mut().for_each(|x| *x ^= odd(rng)),
    }
    next
}

/// `pairs` successive edits of one column block, each applied by every variant named to a table of its own.
fn timed_updates(rows: usize, tuning: CpuTuning, edit: Edit, variants: &[usize], pairs: usize, crossover: usize) -> Result<String, String> {
    let s = setup(rows);
    let compiler = Compiler::new(&s);
    let id = setup_cols(rows, D).id();
    let mut rng = Xorshift::new(0x5eed ^ rows as u32);
    let each = request_bytes(rows);
    let requests = synthetic_requests(each, 32, &id, &mut rng);
    let plan = |v: usize| Plan { hints: VARIANTS[v].1, transfer: VARIANTS[v].2, crossover, fail: false };
    let tables: Vec<RayonFetch> = variants.iter().map(|_| RayonFetch::empty(rows, D, id, tuning)).collect();
    let mut prior = cells(rows, 7);
    for (t, &v) in tables.iter().zip(variants) {
        update_block(t, &compiler, 0, prior.clone(), plan(v))?;
    }
    let mut total = vec![Vec::new(); variants.len()];
    let mut parts = vec![(Vec::new(), Vec::new(), Vec::new()); variants.len()];
    let (mut lookups, mut changed, mut recomputed, mut transferred) = (vec![String::new(); variants.len()], 0, 0, vec![false; variants.len()]);
    for i in 0..pairs {
        let next = edited(edit, i, rows, &prior, &mut rng);
        for turn in 0..variants.len() {
            let n = (turn + i) % variants.len();
            if edit == Edit::Cold {
                tables[n].drop_hints();
            }
            let t = Instant::now();
            let u = update_block(&tables[n], &compiler, 0, next.clone(), plan(variants[n]))?;
            total[n].push(ms(t.elapsed()));
            if !u.published {
                return Err("an update was not published".into());
            }
            let want = if !VARIANTS[variants[n]].1 || edit == Edit::Cold { HintLookup::Cold } else { HintLookup::Hit };
            if u.lookup != want {
                return Err(format!("{}: the hints were `{}`", VARIANTS[variants[n]].0, u.lookup.label()));
            }
            parts[n].0.push(u.hints_ms);
            parts[n].1.push(u.pack_ms);
            parts[n].2.push(u.install_ms);
            lookups[n] = u.lookup.label().into();
            transferred[n] = u.transferred;
            if let Some(c) = u.change {
                (changed, recomputed) = (c.cells, c.recomputed);
            }
        }
        // Not timed: every variant's block and answers are the first's, and the hints kept are those of the cells.
        let first = tables[0].block(0)?;
        let words = first.matrix.words(0, first.matrix.len());
        let answers = tables[0].respond(&requests, 32)?.0;
        let whole = compiler.hints(&next);
        for (t, &v) in tables.iter().zip(variants) {
            let b = t.block(0)?;
            if b.cells != next || b.matrix.words(0, b.matrix.len()) != words || t.respond(&requests, 32)?.0 != answers {
                return Err(format!("{} gave another block or other answers at edit {i}", VARIANTS[v].0));
            }
            if VARIANTS[v].1 && t.hints_of(0).as_ref() != Some(&whole) {
                return Err(format!("{}: the hints kept at edit {i} are not the hints of the cells", VARIANTS[v].0));
            }
        }
        prior = next;
    }
    let each: Vec<String> = variants
        .iter()
        .enumerate()
        .map(|(n, &v)| {
            format!(
                "{:?}:{{\"totalMs\":{},\"hintsMs\":{},\"packMs\":{},\"installMs\":{},\"hints\":{:?},\"matrixHandedOver\":{}}}",
                VARIANTS[v].0,
                stats(&total[n]),
                stats(&parts[n].0),
                stats(&parts[n].1),
                stats(&parts[n].2),
                lookups[n],
                transferred[n]
            )
        })
        .collect();
    Ok(format!("{{\"edits\":{pairs},\"cellsChanged\":{changed},\"columnsRecomputed\":{recomputed},{}}}", each.join(",")))
}

/// Every column's hint brought to n changed cells in place, against every column computed again, for n up to the rows.
fn sweep(rows: usize) -> String {
    let s = setup(rows);
    let compiler = Compiler::new(&s);
    let mut rng = Xorshift::new(0x5eed);
    let prior = cells(rows, 9);
    let whole = compiler.hints(&prior);
    let mut out = Vec::new();
    let mut n = 1;
    while n <= rows {
        let mut next = prior.clone();
        for col in 0..D {
            (0..n).for_each(|j| next[col * rows + j * rows / n] ^= odd(&mut rng));
        }
        let mut best = [f64::MAX; 2];
        for _ in 0..3 {
            for (which, crossover) in [(0, usize::MAX), (1, 0)] {
                let mut hints = whole.clone();
                let t = Instant::now();
                compiler.update_hints(&prior, &next, &mut hints, crossover);
                best[which] = best[which].min(ms(t.elapsed()));
            }
        }
        out.push(format!("{{\"cellsPerColumn\":{n},\"inPlaceMs\":{:.3},\"wholeMs\":{:.3}}}", best[0], best[1]));
        n = if n < rows && n * 2 > rows { rows } else { n * 2 };
    }
    format!("[{}]", out.join(","))
}

fn timed_builds(rows: usize, cols: usize, tuning: CpuTuning, builds: usize) -> Result<String, String> {
    let s = setup(rows);
    let id = setup_cols(rows, cols).id();
    let mut rng = Xorshift::new(0x5eed ^ rows as u32 ^ cols as u32);
    let cells = xorshift_cells(rows, cols, &mut rng);
    let requests = synthetic_requests(request_bytes(rows), 32, &id, &mut rng);
    let mut times = [Vec::new(), Vec::new()];
    let mut gold = None;
    for i in 0..builds {
        for turn in 0..2 {
            let transfer = (turn + i) % 2 == 1;
            let t = Instant::now();
            let table = build_table(&s, &cells, cols, id, tuning, transfer)?;
            times[transfer as usize].push(ms(t.elapsed()));
            let answers = table.respond(&requests, 32)?.0;
            if *gold.get_or_insert_with(|| answers.clone()) != answers {
                return Err("a build gave other answers".into());
            }
        }
    }
    Ok(format!("{{\"todayMs\":{},\"handedOverMs\":{}}}", stats(&times[0]), stats(&times[1])))
}

fn run(rows: usize, cols: usize, pairs: usize, builds: usize, crossover: usize, do_sweep: bool, do_check: bool) -> Result<String, String> {
    let tuning = CpuTuning::from_env()?;
    let checks = if do_check { check(tuning)? } else { "null".into() };
    let mut updates = Vec::new();
    if pairs > 0 {
        for (edit, name) in EDITS {
            let variants: &[usize] = if edit == Edit::Cells49 { &[0, 1, 2, 3] } else { &[0, 3] };
            updates.push(format!("{name:?}:{}", timed_updates(rows, tuning, edit, variants, pairs, crossover)?));
        }
    }
    let build = if builds > 0 { timed_builds(rows, cols, tuning, builds)? } else { "null".into() };
    let table = RayonFetch::empty(rows, D, [0; 32], tuning);
    Ok(format!(
        "{{\"ok\":true,\"backend\":\"rayon\",\"rows\":{rows},\"cols\":{cols},\"simd\":{:?},\"matrixStorage\":{:?},\"rayonThreads\":{},\"logicalCpus\":{},\
         \"crossover\":{crossover},\"hintBytes\":{HINT_BYTES},\"checks\":{checks},\"update\":{{{}}},\"build\":{build},\"sweep\":{}}}",
        table.simd.label(),
        table.matrix_storage(),
        rayon::current_num_threads(),
        logical_cpus(),
        updates.join(","),
        if do_sweep { sweep(rows) } else { "null".into() },
    ))
}

fn main() {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let mut flag = |name: &str| args.iter().position(|a| a == name).map(|i| args.remove(i)).is_some();
    let (do_sweep, skip_check) = (flag("--sweep"), flag("--skip-check"));
    let mut take = |name: &str, default: usize| -> usize {
        match args.iter().position(|a| a == name) {
            Some(i) => {
                let v = args.get(i + 1).and_then(|x| x.parse().ok()).expect("a number");
                args.drain(i..i + 2);
                v
            }
            None => default,
        }
    };
    let (pairs, builds, crossover) = (take("--pairs", 12), take("--builds", 4), take("--crossover", CROSSOVER));
    if args.len() != 2 {
        eprintln!("usage: rayon_update <ROWS> <COLS> [--pairs 12] [--builds 4] [--crossover N] [--sweep] [--skip-check]");
        std::process::exit(2);
    }
    let (rows, cols): (usize, usize) = (args[0].parse().expect("rows"), args[1].parse().expect("cols"));
    match run(rows, cols, pairs, builds, crossover, do_sweep, !skip_check) {
        Ok(line) => println!("{line}"),
        Err(e) => {
            println!("{{\"ok\":false,\"backend\":\"rayon\",\"rows\":{rows},\"cols\":{cols},\"error\":{e:?}}}");
            std::process::exit(1);
        }
    }
}
