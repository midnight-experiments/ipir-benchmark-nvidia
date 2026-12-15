//! One column block of a `RayonFetch` table replaced from its new cells, and a table built from its cells: today's
//! way and two changes to it, each of which can be switched on alone.
//!
//! - **Hints kept** (`Plan::hints`): the table keeps the exact hints of one published block. An update of that block
//!   compares its new cells with the published ones and changes only the hints of the columns that differ
//!   (`Compiler::update_hints`), instead of computing all 2,048 columns' hints from the cells. Any other case
//!   (nothing kept, another block's hints kept, the block replaced by another writer) computes them all, as today.
//!   The packing is compiled whole from the hints either way.
//! - **Matrix handed over** (`Plan::transfer`): the compiled matrix moves from the compiler into the block as it is
//!   (`packing::take_matrix`), instead of being widened to 64-bit words, centred and stored again.
//!
//! A module of the programs that use it (`#[path]`), after `packing` and `rayon_fetch`: `take_matrix` needs patch
//! 0005's `NativePreprocessed::into_matrix_storage`.
use crate::packing::{for_packing_blocks, matrix_words};
use crate::rayon_fetch::{Block, CpuTuning, HintLookup, Matrix, RayonFetch};
use ipir_bench::{ms, BLOCK_COLS};
use ipir_sp::native::NativePublicSetup;
use rayon::prelude::*;
use reinspiring::lift_ntt::{LiftContext, PreparedPublicDot};
use reinspiring::native::NativePreprocessed;
use reinspiring::native_matrix::{NativeMatrixStorage, OwnedMatrix};
use std::sync::Arc;
use std::time::Instant;

/// What compiles the column blocks of one setup: the lifted-product context and the query masks' transforms, made
/// once and used for every block and every column.
pub struct Compiler<'a> {
    setup: &'a NativePublicSetup,
    lift: LiftContext,
    public: PreparedPublicDot,
    pub d: usize,
    pub q: u64,
    pub rows: usize,
}

/// What `Compiler::update_hints` did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HintUpdate {
    /// Columns with at least one changed cell.
    pub columns: usize,
    /// Of those, the columns computed again whole (more changed cells than the crossover).
    pub recomputed: usize,
    /// Cells whose value changed.
    pub cells: usize,
}

impl<'a> Compiler<'a> {
    pub fn new(setup: &'a NativePublicSetup) -> Self {
        let p = setup.profile();
        let (d, q, rows) = (p.packing().d(), p.packing().q(), p.rows());
        let lift = LiftContext::new(d, q).unwrap();
        let public = lift.prepare_public_dot(setup.query_masks(), (p.packing().p() - 1).min(q / 2)).unwrap();
        Compiler { setup, lift, public, d, q, rows }
    }

    /// One column's exact hint: the sum over its polynomials (2,048 cells each) of polynomial × query mask, in
    /// Z_q[X]/(X^d + 1). `LiftContext::public_dot`, as `for_packing_blocks` calls it.
    pub fn hint(&self, col: &[u16]) -> Vec<u64> {
        let coeffs: Vec<Vec<u64>> = col.chunks_exact(self.d).map(|poly| poly.iter().map(|&x| x.into()).collect()).collect();
        self.lift.public_dot(&self.public, &coeffs).unwrap()
    }

    /// The exact hints of a whole column block (`rows × d` cells, column-major), every column computed.
    pub fn hints(&self, block: &[u16]) -> Vec<Vec<u64>> {
        assert_eq!(block.len(), self.rows * self.d, "one column block");
        block.par_chunks_exact(self.rows).map(|col| self.hint(col)).collect()
    }

    /// Whether `update_hints` can change a hint in place: q a power of two, so that a product reduced modulo 2^64
    /// and then modulo q is the product modulo q.
    pub fn incremental(&self) -> bool {
        self.q.is_power_of_two() && self.rows % self.d == 0
    }

    /// `hints`, the exact hints of `prior`, made the exact hints of `next` (the same whole columns). A column with
    /// no changed cell is left alone. A changed cell at row r = g d + k adds (new − old) × X^k × query mask g to its
    /// column's hint: the mask rotated by k places, the part that passes degree d with its sign changed. A column
    /// with more than `crossover` changed cells is computed again whole instead, which gives the same words.
    pub fn update_hints(&self, prior: &[u16], next: &[u16], hints: &mut [Vec<u64>], crossover: usize) -> HintUpdate {
        assert!(self.incremental(), "hints change in place only for a power-of-two q");
        assert!(next.len() == prior.len() && hints.len() * self.rows == prior.len(), "whole columns and a hint for each");
        let (d, mask) = (self.d, self.q - 1);
        let masks = self.setup.query_masks();
        hints
            .par_iter_mut()
            .zip(prior.par_chunks_exact(self.rows))
            .zip(next.par_chunks_exact(self.rows))
            .map(|((hint, old), new)| {
                if old == new {
                    return HintUpdate::default();
                }
                let cells = old.iter().zip(new).filter(|(a, b)| a != b).count();
                if cells > crossover {
                    *hint = self.hint(new);
                    return HintUpdate { columns: 1, recomputed: 1, cells };
                }
                for (row, (&a, &b)) in old.iter().zip(new).enumerate() {
                    if a == b {
                        continue;
                    }
                    let (poly, k) = (&masks[row / d], row % d);
                    let delta = u64::from(b).wrapping_sub(u64::from(a));
                    let (wrapped, straight) = hint.split_at_mut(k);
                    for (v, &y) in wrapped.iter_mut().zip(&poly[d - k..]) {
                        *v = v.wrapping_sub(y.wrapping_mul(delta)) & mask;
                    }
                    for (v, &y) in straight.iter_mut().zip(&poly[..d - k]) {
                        *v = v.wrapping_add(y.wrapping_mul(delta)) & mask;
                    }
                }
                HintUpdate { columns: 1, recomputed: 0, cells }
            })
            .reduce(HintUpdate::default, |a, b| HintUpdate { columns: a.columns + b.columns, recomputed: a.recomputed + b.recomputed, cells: a.cells + b.cells })
    }

    /// A block's packing preprocessing from its exact hints: `NativePreprocessed::build_two_mask`.
    pub fn pack(&self, hints: &[Vec<u64>]) -> Result<NativePreprocessed, String> {
        NativePreprocessed::build_two_mask(self.setup.packing_setup(), hints).map_err(|e| e.to_string())
    }
}

/// A compiled matrix handed over as the compiler left it, or `pre` back when that is not the storage wanted.
pub enum Taken {
    Words(Vec<i32>),
    Packed27(Vec<u8>),
    Kept(Box<NativePreprocessed>),
}

/// `pre`'s compiled matrix moved out of it, when it is 2,048 × 4,096 entries owned in the storage `bits` names (32:
/// signed words; 27: bit-packed): nothing is copied or converted. Otherwise `pre` back, to be read with
/// `packing::matrix_words`.
pub fn take_matrix(pre: NativePreprocessed, bits: usize) -> Taken {
    let wanted = match pre.matrix().storage() {
        NativeMatrixStorage::I32 => bits == 32,
        NativeMatrixStorage::Packed27 => bits == 27,
        _ => false,
    };
    if !wanted {
        return Taken::Kept(Box::new(pre));
    }
    match pre.into_matrix_storage() {
        Ok((OwnedMatrix::Narrow(words), 2048, 4096)) => Taken::Words(words),
        Ok((OwnedMatrix::Packed27(bytes), 2048, 4096)) => Taken::Packed27(bytes),
        Ok(_) => panic!("a compiled packing matrix is 2,048 × 4,096"),
        Err(pre) => Taken::Kept(Box::new(pre)),
    }
}

/// A column with more changed cells than this has its hint computed again whole. From `rayon_update --sweep` (see
/// `docs/verification.md`): changing a hint in place costs the same per changed cell at every table size, computing
/// a column whole grows with the rows, and the two meet at about 64 changed cells a column on the M4 Max and 128 on
/// the Ryzen 7 7700X for the smallest table (2,048 rows), later for larger ones. This is below both.
pub const CROSSOVER: usize = 32;

#[derive(Clone, Copy, Debug)]
pub struct Plan {
    /// Keep the block's hints and change them in place when the table has them.
    pub hints: bool,
    /// Move the compiled matrix into the block instead of converting it.
    pub transfer: bool,
    pub crossover: usize,
    /// For the checks: stop with an error after the hints, before the block is packed and published.
    pub fail: bool,
}

impl Plan {
    /// Today's update: every hint from the cells, the matrix converted.
    pub const FULL: Plan = Plan { hints: false, transfer: false, crossover: CROSSOVER, fail: false };
    /// Both changes.
    pub const FAST: Plan = Plan { hints: true, transfer: true, crossover: CROSSOVER, fail: false };
}

pub struct Update {
    /// False when another writer replaced the block first: this one's block was dropped.
    pub published: bool,
    pub lookup: HintLookup,
    /// What changed, when the hints were changed in place.
    pub change: Option<HintUpdate>,
    pub transferred: bool,
    pub hints_ms: f64,
    pub pack_ms: f64,
    pub install_ms: f64,
}

/// A block's compiled matrix as the table keeps it, and whether it was handed over as compiled.
fn block_matrix(pre: NativePreprocessed, q: u64, bits: usize, transfer: bool) -> (Matrix, bool) {
    let pre = if transfer {
        match take_matrix(pre, bits) {
            Taken::Words(words) => return (Matrix::Words(words), true),
            Taken::Packed27(bytes) => return (Matrix::Packed27(bytes), true),
            Taken::Kept(pre) => *pre,
        }
    } else {
        pre
    };
    (Matrix::new(matrix_words(&pre, q), bits), false)
}

/// Column block `k` of `table` replaced by `cells` (its new cells, whole): the hints, the packing, the matrix and
/// the publication. The block is published only if no other writer replaced it since this one read it.
pub fn update_block(table: &RayonFetch, compiler: &Compiler, k: usize, cells: Vec<u16>, plan: Plan) -> Result<Update, String> {
    if table.shape.rows != compiler.rows || cells.len() != compiler.rows * compiler.d || compiler.d != BLOCK_COLS {
        return Err(format!("block {k}: not one column block of this table's rows"));
    }
    let t = Instant::now();
    let (base, kept, lookup) = if plan.hints { table.take_hints(k)? } else { (table.block(k)?, None, HintLookup::Cold) };
    let (hints, change) = match kept {
        Some(mut hints) if compiler.incremental() => {
            let change = compiler.update_hints(&base.cells, &cells, &mut hints, plan.crossover);
            (hints, Some(change))
        }
        _ => (compiler.hints(&cells), None),
    };
    let hints_ms = ms(t.elapsed());
    if plan.fail {
        return Err(format!("block {k}: stopped before packing, as asked"));
    }
    let t = Instant::now();
    let pre = compiler.pack(&hints)?;
    let pack_ms = ms(t.elapsed());
    let t = Instant::now();
    let (matrix, transferred) = block_matrix(pre, compiler.q, table.tuning.matrix, plan.transfer);
    let published = table.publish(k, &base, Arc::new(Block { cells, matrix }), plan.hints.then_some(hints))?;
    Ok(Update { published, lookup, change, transferred, hints_ms, pack_ms, install_ms: ms(t.elapsed()) })
}

/// A table from its cells (column-major, `rows × cols`), ready to answer. Without `transfer`, today's way: every
/// block compiled, its matrix converted to signed words, and the table made from copies of the cells and those
/// words. With it, each block's matrix moves into the table as compiled, as soon as the block is compiled. The table
/// is returned only when every block is in.
pub fn build_table(setup: &NativePublicSetup, cells: &[u16], cols: usize, id: [u8; 32], tuning: CpuTuning, transfer: bool) -> Result<RayonFetch, String> {
    let rows = setup.profile().rows();
    if cols % BLOCK_COLS != 0 || cells.len() != rows * cols {
        return Err("a table is whole column blocks of cells".into());
    }
    let q = setup.profile().packing().q();
    if !transfer {
        let mut matrices = Vec::with_capacity(cols / BLOCK_COLS);
        for_packing_blocks(setup, cells, |_, pre| matrices.push(matrix_words(&pre, q)));
        return RayonFetch::new(rows, cols, id, tuning, cells, &matrices);
    }
    let table = RayonFetch::empty(rows, cols, id, tuning);
    let mut failure = None;
    for_packing_blocks(setup, cells, |k, pre| {
        if failure.is_some() {
            return;
        }
        let block = cells[k * rows * BLOCK_COLS..(k + 1) * rows * BLOCK_COLS].to_vec();
        let (matrix, _) = block_matrix(pre, q, tuning.matrix, true);
        failure = table.install_block(k, Arc::new(Block { cells: block, matrix })).err();
    });
    match failure {
        Some(e) => Err(e),
        None => Ok(table),
    }
}
