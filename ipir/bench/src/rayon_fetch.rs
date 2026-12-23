//! An IPIR+SP fetch on the CPU alone, on a Rayon pool: the design of this benchmark's GPU fetches
//! (`cuda_fetch_native.cu`, `metal/shaders/fetch.metal`) without a device. `gpu/ipir-wire.ts` states the arithmetic;
//! the answers are `NativeServer::respond`'s, byte for byte.
//!
//! `RayonFetch` is one table that answers. It keeps each column block as the host has it: the cells column-major
//! (`column * rows + row`) and the compiled packing matrix row-major (`i * 4096 + j`), so a block is replaced by
//! swapping a pointer and nothing is laid out again. The matrix is kept as upstream's `NativeServer` keeps it on the
//! same CPU (`Matrix`): signed 32-bit words, or, on x86-64 with AVX-512 VBMI, bit-packed at 27 bits an entry, so the
//! table holds 27 MiB a column block for it, not 32, and no second copy. `Pack` says how the packing reads a
//! bit-packed matrix: unpacked a tile at a time into a buffer of the thread's, multiplied where it is, or by
//! upstream's own product.
//!
//! - `respond(requests, count)`: the answers to a call's requests. All the requests go through one pass over the
//!   cells (the first pass) and one over the compiled matrices (the packing), where `NativeServer::respond` reads
//!   the whole table once per request.
//! - `write_block(k, cells, matrix)`: column block `k` replaced, the rest of the table untouched; `install_block`
//!   does the same with buffers the caller hands over (nothing is copied). Calls that started before see the old
//!   block, calls after it the new one: no call waits for an install.
//! - `first_pass`, `packing_product`: the two sums on their own, unrounded, for checking each against upstream's.
//!
//! How a call is computed. Every sum is a dot product modulo q = 2^54 of one column of cells (or one row of a
//! compiled matrix) with a request's words. 2^54 divides 2^64, so sums wrap in 64 bits and are masked once. A word
//! w = lo + 2^32 hi is kept as two 32-bit halves and a product is two accumulators, as in the GPU kernels:
//!
//!     a += v * lo      (32 x 32 -> 64 bits)
//!     b += v * hi      (32 bits: b has weight 2^32, and only its low 32 bits reach the sum modulo 2^64)
//!
//! which the compiler turns into SIMD multiplies on NEON, AVX2 and AVX-512 (a 64 x 64 multiply has no SIMD form on
//! the first two). A signed matrix entry is read with its sign bit flipped, as the unsigned h + 2^31, and
//! 2^31 times the sum of the request's words is taken off afterwards, so both passes run the same loop.
//!
//! The table is cut into tiles: `band` columns by `seg` rows (for the packing, `pband` matrix rows by `pseg` key
//! words). A tile's values stay in the CPU's cache while the tile is multiplied by each request in turn, so a call
//! of 32 reads the table from memory once, not 32 times. Tiles are Rayon tasks: a call uses every thread of the
//! pool, and several calls at once share it.
//!
//! A module of the programs that use it (`#[path]`).
use rayon::prelude::*;
use reinspiring::{matrix::PackingMatrix, native_matrix::NativeMatrix};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Instant;

#[path = "fetch_host.rs"]
mod fetch_host;
pub use fetch_host::*;

const MASK54: u64 = (1 << 54) - 1;

/// How a call is cut into tiles, and how a block's compiled matrix is kept. `IPIR_RAYON_FETCH` overrides the defaults
/// (`band=16,seg=2048,pband=16,pseg=0,pack=tile`, and `matrix=27` on a CPU with AVX-512 VBMI, `matrix=32` on any
/// other).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CpuTuning {
    /// First pass: columns and rows of a tile (`seg` 0: whole columns).
    pub band: usize,
    pub seg: usize,
    /// Packing: matrix rows and key words of a tile (`pseg` 0: whole rows).
    pub pband: usize,
    pub pseg: usize,
    /// Bits of a compiled matrix entry in memory: 32 (signed words) or 27 (bit-packed, unpacked a tile at a time).
    pub matrix: usize,
    /// How the packing reads the compiled matrix.
    pub pack: Pack,
}

impl Default for CpuTuning {
    fn default() -> Self {
        CpuTuning { band: 16, seg: 2048, pband: 16, pseg: 0, matrix: host_matrix_bits(), pack: Pack::Tile }
    }
}

/// How the packing pass reads the compiled matrices (`pack=` in `IPIR_RAYON_FETCH`). The answers are the same.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pack {
    /// One pass for the whole call, a tile at a time. A tile of a bit-packed matrix is unpacked into a buffer of the
    /// thread's one entry at a time (`unpack27`), then multiplied from there; 32-bit words are read where they are.
    Tile,
    /// `Tile`, with a bit-packed tile unpacked eight entries at a time with AVX-512 VBMI.
    Tile8,
    /// One pass for the whole call over the bit-packed entries where they are, with AVX-512 VBMI: eight entries are
    /// unpacked into a register and multiplied by up to four requests' words, and nothing is written in between.
    Direct,
    /// Upstream's own product (`NativeMatrix::multiply`) of each block's matrix, as upstream keeps it, with one
    /// request after another: the matrices are read from memory once for every request.
    Each,
}

impl Pack {
    pub const ALL: [Pack; 4] = [Pack::Tile, Pack::Tile8, Pack::Direct, Pack::Each];

    pub fn label(&self) -> &'static str {
        match self {
            Pack::Tile => "tile",
            Pack::Tile8 => "tile8",
            Pack::Direct => "direct",
            Pack::Each => "each",
        }
    }
}

/// The width upstream's `NativeServer` keeps a compiled matrix in on this CPU: 27 bits, bit-packed, on x86-64 with
/// AVX-512 VBMI (its packed kernel needs it), else 32-bit words.
pub fn host_matrix_bits() -> usize {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx512f")
        && is_x86_feature_detected!("avx512dq")
        && is_x86_feature_detected!("avx512bw")
        && is_x86_feature_detected!("avx512vbmi")
    {
        return PACKED_BITS;
    }
    32
}

impl CpuTuning {
    /// The defaults with `name=value` pairs applied (`band=8,seg=1024`).
    pub fn parse(spec: &str) -> Result<Self, String> {
        let mut t = CpuTuning::default();
        for pair in spec.split(',').filter(|p| !p.is_empty()) {
            let (name, value) = pair.split_once('=').ok_or_else(|| format!("tuning: `{pair}` is not name=value"))?;
            if name == "pack" {
                t.pack = Pack::ALL.into_iter().find(|p| p.label() == value).ok_or_else(|| format!("tuning: unknown pack `{value}`"))?;
                continue;
            }
            let v: usize = value.parse().map_err(|_| format!("tuning: `{value}` is not a number"))?;
            match name {
                "band" => t.band = v,
                "seg" => t.seg = v,
                "pband" => t.pband = v,
                "pseg" => t.pseg = v,
                "matrix" => t.matrix = v,
                _ => return Err(format!("tuning: unknown name `{name}`")),
            }
        }
        if t.band == 0 || t.pband == 0 {
            return Err("tuning: band and pband are at least 1".into());
        }
        if t.matrix != 32 && t.matrix != PACKED_BITS {
            return Err(format!("tuning: matrix is 32 or {PACKED_BITS}"));
        }
        if matches!(t.pack, Pack::Tile8 | Pack::Direct) && (host_matrix_bits() != PACKED_BITS || t.matrix != PACKED_BITS) {
            return Err(format!("tuning: pack={} needs a CPU with AVX-512 VBMI and matrix={PACKED_BITS}", t.pack.label()));
        }
        if t.pack == Pack::Each && t.matrix != host_matrix_bits() {
            return Err(format!("tuning: pack=each keeps the matrix as upstream does on this CPU, matrix={}", host_matrix_bits()));
        }
        Ok(t)
    }

    /// The environment variable `IPIR_RAYON_FETCH`, or the defaults.
    pub fn from_env() -> Result<Self, String> {
        Self::parse(&std::env::var("IPIR_RAYON_FETCH").unwrap_or_default())
    }

    pub fn label(&self) -> String {
        format!("band={},seg={},pband={},pseg={},matrix={},pack={}", self.band, self.seg, self.pband, self.pseg, self.matrix, self.pack.label())
    }
}

/// The SIMD instructions the kernel is compiled for, chosen once from what the CPU has. `IPIR_RAYON_SIMD=avx2` or
/// `=baseline` keeps it from using more; `=force-avx2` uses AVX2 without asking the CPU, for a translator that runs
/// AVX2 and does not report it (Rosetta).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Simd {
    /// What the target always has: NEON on aarch64, SSE2 on x86-64.
    Baseline,
    Avx2,
    Avx512,
}

impl Simd {
    pub fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            let most = std::env::var("IPIR_RAYON_SIMD").unwrap_or_default();
            if most == "force-avx2" {
                return Simd::Avx2;
            }
            if most.is_empty()
                && is_x86_feature_detected!("avx512f")
                && is_x86_feature_detected!("avx512dq")
                && is_x86_feature_detected!("avx512bw")
                && is_x86_feature_detected!("avx512vl")
            {
                return Simd::Avx512;
            }
            if most != "baseline" && is_x86_feature_detected!("avx2") {
                return Simd::Avx2;
            }
        }
        Simd::Baseline
    }

    pub fn label(&self) -> &'static str {
        match self {
            Simd::Baseline if cfg!(target_arch = "aarch64") => "neon",
            Simd::Baseline => "baseline",
            Simd::Avx2 => "avx2",
            Simd::Avx512 => "avx512",
        }
    }
}

/// A cell or a compiled matrix entry as an unsigned 32-bit factor. A signed entry h is read as h + 2^31 (its sign
/// bit flipped), so the kernel has no signed case: `Σ (h + 2^31) · w = Σ h · w + 2^31 · Σ w`, and the last term, the
/// same for every entry of a tile, is taken off once per request (`Words::bias`).
trait Element: Copy + Sync {
    const BIASED: bool;
    fn factor(self) -> u32;
}
impl Element for u16 {
    const BIASED: bool = false;
    #[inline(always)]
    fn factor(self) -> u32 {
        self as u32
    }
}
impl Element for i32 {
    const BIASED: bool = true;
    #[inline(always)]
    fn factor(self) -> u32 {
        self as u32 ^ 0x8000_0000
    }
}

/// The words of a call's requests, split for the kernel: word `i` of request `g` is
/// `lo[g * per + i] + 2^32 * hi[g * per + i]`.
pub struct Words {
    lo: Vec<u32>,
    hi: Vec<u32>,
    per: usize,
}

impl Words {
    /// `per` words of `bits` bits from byte `offset` of each request, each shifted left by `shift`.
    fn read(requests: &[u8], each: usize, per: usize, offset: usize, bits: usize, shift: u32) -> Self {
        let count = requests.len() / each;
        let (mut lo, mut hi) = (vec![0u32; count * per], vec![0u32; count * per]);
        lo.par_chunks_mut(per).zip(hi.par_chunks_mut(per)).zip(requests.par_chunks_exact(each)).for_each(|((lo, hi), bytes)| {
            for i in 0..per {
                let w = read_bits(bytes, offset * 8 + i * bits, bits) << shift;
                lo[i] = w as u32;
                hi[i] = (w >> 32) as u32;
            }
        });
        Words { lo, hi, per }
    }

    /// The words whole again, `[request][word]`.
    fn whole(&self) -> Vec<u64> {
        self.lo.iter().zip(&self.hi).map(|(&lo, &hi)| lo as u64 | (hi as u64) << 32).collect()
    }

    /// `[segment][request]`: 2^31 times the sum of the request's words in the segment, modulo 2^64.
    fn bias(&self, seg: usize) -> Vec<u64> {
        let count = self.lo.len() / self.per;
        let mut out = Vec::with_capacity(self.per.div_ceil(seg) * count);
        for s0 in (0..self.per).step_by(seg) {
            let s1 = (s0 + seg).min(self.per);
            for g in 0..count {
                let at = g * self.per;
                let sum = (s0..s1).fold(0u64, |a, i| a.wrapping_add(self.lo[at + i] as u64 | (self.hi[at + i] as u64) << 32));
                out.push(sum << 31);
            }
        }
        out
    }
}

/// `Σ_i v[i] · (lo[i] + 2^32 hi[i])` modulo 2^64. A plain loop: the compiler makes it SIMD for the instructions the
/// caller is compiled for (two widening multiplies and one 32-bit multiply for every four elements on NEON).
#[inline(always)]
fn dot<E: Element>(v: &[E], lo: &[u32], hi: &[u32]) -> u64 {
    let n = v.len();
    let (lo, hi) = (&lo[..n], &hi[..n]);
    let (mut a, mut b) = (0u64, 0u32);
    for i in 0..n {
        let x = v[i].factor();
        a = a.wrapping_add(x as u64 * lo[i] as u64);
        b = b.wrapping_add(x.wrapping_mul(hi[i]));
    }
    a.wrapping_add((b as u64) << 32)
}

/// One tile: `sums[element][request] += Σ_i data[element][i] · w[request][i]`, the elements `per` values each, laid
/// end to end in `data` (columns of cells, or rows of a compiled matrix), a segment of `seg` values at a time:
/// every element of the tile by one request, then by the next, with the segment's words and values in the cache.
#[inline(always)]
fn tile<E: Element>(data: &[E], per: usize, seg: usize, w: &Words, bias: &[u64], count: usize, sums: &mut [u64]) {
    debug_assert!(w.per == per && data.len() % per == 0 && sums.len() == data.len() / per * count);
    for (s, s0) in (0..per).step_by(seg).enumerate() {
        let s1 = (s0 + seg).min(per);
        for g in 0..count {
            let (lo, hi) = (&w.lo[g * per + s0..g * per + s1], &w.hi[g * per + s0..g * per + s1]);
            let off = if E::BIASED { bias[s * count + g] } else { 0 };
            for (values, sums) in data.chunks_exact(per).zip(sums.chunks_exact_mut(count)) {
                sums[g] = sums[g].wrapping_add(dot(&values[s0..s1], lo, hi)).wrapping_sub(off);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn tile_avx2<E: Element>(data: &[E], per: usize, seg: usize, w: &Words, bias: &[u64], count: usize, sums: &mut [u64]) {
    tile(data, per, seg, w, bias, count, sums)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl")]
unsafe fn tile_avx512<E: Element>(data: &[E], per: usize, seg: usize, w: &Words, bias: &[u64], count: usize, sums: &mut [u64]) {
    tile(data, per, seg, w, bias, count, sums)
}

/// `tile` compiled for `simd`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn tile_on<E: Element>(simd: Simd, data: &[E], per: usize, seg: usize, w: &Words, bias: &[u64], count: usize, sums: &mut [u64]) {
    match simd {
        // SAFETY: `Simd::detect` returns these only on a CPU that has the features.
        #[cfg(target_arch = "x86_64")]
        Simd::Avx2 => unsafe { tile_avx2(data, per, seg, w, bias, count, sums) },
        #[cfg(target_arch = "x86_64")]
        Simd::Avx512 => unsafe { tile_avx512(data, per, seg, w, bias, count, sums) },
        _ => tile(data, per, seg, w, bias, count, sums),
    }
}

/// Matrix rows of a tile of `Pack::Direct`: 108 KiB of packed entries.
const DIRECT_ROWS: usize = 8;

/// `Pack::Direct`'s tile: rows `first..first + 8` of a bit-packed matrix times every request's key words (`words`,
/// `KEY_WORDS` a request), four requests at a time, then two, then one. `store(row of the tile, request, sum)`.
fn packed_tile(bytes: &[u8], first: usize, words: &[u64], store: impl Fn(usize, usize, u64)) {
    assert!(words.len() % KEY_WORDS == 0 && bytes.len() >= (first + DIRECT_ROWS) * KEY_WORDS / 8 * PACKED_BITS + 8);
    assert_eq!(host_matrix_bits(), PACKED_BITS, "this CPU has no AVX-512 VBMI");
    #[cfg(target_arch = "x86_64")]
    {
        const STRIDE: usize = KEY_WORDS / 8 * PACKED_BITS;
        let count = words.len() / KEY_WORDS;
        let of = |g: usize| &words[g * KEY_WORDS..(g + 1) * KEY_WORDS];
        let mut g = 0;
        // SAFETY (all three): the assertions above: the CPU has the features, and 8 bytes follow the tile's last row.
        while g + 4 <= count {
            for half in [0, DIRECT_ROWS / 2] {
                let sums = unsafe { vbmi::rows::<{ DIRECT_ROWS / 2 }, 4>(&bytes[(first + half) * STRIDE..], KEY_WORDS, [of(g), of(g + 1), of(g + 2), of(g + 3)]) };
                sums.iter().enumerate().for_each(|(r, sums)| (0..4).for_each(|j| store(half + r, g + j, sums[j])));
            }
            g += 4;
        }
        if g + 2 <= count {
            let sums = unsafe { vbmi::rows::<DIRECT_ROWS, 2>(&bytes[first * STRIDE..], KEY_WORDS, [of(g), of(g + 1)]) };
            sums.iter().enumerate().for_each(|(r, sums)| (0..2).for_each(|j| store(r, g + j, sums[j])));
            g += 2;
        }
        if g < count {
            let sums = unsafe { vbmi::rows::<DIRECT_ROWS, 1>(&bytes[first * STRIDE..], KEY_WORDS, [of(g)]) };
            sums.iter().enumerate().for_each(|(r, sums)| store(r, g, sums[0]));
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = store;
        unreachable!("the assertion above holds only on x86-64")
    }
}

/// A buffer `[request][column]` that tiles write at the same time, each its own columns.
struct Shared<T>(*mut T, usize);
unsafe impl<T: Send> Send for Shared<T> {}
unsafe impl<T: Send> Sync for Shared<T> {}
impl<T: Copy> Shared<T> {
    fn new(s: &mut [T]) -> Self {
        Shared(s.as_mut_ptr(), s.len())
    }
    /// SAFETY: no other thread reads or writes element `i` during the pass.
    #[inline(always)]
    unsafe fn get(&self, i: usize) -> T {
        debug_assert!(i < self.1);
        *self.0.add(i)
    }
    /// SAFETY: as `get`.
    #[inline(always)]
    unsafe fn set(&self, i: usize, v: T) {
        debug_assert!(i < self.1);
        *self.0.add(i) = v
    }
}

/// Bits of an entry of a bit-packed compiled matrix, as upstream packs one.
pub const PACKED_BITS: usize = 27;

/// A column block's compiled packing matrix, 2,048 × 4,096 signed entries row-major.
pub enum Matrix {
    /// Signed 32-bit words.
    Words(Vec<i32>),
    /// Entry `i` in the 27 bits from bit `27 i`, two's complement, with 8 bytes after the last so that any entry is
    /// read as one unaligned 64-bit word: upstream's `Packed27` layout.
    Packed27(Vec<u8>),
    /// Upstream's own matrix in the storage it chooses on this CPU, for `Pack::Each`.
    Upstream(NativeMatrix),
}

impl Matrix {
    /// `words` kept in `bits` bits an entry. A matrix with an entry outside 27 bits stays in 32-bit words.
    pub fn new(words: Vec<i32>, bits: usize) -> Self {
        let fits = |w: &i32| (-(1 << (PACKED_BITS - 1))..1 << (PACKED_BITS - 1)).contains(w);
        if bits != PACKED_BITS || words.len() % 8 != 0 || !words.par_iter().all(fits) {
            return Matrix::Words(words);
        }
        // Eight entries are 27 whole bytes, so groups of eight are packed apart.
        let mut bytes = vec![0u8; words.len() / 8 * PACKED_BITS + 8];
        let body = words.len() / 8 * PACKED_BITS;
        bytes[..body].par_chunks_mut(PACKED_BITS).zip(words.par_chunks(8)).for_each(|(out, group)| {
            for (j, &w) in group.iter().enumerate() {
                let bit = j * PACKED_BITS;
                let value = ((w as u32 as u64) & ((1 << PACKED_BITS) - 1)) << (bit % 8);
                for (b, byte) in out[bit / 8..].iter_mut().take((PACKED_BITS + bit % 8).div_ceil(8)).enumerate() {
                    *byte |= (value >> (8 * b)) as u8;
                }
            }
        });
        Matrix::Packed27(bytes)
    }

    /// `words`, a block's whole matrix, as upstream's `NativeMatrix`.
    pub fn upstream(words: &[i32]) -> Self {
        assert_eq!(words.len(), D * KEY_WORDS, "a compiled packing matrix is 2,048 × 4,096");
        let mut m = PackingMatrix::zero(D, KEY_WORDS, MASK54 + 1);
        m.data.par_iter_mut().zip(words).for_each(|(x, &w)| *x = w as i64 as u64 & MASK54);
        Matrix::Upstream(NativeMatrix::from_compiled(m).expect("a compiled matrix of canonical words"))
    }

    /// Entries the matrix holds.
    pub fn len(&self) -> usize {
        match self {
            Matrix::Upstream(_) => D * KEY_WORDS,
            Matrix::Words(w) => w.len(),
            Matrix::Packed27(b) => (b.len() - 8) / PACKED_BITS * 8,
        }
    }

    /// Bytes the matrix holds in memory.
    pub fn bytes(&self) -> usize {
        match self {
            Matrix::Upstream(m) => m.storage_bytes(),
            Matrix::Words(w) => w.len() * 4,
            Matrix::Packed27(b) => b.len(),
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            Matrix::Upstream(m) => m.storage().label(),
            Matrix::Words(_) => "i32",
            Matrix::Packed27(_) => "packed27",
        }
    }

    /// Entries `first..first + count` as signed words: the 32-bit words where they are, or the packed entries
    /// unpacked into `scratch`, eight at a time when `eight` (then `first` and `count` are multiples of 8).
    #[inline]
    fn entries<'a>(&'a self, first: usize, count: usize, eight: bool, scratch: &'a mut Vec<i32>) -> &'a [i32] {
        match self {
            Matrix::Words(w) => &w[first..first + count],
            Matrix::Packed27(b) => {
                scratch.resize(count, 0);
                if eight {
                    unpack27_eight(b, first, scratch);
                } else {
                    unpack27(b, first, scratch);
                }
                scratch
            }
            // Only for comparing matrices: upstream's matrix is multiplied by upstream (`Pack::Each`).
            Matrix::Upstream(m) => {
                let all = m.to_compiled().data;
                scratch.clear();
                scratch.extend(all[first..first + count].iter().map(|&x| ((x << 10) as i64 >> 10) as i32));
                scratch
            }
        }
    }
}

/// Entries `first..` of a `Packed27` matrix into `out`, sign-extended.
#[inline]
pub fn unpack27(bytes: &[u8], first: usize, out: &mut [i32]) {
    for (i, dst) in out.iter_mut().enumerate() {
        let bit = (first + i) * PACKED_BITS;
        let word = u64::from_le_bytes(bytes[bit / 8..bit / 8 + 8].try_into().unwrap());
        *dst = ((((word >> (bit % 8)) << (64 - PACKED_BITS)) as i64) >> (64 - PACKED_BITS)) as i32;
    }
}

/// `unpack27` with AVX-512 VBMI, eight entries at a time. `first` and the count are multiples of 8, so that every group
/// of eight starts on a whole byte.
pub fn unpack27_eight(bytes: &[u8], first: usize, out: &mut [i32]) {
    assert!(first % 8 == 0 && out.len() % 8 == 0 && bytes.len() >= (first + out.len()) / 8 * PACKED_BITS + 8);
    assert_eq!(host_matrix_bits(), PACKED_BITS, "this CPU has no AVX-512 VBMI");
    #[cfg(target_arch = "x86_64")]
    // SAFETY: the CPU has the features, and the last group's 32-byte load ends 5 bytes past its 27, inside the 8 the
    // assertion leaves after the last group.
    unsafe {
        vbmi::unpack(&bytes[first / 8 * PACKED_BITS..], out)
    }
}

/// The kernels that read 27-bit entries with AVX-512 VBMI. Eight entries are 27 bytes: a byte shuffle brings each
/// entry's (at most five) bytes into a 64-bit lane, and three shifts leave it there as a signed word. This is how
/// upstream's `packed_rows_512` reads them.
#[cfg(target_arch = "x86_64")]
mod vbmi {
    use super::PACKED_BITS;
    use std::arch::x86_64::*;

    /// The byte shuffle and the lanes' right shifts.
    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vbmi")]
    fn plan() -> (__m512i, __m512i) {
        let (mut indices, mut shifts) = ([0u8; 64], [0i64; 8]);
        for lane in 0..8 {
            shifts[lane] = (lane * PACKED_BITS % 8) as i64;
            for byte in 0..5 {
                indices[lane * 8 + byte] = (lane * PACKED_BITS / 8 + byte) as u8;
            }
        }
        // SAFETY: both arrays are one whole vector.
        unsafe { (_mm512_loadu_si512(indices.as_ptr().cast()), _mm512_loadu_si512(shifts.as_ptr().cast())) }
    }

    /// The eight entries at `at`, sign-extended to 64 bits. SAFETY: 32 bytes at `at` are readable.
    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vbmi")]
    unsafe fn eight(at: *const u8, indices: __m512i, shifts: __m512i) -> __m512i {
        let packed = unsafe { _mm256_loadu_si256(at.cast()) };
        let x = _mm512_srlv_epi64(_mm512_permutexvar_epi8(indices, _mm512_castsi256_si512(packed)), shifts);
        _mm512_srai_epi64::<37>(_mm512_slli_epi64::<37>(x))
    }

    /// SAFETY: `bytes` holds `out.len()` entries, a multiple of 8, and 5 bytes more.
    #[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vbmi")]
    pub unsafe fn unpack(bytes: &[u8], out: &mut [i32]) {
        let (indices, shifts) = plan();
        for (i, out) in out.chunks_exact_mut(8).enumerate() {
            unsafe {
                let x = eight(bytes.as_ptr().add(i * PACKED_BITS), indices, shifts);
                _mm256_storeu_si256(out.as_mut_ptr().cast(), _mm512_cvtepi64_epi32(x));
            }
        }
    }

    /// `ROWS` rows of `per` packed entries times the words of `REQUESTS` requests (`words[request]` is `per` words):
    /// `[row][request]`, modulo 2^64. SAFETY: `bytes` holds the rows and 5 bytes more, `per` is a multiple of 8.
    #[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vbmi")]
    pub unsafe fn rows<const ROWS: usize, const REQUESTS: usize>(bytes: &[u8], per: usize, words: [&[u64]; REQUESTS]) -> [[u64; REQUESTS]; ROWS] {
        let (indices, shifts) = plan();
        let stride = per / 8 * PACKED_BITS;
        let mut sums = [[_mm512_setzero_si512(); REQUESTS]; ROWS];
        for i in 0..per / 8 {
            let y: [__m512i; REQUESTS] = std::array::from_fn(|g| unsafe { _mm512_loadu_si512(words[g].as_ptr().add(i * 8).cast()) });
            for (r, sums) in sums.iter_mut().enumerate() {
                let x = unsafe { eight(bytes.as_ptr().add(r * stride + i * PACKED_BITS), indices, shifts) };
                for (sum, &y) in sums.iter_mut().zip(&y) {
                    *sum = _mm512_add_epi64(*sum, _mm512_mullo_epi64(x, y));
                }
            }
        }
        sums.map(|row| row.map(|v| _mm512_reduce_add_epi64(v) as u64))
    }
}

/// One column block: `rows × 2,048` cells column-major, and its compiled packing matrix.
pub struct Block {
    pub cells: Vec<u16>,
    pub matrix: Matrix,
}

impl Block {
    /// A block from its cells and its compiled matrix as signed words (row-major), the matrix kept as `tuning` says.
    pub fn new(cells: Vec<u16>, matrix: Vec<i32>, tuning: &CpuTuning) -> Self {
        let matrix = if tuning.pack == Pack::Each { Matrix::upstream(&matrix) } else { Matrix::new(matrix, tuning.matrix) };
        Block { cells, matrix }
    }
}

impl Matrix {
    /// Entries `first..first + count` as signed words, copied out (for comparing two matrices).
    pub fn words(&self, first: usize, count: usize) -> Vec<i32> {
        let mut scratch = Vec::new();
        self.entries(first, count, false, &mut scratch).to_vec()
    }
}

/// A block's cells `first..first + count`, where they are.
fn cells_of<'a>(block: &'a Block, first: usize, count: usize, _: &'a mut Vec<u16>) -> &'a [u16] {
    &block.cells[first..first + count]
}

/// A block's matrix entries `first..first + count`: where they are, or unpacked into `scratch`.
fn matrix_of<'a>(block: &'a Block, first: usize, count: usize, scratch: &'a mut Vec<i32>) -> &'a [i32] {
    block.matrix.entries(first, count, false, scratch)
}

/// `matrix_of`, a bit-packed matrix unpacked eight entries at a time.
fn matrix_of_eight<'a>(block: &'a Block, first: usize, count: usize, scratch: &'a mut Vec<i32>) -> &'a [i32] {
    block.matrix.entries(first, count, true, scratch)
}

/// The times of the two passes of a call, in milliseconds.
#[derive(Clone, Copy, Debug, Default)]
pub struct PassTiming {
    pub scan: f64,
    pub pack: f64,
}

/// The exact hints of one published column block: per column, the 2,048 unrounded words (modulo q) the block's
/// packing is compiled from. They belong to `base`, the block as it was published, and to nothing else: an update
/// brings them to its new cells only when the block it replaces is still `base` (`take_hints`, `publish`).
pub struct Hints {
    pub k: usize,
    pub base: Arc<Block>,
    pub columns: Vec<Vec<u64>>,
}

/// Why `take_hints` handed over hints, or none.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HintLookup {
    /// The table keeps the hints of the block as published.
    Hit,
    /// The table keeps no hints.
    Cold,
    /// The table keeps another block's hints (it keeps one block's at a time).
    OtherBlock,
    /// The hints kept belonged to an earlier state of the block: dropped.
    Stale,
}

impl HintLookup {
    pub fn label(&self) -> &'static str {
        match self {
            HintLookup::Hit => "hit",
            HintLookup::Cold => "cold",
            HintLookup::OtherBlock => "otherBlock",
            HintLookup::Stale => "stale",
        }
    }
}

/// One table that answers on the CPU.
pub struct RayonFetch {
    pub shape: FetchShape,
    pub tuning: CpuTuning,
    pub simd: Simd,
    blocks: RwLock<Vec<Arc<Block>>>,
    /// The hints of at most one block. Locked after `blocks`, never before.
    hints: Mutex<Option<Hints>>,
}

impl RayonFetch {
    /// A table from its cells (column-major, `rows × cols`) and each column block's compiled matrix.
    pub fn new(rows: usize, cols: usize, setup_id: [u8; 32], tuning: CpuTuning, cells: &[u16], matrices: &[Vec<i32>]) -> Result<Self, String> {
        if cols % D != 0 || cells.len() != rows * cols || matrices.len() != cols / D {
            return Err("a table is whole column blocks of cells and one compiled matrix per block".into());
        }
        let table = Self::empty(rows, cols, setup_id, tuning);
        for (k, (c, m)) in cells.chunks_exact(rows * D).zip(matrices).enumerate() {
            table.write_block(k, c, m)?;
        }
        Ok(table)
    }

    /// A table of zeros, to be filled with `write_block` or `install_block`. Every block is the same allocation
    /// until it is written.
    pub fn empty(rows: usize, cols: usize, setup_id: [u8; 32], tuning: CpuTuning) -> Self {
        let zero = Arc::new(Block::new(vec![0; rows * D], vec![0; D * KEY_WORDS], &tuning));
        RayonFetch {
            shape: FetchShape { rows, cols, setup_id, tuning: Tuning::default() },
            tuning,
            simd: Simd::detect(),
            blocks: RwLock::new(vec![zero; cols / D]),
            hints: Mutex::new(None),
        }
    }

    /// Bytes the table holds: every block's cells and compiled matrix.
    pub fn resident_bytes(&self) -> usize {
        self.snapshot().iter().map(|b| b.cells.len() * 2 + b.matrix.bytes()).sum()
    }

    /// How the table's first block keeps its compiled matrix: `i32` or `packed27`.
    pub fn matrix_storage(&self) -> &'static str {
        self.snapshot().first().map_or("i32", |b| b.matrix.label())
    }

    /// Bytes of a call's buffers: the requests' words, the sums and the coefficients.
    pub fn call_bytes(&self, count: usize) -> usize {
        count * ((self.shape.rows + KEY_WORDS) * 8 + self.shape.cols * 12)
    }

    /// Column block `k` replaced by a copy of `cells` (column-major) and `matrix` (row-major), the matrix kept as the
    /// tuning says (bit-packing it is part of the copy). `copy` is the time.
    pub fn write_block(&self, k: usize, cells: &[u16], matrix: &[i32]) -> Result<WriteTiming, String> {
        let t = Instant::now();
        let block = Block::new(cells.to_vec(), matrix.to_vec(), &self.tuning);
        let copy = ms(t.elapsed());
        let t = Instant::now();
        self.install_block(k, Arc::new(block))?;
        Ok(WriteTiming { copy, layout: ms(t.elapsed()) })
    }

    /// Whether `block` can be column block `k` of this table and be read as the tuning says.
    fn fits(&self, k: usize, block: &Block) -> Result<(), String> {
        if k >= self.shape.cols / D || block.cells.len() != self.shape.rows * D || block.matrix.len() != D * KEY_WORDS {
            return Err(format!("block {k}: not a column block of this table"));
        }
        let readable = match self.tuning.pack {
            Pack::Tile => !matches!(block.matrix, Matrix::Upstream(_)),
            Pack::Tile8 | Pack::Direct => matches!(block.matrix, Matrix::Packed27(_)),
            Pack::Each => matches!(block.matrix, Matrix::Upstream(_)),
        };
        if !readable {
            return Err(format!("block {k}: pack={} does not read a matrix kept as {}", self.tuning.pack.label(), block.matrix.label()));
        }
        Ok(())
    }

    /// Column block `k` replaced by `block`: nothing is copied. Calls already running keep the old block.
    pub fn install_block(&self, k: usize, block: Arc<Block>) -> Result<(), String> {
        self.fits(k, &block)?;
        let mut blocks = self.blocks.write().unwrap();
        blocks[k] = block;
        // Hints kept for this position belonged to the block just replaced.
        let mut hints = self.hints.lock().unwrap();
        if hints.as_ref().is_some_and(|h| h.k == k) {
            *hints = None;
        }
        Ok(())
    }

    /// Column block `k` as published now.
    pub fn block(&self, k: usize) -> Result<Arc<Block>, String> {
        self.blocks.read().unwrap().get(k).cloned().ok_or_else(|| format!("block {k}: not a column block of this table"))
    }

    /// Column block `k` as published now and, when the table keeps the hints of exactly that block, those hints,
    /// taken out: the caller owns them, so an update that fails or loses to another writer leaves no hints behind
    /// (the next update compiles the block whole), never hints of the wrong cells.
    pub fn take_hints(&self, k: usize) -> Result<(Arc<Block>, Option<Vec<Vec<u64>>>, HintLookup), String> {
        let blocks = self.blocks.read().unwrap();
        let base = blocks.get(k).cloned().ok_or_else(|| format!("block {k}: not a column block of this table"))?;
        let mut hints = self.hints.lock().unwrap();
        let found = match hints.as_ref() {
            None => HintLookup::Cold,
            Some(h) if h.k != k => HintLookup::OtherBlock,
            Some(h) if Arc::ptr_eq(&h.base, &base) => HintLookup::Hit,
            Some(_) => HintLookup::Stale,
        };
        let taken = match found {
            HintLookup::Hit => hints.take().map(|h| h.columns),
            HintLookup::Stale => {
                *hints = None;
                None
            }
            _ => None,
        };
        Ok((base, taken, found))
    }

    /// Column block `k` replaced by `block` if it is still `base`, the block the writer started from: `false`, and
    /// nothing changes, when another writer published first. `hints`, the exact hints of `block`'s cells, become
    /// the table's kept hints in the same step (they replace another block's); without them, hints kept for this
    /// position are dropped.
    pub fn publish(&self, k: usize, base: &Arc<Block>, block: Arc<Block>, hints: Option<Vec<Vec<u64>>>) -> Result<bool, String> {
        self.fits(k, &block)?;
        if hints.as_ref().is_some_and(|h| h.len() != D || h.iter().any(|c| c.len() != D)) {
            return Err(format!("block {k}: hints are 2,048 columns of 2,048 words"));
        }
        let mut blocks = self.blocks.write().unwrap();
        if !Arc::ptr_eq(&blocks[k], base) {
            return Ok(false);
        }
        blocks[k] = block.clone();
        let mut kept = self.hints.lock().unwrap();
        match hints {
            Some(columns) => *kept = Some(Hints { k, base: block, columns }),
            None if kept.as_ref().is_some_and(|h| h.k == k) => *kept = None,
            None => {}
        }
        Ok(true)
    }

    /// The position whose hints the table keeps, and their bytes.
    pub fn hints_kept(&self) -> Option<(usize, usize)> {
        self.hints.lock().unwrap().as_ref().map(|h| (h.k, h.columns.iter().map(|c| c.len() * 8).sum()))
    }

    /// A copy of the hints kept for block `k`, for comparing them with a whole computation.
    pub fn hints_of(&self, k: usize) -> Option<Vec<Vec<u64>>> {
        self.hints.lock().unwrap().as_ref().filter(|h| h.k == k).map(|h| h.columns.clone())
    }

    /// Drops the hints the table keeps: the next update of any block compiles it whole.
    pub fn drop_hints(&self) {
        *self.hints.lock().unwrap() = None;
    }

    fn check(&self, requests: &[u8], count: usize) -> Result<usize, String> {
        let each = request_bytes(self.shape.rows);
        if count == 0 || requests.len() != count * each {
            return Err(format!("{count} requests to this table are {} bytes, got {}", count * each, requests.len()));
        }
        for (i, r) in requests.chunks_exact(each).enumerate() {
            if &r[..4] != b"RNQ3" || r[4..36] != self.shape.setup_id {
                return Err(format!("request {i} is not for this table's setup (magic or setup id)"));
            }
        }
        Ok(each)
    }

    fn selection(&self, requests: &[u8], each: usize) -> Words {
        Words::read(requests, each, self.shape.rows, SELECTION_OFFSET, QUERY_BITS, QUERY_SHIFT)
    }

    fn keys(&self, requests: &[u8], each: usize) -> Words {
        Words::read(requests, each, KEY_WORDS, KEY_OFFSET, KEY_BITS, 0)
    }

    /// The table's blocks as they are now: what one call reads, whatever is installed meanwhile.
    fn snapshot(&self) -> Vec<Arc<Block>> {
        self.blocks.read().unwrap().clone()
    }

    /// One pass: every tile's sums handed to `store(column, sums of that column per request)`. `of(block, first,
    /// count, scratch)` gives a block's values `first..first + count` (cells, or matrix entries, which a packed
    /// matrix unpacks into `scratch`).
    #[allow(clippy::too_many_arguments)]
    fn pass<E: Element + Send>(
        &self,
        blocks: &[Arc<Block>],
        of: impl for<'a> Fn(&'a Block, usize, usize, &'a mut Vec<E>) -> &'a [E] + Sync,
        per: usize,
        band: usize,
        seg: usize,
        w: &Words,
        count: usize,
        store: impl Fn(usize, &[u64]) + Sync,
    ) {
        let simd = self.simd;
        let seg = if seg == 0 { per } else { seg.min(per) };
        let bias = if E::BIASED { w.bias(seg) } else { Vec::new() };
        blocks.par_iter().enumerate().for_each(|(k, block)| {
            (0..D.div_ceil(band)).into_par_iter().for_each_init(
                || (vec![0u64; band * count], Vec::new()),
                |(sums, scratch), i| {
                    let elements = band.min(D - i * band);
                    let data = of(block, i * band * per, elements * per, scratch);
                    let sums = &mut sums[..elements * count];
                    sums.fill(0);
                    tile_on(simd, data, per, seg, w, &bias, count, sums);
                    for (j, s) in sums.chunks_exact(count).enumerate() {
                        store(k * D + i * band + j, s);
                    }
                },
            );
        });
    }

    /// The packing: every block's `H_k · K`, each sum handed to `store(column, request, sum modulo 2^64)` once, in the
    /// way the tuning names.
    fn packing(&self, blocks: &[Arc<Block>], keys: &Words, count: usize, store: impl Fn(usize, usize, u64) + Sync) {
        let (pband, pseg) = (self.tuning.pband, self.tuning.pseg);
        let each_request = |c: usize, sums: &[u64]| sums.iter().enumerate().for_each(|(g, &s)| store(c, g, s));
        match self.tuning.pack {
            Pack::Tile => self.pass(blocks, matrix_of, KEY_WORDS, pband, pseg, keys, count, each_request),
            Pack::Tile8 => self.pass(blocks, matrix_of_eight, KEY_WORDS, pband, pseg, keys, count, each_request),
            Pack::Direct => {
                let words = keys.whole();
                blocks.par_iter().enumerate().for_each(|(k, block)| {
                    let Matrix::Packed27(bytes) = &block.matrix else { unreachable!("`fits` lets in no other storage") };
                    (0..D.div_ceil(DIRECT_ROWS)).into_par_iter().for_each(|i| {
                        packed_tile(bytes, i * DIRECT_ROWS, &words, |r, g, s| store(k * D + i * DIRECT_ROWS + r, g, s))
                    });
                });
            }
            Pack::Each => {
                let words = keys.whole();
                blocks.par_iter().enumerate().for_each(|(k, block)| {
                    let Matrix::Upstream(matrix) = &block.matrix else { unreachable!("`fits` lets in no other storage") };
                    words.par_chunks_exact(KEY_WORDS).enumerate().for_each(|(g, y)| {
                        let product = matrix.multiply(y).expect("key words below 2^54");
                        product.iter().enumerate().for_each(|(r, &s)| store(k * D + r, g, s));
                    });
                });
            }
        }
    }

    /// The first pass into `partial` (`[request][column]`, unmasked), then the packing added and each sum rounded
    /// to 22 bits into the returned coefficients (`[request][column]`).
    fn compute(&self, selection: &Words, keys: &Words, count: usize) -> (Vec<u32>, PassTiming) {
        let (rows, cols) = (self.shape.rows, self.shape.cols);
        let mut partial = vec![0u64; count * cols];
        let mut coefficients = vec![0u32; count * cols];
        let blocks = self.snapshot();
        let t = Instant::now();
        let p = Shared::new(&mut partial);
        // SAFETY (both passes): a tile owns its columns, so no two threads touch the same element.
        self.pass(&blocks, cells_of, rows, self.tuning.band, self.tuning.seg, selection, count, |c, sums| {
            for (g, &s) in sums.iter().enumerate() {
                unsafe { p.set(g * cols + c, s) }
            }
        });
        let scan = ms(t.elapsed());
        let t = Instant::now();
        let out = Shared::new(&mut coefficients);
        self.packing(&blocks, keys, count, |c, g, s| {
            let v = unsafe { p.get(g * cols + c) }.wrapping_add(s) & MASK54;
            unsafe { out.set(g * cols + c, ((v + (1 << 31)) >> 32) as u32 & 0x3f_ffff) }
        });
        (coefficients, PassTiming { scan, pack: ms(t.elapsed()) })
    }

    /// The answers to `count` requests laid end to end, and the call's times. `copy_in`, `finish` and `copy_out`
    /// stay zero: there is no device to copy to, and the rounding is part of the packing pass.
    pub fn respond(&self, requests: &[u8], count: usize) -> Result<(Vec<Vec<u8>>, CallTiming), String> {
        let wall = Instant::now();
        let each = self.check(requests, count)?;
        let t = Instant::now();
        let (selection, keys) = rayon::join(|| self.selection(requests, each), || self.keys(requests, each));
        let parse = ms(t.elapsed());
        let ((digests, hash), (coefficients, pass)) = rayon::join(
            || {
                let t = Instant::now();
                (self.shape.digests(requests), ms(t.elapsed()))
            },
            || self.compute(&selection, &keys, count),
        );
        let t = Instant::now();
        let answers = self.shape.answers(&coefficients, &digests);
        let serialize = ms(t.elapsed());
        let timing = CallTiming { wall: ms(wall.elapsed()), parse, scan: pass.scan, pack: pass.pack, device: pass.scan + pass.pack, hash, serialize, ..Default::default() };
        Ok((answers, timing))
    }

    /// The first pass alone, unrounded: `[request][column]`, each `Σ_r cell[r, column] · (x_r << 5) mod 2^54`.
    pub fn first_pass(&self, requests: &[u8], count: usize) -> Result<Vec<u64>, String> {
        let each = self.check(requests, count)?;
        let w = self.selection(requests, each);
        Ok(self.words(cells_of, self.shape.rows, self.tuning.band, self.tuning.seg, &w, count))
    }

    /// The packing product alone, unrounded: `[request][column]`, each block's `H_k · K mod 2^54`.
    pub fn packing_product(&self, requests: &[u8], count: usize) -> Result<Vec<u64>, String> {
        let each = self.check(requests, count)?;
        let (w, cols) = (self.keys(requests, each), self.shape.cols);
        let mut out = vec![0u64; count * cols];
        let o = Shared::new(&mut out);
        // SAFETY: every sum is stored once.
        self.packing(&self.snapshot(), &w, count, |c, g, s| unsafe { o.set(g * cols + c, s & MASK54) });
        Ok(out)
    }

    fn words<E: Element + Send>(&self, of: impl for<'a> Fn(&'a Block, usize, usize, &'a mut Vec<E>) -> &'a [E] + Sync, per: usize, band: usize, seg: usize, w: &Words, count: usize) -> Vec<u64> {
        let cols = self.shape.cols;
        let mut out = vec![0u64; count * cols];
        let o = Shared::new(&mut out);
        self.pass(&self.snapshot(), of, per, band, seg, w, count, |c, sums| {
            for (g, &s) in sums.iter().enumerate() {
                // SAFETY: a tile owns its columns.
                unsafe { o.set(g * cols + c, s & MASK54) }
            }
        });
        out
    }

    /// The two passes of a call of `count` requests, timed: for trying tunings.
    pub fn time_passes(&self, requests: &[u8], count: usize) -> Result<(Vec<Vec<u8>>, PassTiming), String> {
        let each = self.check(requests, count)?;
        let (selection, keys) = (self.selection(requests, each), self.keys(requests, each));
        let (coefficients, pass) = self.compute(&selection, &keys, count);
        Ok((self.shape.answers(&coefficients, &self.shape.digests(requests)), pass))
    }
}
