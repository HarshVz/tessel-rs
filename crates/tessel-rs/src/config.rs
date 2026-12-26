//! Configuration, statistics, and search result types for `tessel-rs`.

use crate::error::TesselError;

/// Vector storage precision inside a `.tssl` v1 index.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    F32 = 0,
    U8 = 1,
}

impl DType {
    pub fn from_u32(code: u32) -> Result<Self, TesselError> {
        match code {
            0 => Ok(DType::F32),
            1 => Ok(DType::U8),
            other => Err(TesselError::InvalidFormat(format!(
                "unsupported .tssl dtype code: {other}"
            ))),
        }
    }

    pub fn from_name(name: &str) -> Result<Self, TesselError> {
        match name {
            "f32" => Ok(DType::F32),
            "u8" => Ok(DType::U8),
            other => Err(TesselError::InvalidInput(format!(
                "unsupported quantize='{other}'; expected 'f32' or 'u8'"
            ))),
        }
    }

    pub fn code(self) -> u32 {
        self as u32
    }

    pub fn name(self) -> &'static str {
        match self {
            DType::F32 => "f32",
            DType::U8 => "u8",
        }
    }
}

/// Configuration for building a 2-level M4 `.tssl` index.
#[derive(Debug, Clone)]
pub struct BuildConfig {
    /// Optional Matryoshka prefix dimensionality (`<= in_dims`). `None` keeps all input dims.
    pub dims: Option<usize>,
    /// Number of L1 coarse parent clusters (`c1`).
    pub parents: usize,
    /// Number of L0 fine child leaves per parent (`c2`).
    pub children: usize,
    /// Sideways cross-parent seam neighbors per leaf (`m`).
    pub seam_m: usize,
    /// Budgeted boundary replication ratio (e.g. `0.20` replicates the top 20% most ambiguous vectors).
    pub rep_budget: f32,
    /// Stored vector quantization (`DType::F32` or `DType::U8`).
    pub dtype: DType,
    /// Spherical k-means iterations per level.
    pub iters: usize,
    /// Deterministic PRNG seed.
    pub seed: u64,
    /// Order packed leaves along a greedy nearest-neighbor walk to improve range coalescing.
    pub use_greedy_walk: bool,
}

impl Default for BuildConfig {
    fn default() -> Self {
        Self {
            dims: None,
            parents: 32,
            children: 32,
            seam_m: 16,
            rep_budget: 0.20,
            dtype: DType::F32,
            iters: 15,
            seed: 42,
            use_greedy_walk: true,
        }
    }
}

/// Summary statistics returned after building a `.tssl` index.
#[derive(Debug, Clone)]
pub struct BuildStats {
    pub n_docs: usize,
    pub n_stored: usize,
    pub p_parents: usize,
    pub c_leaves: usize,
    pub dims: usize,
    pub seam_m: usize,
    pub dtype: DType,
    pub rep_ratio: f32,
    pub cross_parent_edge_pct: f32,
    pub index_bytes: usize,
}

/// Runtime query routing and recall tuning parameters.
#[derive(Debug, Clone, Copy)]
pub struct SearchConfig {
    /// Number of top nearest neighbors to return.
    pub k: usize,
    /// Number of L0 leaves to scan after routing and seam hops.
    pub w: usize,
    /// Number of L1 coarse parents to open initially.
    pub k1: usize,
    /// Number of sideways seam-graph expansion hops (`h`).
    pub hops: usize,
}

impl Default for SearchConfig {
    fn default() -> Self {
        Self {
            k: 10,
            w: 12,
            k1: 4,
            hops: 1,
        }
    }
}

/// Single nearest-neighbor hit `(id, score)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SearchHit {
    pub id: u32,
    pub score: f32,
}

/// Per-query execution diagnostics.
#[derive(Debug, Clone, Copy, Default)]
pub struct SearchStats {
    pub spans: usize,
    pub pins_scored: usize,
    pub vecs_scored: usize,
}
