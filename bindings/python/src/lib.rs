use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyOSError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

use tessel_rs::{
    active_f32_kernel_name, active_u8_kernel_name, BuildConfig, DType, Index as CoreIndex,
    SearchConfig, SearchScratch, TesselError,
};

type SearchResult<'py> = (Bound<'py, PyArray1<u32>>, Bound<'py, PyArray1<f32>>);
type BatchSearchResult<'py> = (Bound<'py, PyArray2<u32>>, Bound<'py, PyArray2<f32>>);

fn to_py_err(err: TesselError) -> PyErr {
    match err {
        TesselError::InvalidInput(msg) | TesselError::InvalidFormat(msg) => {
            PyValueError::new_err(msg)
        }
        TesselError::Io(e) => PyOSError::new_err(e.to_string()),
    }
}

#[allow(clippy::too_many_arguments)]
fn make_build_config(
    dims: Option<usize>,
    parents: usize,
    children: usize,
    seam_m: usize,
    rep_budget: f32,
    quantize: &str,
    iters: usize,
    seed: u64,
    use_greedy_walk: bool,
) -> PyResult<BuildConfig> {
    let dtype = DType::from_name(quantize).map_err(to_py_err)?;
    Ok(BuildConfig {
        dims,
        parents,
        children,
        seam_m,
        rep_budget,
        dtype,
        iters,
        seed,
        use_greedy_walk,
    })
}

/// Build a `.tssl` v1 index from a 2D C-contiguous `float32` array and write it to `out_path`.
#[pyfunction]
#[pyo3(signature = (
    vectors,
    out_path,
    doc_ids = None,
    dims = None,
    parents = 32,
    children = 32,
    seam_m = 16,
    rep_budget = 0.20,
    quantize = "f32",
    iters = 15,
    seed = 42,
    use_greedy_walk = true
))]
#[allow(clippy::too_many_arguments)]
fn build<'py>(
    py: Python<'py>,
    vectors: PyReadonlyArray2<'py, f32>,
    out_path: &str,
    doc_ids: Option<PyReadonlyArray1<'py, u32>>,
    dims: Option<usize>,
    parents: usize,
    children: usize,
    seam_m: usize,
    rep_budget: f32,
    quantize: &str,
    iters: usize,
    seed: u64,
    use_greedy_walk: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let shape = vectors.shape();
    let (n_docs, in_dims) = (shape[0], shape[1]);
    if !vectors.is_c_contiguous() {
        return Err(PyValueError::new_err(
            "vectors must be C-contiguous float32",
        ));
    }
    let vec_slice = vectors
        .as_slice()
        .map_err(|_| PyValueError::new_err("vectors must be C-contiguous float32"))?;
    let id_slice = match &doc_ids {
        Some(a) => {
            if !a.is_c_contiguous() {
                return Err(PyValueError::new_err("doc_ids must be contiguous uint32"));
            }
            Some(
                a.as_slice()
                    .map_err(|_| PyValueError::new_err("doc_ids must be contiguous uint32"))?,
            )
        }
        None => None,
    };

    let cfg = make_build_config(
        dims,
        parents,
        children,
        seam_m,
        rep_budget,
        quantize,
        iters,
        seed,
        use_greedy_walk,
    )?;

    let stats = tessel_rs::build(vec_slice, n_docs, in_dims, out_path, id_slice, &cfg)
        .map_err(to_py_err)?;

    let out = PyDict::new(py);
    out.set_item("path", out_path)?;
    out.set_item("n_docs", stats.n_docs)?;
    out.set_item("n_stored", stats.n_stored)?;
    out.set_item("p_parents", stats.p_parents)?;
    out.set_item("c_leaves", stats.c_leaves)?;
    out.set_item("dims", stats.dims)?;
    out.set_item("seam_m", stats.seam_m)?;
    out.set_item("dtype", stats.dtype.name())?;
    out.set_item("rep_ratio", stats.rep_ratio)?;
    out.set_item("cross_parent_edge_pct", stats.cross_parent_edge_pct)?;
    out.set_item("index_bytes", stats.index_bytes)?;
    Ok(out)
}

/// Return the active runtime-selected SIMD kernels for `f32` and `u8` scoring.
#[pyfunction]
fn active_simd_kernels<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("f32", active_f32_kernel_name())?;
    out.set_item("u8", active_u8_kernel_name())?;
    Ok(out)
}

/// Loaded or freshly built `.tssl` v1 vector search index.
#[pyclass]
struct Index {
    inner: CoreIndex,
    scratch: SearchScratch,
}

#[pymethods]
impl Index {
    /// Build an in-memory `Index` directly from a 2D C-contiguous `float32` NumPy array.
    #[staticmethod]
    #[pyo3(signature = (
        vectors,
        doc_ids = None,
        dims = None,
        parents = 32,
        children = 32,
        seam_m = 16,
        rep_budget = 0.20,
        quantize = "f32",
        iters = 15,
        seed = 42,
        use_greedy_walk = true
    ))]
    #[allow(clippy::too_many_arguments)]
    fn build(
        vectors: PyReadonlyArray2<'_, f32>,
        doc_ids: Option<PyReadonlyArray1<'_, u32>>,
        dims: Option<usize>,
        parents: usize,
        children: usize,
        seam_m: usize,
        rep_budget: f32,
        quantize: &str,
        iters: usize,
        seed: u64,
        use_greedy_walk: bool,
    ) -> PyResult<Self> {
        let shape = vectors.shape();
        let (n_docs, in_dims) = (shape[0], shape[1]);
        if !vectors.is_c_contiguous() {
            return Err(PyValueError::new_err(
                "vectors must be C-contiguous float32",
            ));
        }
        let vec_slice = vectors
            .as_slice()
            .map_err(|_| PyValueError::new_err("vectors must be C-contiguous float32"))?;
        let id_slice = match &doc_ids {
            Some(a) => {
                if !a.is_c_contiguous() {
                    return Err(PyValueError::new_err("doc_ids must be contiguous uint32"));
                }
                Some(
                    a.as_slice()
                        .map_err(|_| PyValueError::new_err("doc_ids must be contiguous uint32"))?,
                )
            }
            None => None,
        };

        let cfg = make_build_config(
            dims,
            parents,
            children,
            seam_m,
            rep_budget,
            quantize,
            iters,
            seed,
            use_greedy_walk,
        )?;

        let (inner, _) =
            CoreIndex::build(vec_slice, n_docs, in_dims, id_slice, &cfg).map_err(to_py_err)?;
        let scratch = inner.new_scratch(32, 64);
        Ok(Self { inner, scratch })
    }

    /// Load a `.tssl` v1 index from disk (`mmap=True` uses memory-mapped reads).
    #[staticmethod]
    #[pyo3(signature = (path, mmap = false))]
    fn load(py: Python<'_>, path: &str, mmap: bool) -> PyResult<Self> {
        let path_owned = path.to_string();
        let inner = py
            .allow_threads(move || CoreIndex::load(path_owned, mmap))
            .map_err(to_py_err)?;
        let scratch = inner.new_scratch(32, 64);
        Ok(Self { inner, scratch })
    }

    /// Deserialize a `.tssl` v1 index from a Python `bytes` buffer.
    #[staticmethod]
    fn from_bytes(data: &[u8]) -> PyResult<Self> {
        let inner = CoreIndex::from_bytes(data).map_err(to_py_err)?;
        let scratch = inner.new_scratch(32, 64);
        Ok(Self { inner, scratch })
    }

    /// Serialize this index to `.tssl` v1 bytes.
    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        let bytes = py.allow_threads(|| self.inner.to_bytes());
        PyBytes::new(py, &bytes)
    }

    /// Save this index to disk in `.tssl` v1 format.
    fn save(&self, py: Python<'_>, path: &str) -> PyResult<()> {
        let path_owned = path.to_string();
        py.allow_threads(move || self.inner.save(path_owned))
            .map_err(to_py_err)
    }

    /// Search top-`k` nearest neighbors for a single 1D `float32` query vector.
    /// Returns `(ids: np.ndarray[uint32], scores: np.ndarray[float32])`.
    #[pyo3(signature = (query, k = 10, w = 12, k1 = 4, hops = 1))]
    fn search<'py>(
        &mut self,
        py: Python<'py>,
        query: PyReadonlyArray1<'py, f32>,
        k: usize,
        w: usize,
        k1: usize,
        hops: usize,
    ) -> PyResult<SearchResult<'py>> {
        let q = query
            .as_slice()
            .map_err(|_| PyValueError::new_err("query must be contiguous float32"))?;
        let cfg = SearchConfig { k, w, k1, hops };
        let (hits, _) = self
            .inner
            .try_search_with_scratch(q, &cfg, &mut self.scratch)
            .map_err(to_py_err)?;
        let ids: Vec<u32> = hits.iter().map(|h| h.id).collect();
        let scores: Vec<f32> = hits.iter().map(|h| h.score).collect();
        Ok((ids.into_pyarray(py), scores.into_pyarray(py)))
    }

    /// Search a 2D batch of `Q` query vectors `(Q, D)`.
    /// Returns `(ids: np.ndarray[uint32, (Q, k_eff)], scores: np.ndarray[float32, (Q, k_eff)])`.
    /// Any unfilled tail slots (if fewer than `k_eff` candidates are visited) are padded with
    /// `0xFFFF_FFFF` and `-inf`.
    #[pyo3(signature = (queries, k = 10, w = 12, k1 = 4, hops = 1))]
    fn search_batch<'py>(
        &mut self,
        py: Python<'py>,
        queries: PyReadonlyArray2<'py, f32>,
        k: usize,
        w: usize,
        k1: usize,
        hops: usize,
    ) -> PyResult<BatchSearchResult<'py>> {
        let shape = queries.shape();
        let (n_q, q_dims) = (shape[0], shape[1]);
        let d = self.inner.header.dims as usize;
        if q_dims < d {
            return Err(PyValueError::new_err(format!(
                "queries have {q_dims} dims, expected at least {d}"
            )));
        }
        if !queries.is_c_contiguous() {
            return Err(PyValueError::new_err(
                "queries must be C-contiguous float32",
            ));
        }
        let q_slice = queries
            .as_slice()
            .map_err(|_| PyValueError::new_err("queries must be C-contiguous float32"))?;

        let k_eff = k.max(1).min(self.inner.header.n_docs as usize);
        let cfg = SearchConfig {
            k: k_eff,
            w,
            k1,
            hops,
        };

        let mut all_ids = vec![u32::MAX; n_q * k_eff];
        let mut all_scores = vec![f32::NEG_INFINITY; n_q * k_eff];

        for qi in 0..n_q {
            let q = &q_slice[qi * q_dims..(qi + 1) * q_dims];
            let (hits, _) = self.inner.search_with_scratch(q, &cfg, &mut self.scratch);
            let base = qi * k_eff;
            for (j, hit) in hits.iter().enumerate() {
                all_ids[base + j] = hit.id;
                all_scores[base + j] = hit.score;
            }
        }

        let ids_2d = all_ids.into_pyarray(py).reshape([n_q, k_eff])?;
        let scores_2d = all_scores.into_pyarray(py).reshape([n_q, k_eff])?;
        Ok((ids_2d, scores_2d))
    }

    #[getter]
    fn n_docs(&self) -> u32 {
        self.inner.header.n_docs
    }

    #[getter]
    fn n_stored(&self) -> u32 {
        self.inner.header.n_stored
    }

    #[getter]
    fn dims(&self) -> u32 {
        self.inner.header.dims
    }

    #[getter]
    fn p_parents(&self) -> u32 {
        self.inner.header.p_parents
    }

    #[getter]
    fn c_leaves(&self) -> u32 {
        self.inner.header.c_leaves
    }

    #[getter]
    fn seam_m(&self) -> u32 {
        self.inner.header.seam_m
    }

    #[getter]
    fn dtype(&self) -> &'static str {
        self.inner.header.dtype.name()
    }

    #[getter]
    fn index_bytes(&self) -> usize {
        self.inner.file_bytes
    }

    fn __len__(&self) -> usize {
        self.inner.header.n_docs as usize
    }

    fn __repr__(&self) -> String {
        format!(
            "Index(n_docs={}, n_stored={}, dims={}, dtype='{}', parents={}, leaves={}, seam_m={})",
            self.inner.header.n_docs,
            self.inner.header.n_stored,
            self.inner.header.dims,
            self.inner.header.dtype.name(),
            self.inner.header.p_parents,
            self.inner.header.c_leaves,
            self.inner.header.seam_m,
        )
    }
}

#[pymodule]
fn _tessel(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_function(wrap_pyfunction!(build, m)?)?;
    m.add_function(wrap_pyfunction!(active_simd_kernels, m)?)?;
    m.add_class::<Index>()?;
    Ok(())
}
