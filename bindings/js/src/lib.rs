use js_sys::{Array, Error as JsError, Float32Array, Object, Reflect, Uint32Array, Uint8Array};
use tessel_rs::{
    active_f32_kernel_name, active_u8_kernel_name, BuildConfig, DType, Index as CoreIndex,
    SearchConfig, SearchScratch, TesselError,
};
use wasm_bindgen::prelude::*;

#[wasm_bindgen(typescript_custom_section)]
const TS_TYPES: &'static str = r#"
export type QuantizeDType = "f32" | "u8";

export interface BuildOptions {
  docIds?: Uint32Array;
  dims?: number;
  parents?: number;
  children?: number;
  seamM?: number;
  repBudget?: number;
  quantize?: QuantizeDType;
  iters?: number;
  seed?: number;
  useGreedyWalk?: boolean;
}

export interface SearchHit {
  id: number;
  score: number;
}

export interface BatchSearchResult {
  ids: Uint32Array;
  scores: Float32Array;
  k: number;
}

export interface SimdKernels {
  f32: string;
  u8: string;
}
"#;

#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(typescript_type = "BuildOptions | undefined")]
    pub type JsBuildOptions;

    #[wasm_bindgen(typescript_type = "SearchHit[]")]
    pub type JsSearchHits;

    #[wasm_bindgen(typescript_type = "BatchSearchResult")]
    pub type JsBatchSearchResult;

    #[wasm_bindgen(typescript_type = "SimdKernels")]
    pub type JsSimdKernels;
}

fn to_js_err(err: TesselError) -> JsValue {
    JsError::new(&err.to_string()).into()
}

fn js_error(msg: impl AsRef<str>) -> JsValue {
    JsError::new(msg.as_ref()).into()
}

fn get_opt_prop(obj: &Object, key: &str) -> Result<Option<JsValue>, JsValue> {
    let val = Reflect::get(obj, &JsValue::from_str(key))?;
    if val.is_undefined() || val.is_null() {
        Ok(None)
    } else {
        Ok(Some(val))
    }
}

fn parse_usize(val: JsValue, name: &str) -> Result<usize, JsValue> {
    let f = val
        .as_f64()
        .ok_or_else(|| js_error(format!("options.{name} must be a non-negative integer")))?;
    if !f.is_finite() || f < 0.0 || f.fract() != 0.0 {
        return Err(js_error(format!(
            "options.{name} must be a non-negative integer"
        )));
    }
    Ok(f as usize)
}

fn parse_build_options(
    options: Option<JsBuildOptions>,
) -> Result<(BuildConfig, Option<Vec<u32>>), JsValue> {
    let mut cfg = BuildConfig::default();
    let mut doc_ids: Option<Vec<u32>> = None;

    if let Some(opts_val) = options {
        let js_val: JsValue = opts_val.into();
        if !js_val.is_undefined() && !js_val.is_null() {
            let obj = js_val
                .dyn_into::<Object>()
                .map_err(|_| js_error("options must be an object"))?;

            if let Some(v) = get_opt_prop(&obj, "docIds")? {
                let arr = v
                    .dyn_into::<Uint32Array>()
                    .map_err(|_| js_error("options.docIds must be a Uint32Array"))?;
                doc_ids = Some(arr.to_vec());
            }
            if let Some(v) = get_opt_prop(&obj, "dims")? {
                cfg.dims = Some(parse_usize(v, "dims")?);
            }
            if let Some(v) = get_opt_prop(&obj, "parents")? {
                cfg.parents = parse_usize(v, "parents")?;
            }
            if let Some(v) = get_opt_prop(&obj, "children")? {
                cfg.children = parse_usize(v, "children")?;
            }
            if let Some(v) = get_opt_prop(&obj, "seamM")? {
                cfg.seam_m = parse_usize(v, "seamM")?;
            }
            if let Some(v) = get_opt_prop(&obj, "repBudget")? {
                let f = v
                    .as_f64()
                    .ok_or_else(|| js_error("options.repBudget must be a number"))?;
                cfg.rep_budget = f as f32;
            }
            if let Some(v) = get_opt_prop(&obj, "quantize")? {
                let s = v
                    .as_string()
                    .ok_or_else(|| js_error("options.quantize must be 'f32' or 'u8'"))?;
                cfg.dtype = DType::from_name(&s).map_err(to_js_err)?;
            }
            if let Some(v) = get_opt_prop(&obj, "iters")? {
                cfg.iters = parse_usize(v, "iters")?;
            }
            if let Some(v) = get_opt_prop(&obj, "seed")? {
                cfg.seed = parse_usize(v, "seed")? as u64;
            }
            if let Some(v) = get_opt_prop(&obj, "useGreedyWalk")? {
                cfg.use_greedy_walk = v
                    .as_bool()
                    .ok_or_else(|| js_error("options.useGreedyWalk must be a boolean"))?;
            }
        }
    }

    Ok((cfg, doc_ids))
}

/// Package version string.
#[wasm_bindgen]
pub fn version() -> String {
    env!("CARGO_PKG_VERSION").to_string()
}

/// Return the active SIMD / scalar kernel names for `f32` and `u8` dot products.
#[wasm_bindgen(js_name = activeSimdKernels)]
pub fn active_simd_kernels() -> JsSimdKernels {
    let obj = Object::new();
    let _ = Reflect::set(
        &obj,
        &JsValue::from_str("f32"),
        &JsValue::from_str(active_f32_kernel_name()),
    );
    let _ = Reflect::set(
        &obj,
        &JsValue::from_str("u8"),
        &JsValue::from_str(active_u8_kernel_name()),
    );
    JsValue::from(obj).unchecked_into()
}

/// Loaded or freshly built `.tssl` v1 M4 vector search index.
#[wasm_bindgen]
pub struct TesselIndex {
    inner: CoreIndex,
    scratch: SearchScratch,
}

#[wasm_bindgen]
impl TesselIndex {
    /// Build an in-memory `.tssl` v1 index from a flat row-major `Float32Array` of shape `(nDocs, inDims)`.
    pub fn build(
        vectors: &Float32Array,
        #[wasm_bindgen(js_name = nDocs)] n_docs: usize,
        #[wasm_bindgen(js_name = inDims)] in_dims: usize,
        options: Option<JsBuildOptions>,
    ) -> Result<TesselIndex, JsValue> {
        let (cfg, doc_ids) = parse_build_options(options)?;
        let raw = vectors.to_vec();
        let (inner, _) =
            CoreIndex::build(&raw, n_docs, in_dims, doc_ids.as_deref(), &cfg).map_err(to_js_err)?;
        let scratch = inner.new_scratch(32, 64);
        Ok(TesselIndex { inner, scratch })
    }

    /// Deserialize a `.tssl` v1 index from a `Uint8Array` (e.g. built in Python, Rust, or JS).
    #[wasm_bindgen(js_name = fromBytes)]
    pub fn from_bytes(bytes: &Uint8Array) -> Result<TesselIndex, JsValue> {
        let raw = bytes.to_vec();
        let inner = CoreIndex::from_bytes(&raw).map_err(to_js_err)?;
        let scratch = inner.new_scratch(32, 64);
        Ok(TesselIndex { inner, scratch })
    }

    /// Serialize this index to `.tssl` v1 bytes.
    #[wasm_bindgen(js_name = toBytes)]
    pub fn to_bytes(&self) -> Uint8Array {
        let bytes = self.inner.to_bytes();
        Uint8Array::from(bytes.as_slice())
    }

    /// Search top-`k` nearest neighbors for a single `Float32Array` query vector.
    /// Defaults: `k = 10, w = 12, k1 = 4, hops = 1`.
    pub fn search(
        &mut self,
        query: &Float32Array,
        k: Option<usize>,
        w: Option<usize>,
        k1: Option<usize>,
        hops: Option<usize>,
    ) -> Result<JsSearchHits, JsValue> {
        let q = query.to_vec();
        let defaults = SearchConfig::default();
        let cfg = SearchConfig {
            k: k.unwrap_or(defaults.k),
            w: w.unwrap_or(defaults.w),
            k1: k1.unwrap_or(defaults.k1),
            hops: hops.unwrap_or(defaults.hops),
        };
        let (hits, _) = self
            .inner
            .try_search_with_scratch(&q, &cfg, &mut self.scratch)
            .map_err(to_js_err)?;

        let arr = Array::new_with_length(hits.len() as u32);
        for (i, hit) in hits.iter().enumerate() {
            let obj = Object::new();
            let _ = Reflect::set(
                &obj,
                &JsValue::from_str("id"),
                &JsValue::from_f64(hit.id as f64),
            );
            let _ = Reflect::set(
                &obj,
                &JsValue::from_str("score"),
                &JsValue::from_f64(hit.score as f64),
            );
            arr.set(i as u32, obj.into());
        }
        Ok(JsValue::from(arr).unchecked_into())
    }

    /// Search a flat row-major batch of `nQueries` queries (`nQueries * qDims` floats).
    /// Returns `{ ids: Uint32Array, scores: Float32Array, k: number }` of flat length `nQueries * k`.
    #[wasm_bindgen(js_name = searchBatch)]
    #[allow(clippy::too_many_arguments)]
    pub fn search_batch(
        &mut self,
        queries: &Float32Array,
        #[wasm_bindgen(js_name = nQueries)] n_queries: usize,
        #[wasm_bindgen(js_name = qDims)] q_dims: usize,
        k: Option<usize>,
        w: Option<usize>,
        k1: Option<usize>,
        hops: Option<usize>,
    ) -> Result<JsBatchSearchResult, JsValue> {
        let d = self.inner.header.dims as usize;
        if q_dims < d {
            return Err(js_error(format!(
                "queries have {q_dims} dims, expected at least {d}"
            )));
        }
        let expected = n_queries
            .checked_mul(q_dims)
            .ok_or_else(|| js_error("nQueries * qDims overflows usize"))?;
        let raw = queries.to_vec();
        if raw.len() != expected {
            return Err(js_error(format!(
                "queries length {} != nQueries ({n_queries}) * qDims ({q_dims})",
                raw.len()
            )));
        }

        let defaults = SearchConfig::default();
        let k_eff = k
            .unwrap_or(defaults.k)
            .max(1)
            .min(self.inner.header.n_docs as usize);
        let cfg = SearchConfig {
            k: k_eff,
            w: w.unwrap_or(defaults.w),
            k1: k1.unwrap_or(defaults.k1),
            hops: hops.unwrap_or(defaults.hops),
        };

        let mut all_ids = vec![u32::MAX; n_queries * k_eff];
        let mut all_scores = vec![f32::NEG_INFINITY; n_queries * k_eff];

        for qi in 0..n_queries {
            let q = &raw[qi * q_dims..(qi + 1) * q_dims];
            let (hits, _) = self.inner.search_with_scratch(q, &cfg, &mut self.scratch);
            let base = qi * k_eff;
            for (j, hit) in hits.iter().enumerate() {
                all_ids[base + j] = hit.id;
                all_scores[base + j] = hit.score;
            }
        }

        let obj = Object::new();
        let _ = Reflect::set(
            &obj,
            &JsValue::from_str("ids"),
            &Uint32Array::from(all_ids.as_slice()),
        );
        let _ = Reflect::set(
            &obj,
            &JsValue::from_str("scores"),
            &Float32Array::from(all_scores.as_slice()),
        );
        let _ = Reflect::set(
            &obj,
            &JsValue::from_str("k"),
            &JsValue::from_f64(k_eff as f64),
        );
        Ok(JsValue::from(obj).unchecked_into())
    }

    #[wasm_bindgen(getter, js_name = nDocs)]
    pub fn n_docs(&self) -> u32 {
        self.inner.header.n_docs
    }

    #[wasm_bindgen(getter, js_name = nStored)]
    pub fn n_stored(&self) -> u32 {
        self.inner.header.n_stored
    }

    #[wasm_bindgen(getter)]
    pub fn dims(&self) -> u32 {
        self.inner.header.dims
    }

    #[wasm_bindgen(getter, js_name = pParents)]
    pub fn p_parents(&self) -> u32 {
        self.inner.header.p_parents
    }

    #[wasm_bindgen(getter, js_name = cLeaves)]
    pub fn c_leaves(&self) -> u32 {
        self.inner.header.c_leaves
    }

    #[wasm_bindgen(getter, js_name = seamM)]
    pub fn seam_m(&self) -> u32 {
        self.inner.header.seam_m
    }

    #[wasm_bindgen(getter)]
    pub fn dtype(&self) -> String {
        self.inner.header.dtype.name().to_string()
    }

    #[wasm_bindgen(getter, js_name = indexBytes)]
    pub fn index_bytes(&self) -> usize {
        self.inner.file_bytes
    }
}
