from typing import Literal, Optional, TypedDict
import numpy as np
from numpy.typing import NDArray

__version__: str

QuantizeDType = Literal["f32", "u8"]

class BuildStatsDict(TypedDict):
    path: str
    n_docs: int
    n_stored: int
    p_parents: int
    c_leaves: int
    dims: int
    seam_m: int
    dtype: QuantizeDType
    rep_ratio: float
    cross_parent_edge_pct: float
    index_bytes: int

class SimdKernelsDict(TypedDict):
    f32: str
    u8: str

def build(
    vectors: NDArray[np.float32],
    out_path: str,
    doc_ids: Optional[NDArray[np.uint32]] = None,
    dims: Optional[int] = None,
    parents: int = 32,
    children: int = 32,
    seam_m: int = 16,
    rep_budget: float = 0.20,
    quantize: QuantizeDType = "f32",
    iters: int = 15,
    seed: int = 42,
    use_greedy_walk: bool = True,
) -> BuildStatsDict:
    """Build a `.tssl` v1 index from a 2D C-contiguous float32 array and write it to `out_path`."""
    ...

def active_simd_kernels() -> SimdKernelsDict:
    """Return the runtime-selected SIMD kernels for `f32` and `u8` dot products."""
    ...

class Index:
    """Loaded or in-memory `.tssl` v1 M4 vector search index."""

    @staticmethod
    def build(
        vectors: NDArray[np.float32],
        doc_ids: Optional[NDArray[np.uint32]] = None,
        dims: Optional[int] = None,
        parents: int = 32,
        children: int = 32,
        seam_m: int = 16,
        rep_budget: float = 0.20,
        quantize: QuantizeDType = "f32",
        iters: int = 15,
        seed: int = 42,
        use_greedy_walk: bool = True,
    ) -> "Index":
        """Build an in-memory `Index` directly from a 2D C-contiguous float32 array."""
        ...

    @staticmethod
    def load(path: str, mmap: bool = False) -> "Index":
        """Load a `.tssl` v1 index from disk (`mmap=True` enables memory-mapped reads)."""
        ...

    @staticmethod
    def from_bytes(data: bytes) -> "Index":
        """Deserialize a `.tssl` v1 index from raw bytes."""
        ...

    def to_bytes(self) -> bytes:
        """Serialize this index to `.tssl` v1 bytes."""
        ...

    def save(self, path: str) -> None:
        """Write this index to disk in `.tssl` v1 format."""
        ...

    def search(
        self,
        query: NDArray[np.float32],
        k: int = 10,
        w: int = 12,
        k1: int = 4,
        hops: int = 1,
    ) -> tuple[NDArray[np.uint32], NDArray[np.float32]]:
        """Search top-`k` nearest neighbors for a single 1D float32 query vector."""
        ...

    def search_batch(
        self,
        queries: NDArray[np.float32],
        k: int = 10,
        w: int = 12,
        k1: int = 4,
        hops: int = 1,
    ) -> tuple[NDArray[np.uint32], NDArray[np.float32]]:
        """Search a 2D `(Q, D)` batch of float32 queries.

        Returns `(ids, scores)` with shape `(Q, k_eff)`. Unfilled tail slots (if fewer
        than `k_eff` candidates are visited) are padded with `0xFFFF_FFFF` and `-inf`.
        """
        ...

    @property
    def n_docs(self) -> int: ...
    @property
    def n_stored(self) -> int: ...
    @property
    def dims(self) -> int: ...
    @property
    def p_parents(self) -> int: ...
    @property
    def c_leaves(self) -> int: ...
    @property
    def seam_m(self) -> int: ...
    @property
    def dtype(self) -> QuantizeDType: ...
    @property
    def index_bytes(self) -> int: ...
    def __len__(self) -> int: ...
    def __repr__(self) -> str: ...
