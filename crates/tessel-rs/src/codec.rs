//! `.tssl` v1 little-endian binary format header, validation, serialization, and parsing.

use crate::config::DType;
use crate::error::TesselError;

pub const MAGIC: u32 = 0x4C53_5354; // ASCII "TSSL"
pub const VERSION: u32 = 1;
pub const HEADER_BYTES: usize = 48; // 12 x u32

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Header {
    pub magic: u32,
    pub version: u32,
    pub n_docs: u32,
    pub n_stored: u32,
    pub p_parents: u32,
    pub c_leaves: u32,
    pub dims: u32,
    pub seam_m: u32,
    pub dtype: DType,
    pub flags: u32,
    pub reserved_0: u32,
    pub reserved_1: u32,
}

impl Header {
    pub fn to_bytes(&self) -> [u8; HEADER_BYTES] {
        let mut out = [0u8; HEADER_BYTES];
        let words = [
            self.magic,
            self.version,
            self.n_docs,
            self.n_stored,
            self.p_parents,
            self.c_leaves,
            self.dims,
            self.seam_m,
            self.dtype.code(),
            self.flags,
            self.reserved_0,
            self.reserved_1,
        ];
        for (i, w) in words.iter().enumerate() {
            out[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
        }
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, TesselError> {
        if bytes.len() < HEADER_BYTES {
            return Err(TesselError::InvalidFormat(format!(
                "buffer too small for .tssl header: {} < {HEADER_BYTES}",
                bytes.len()
            )));
        }
        let read_u32 = |idx: usize| -> u32 {
            let off = idx * 4;
            u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
        };
        let magic = read_u32(0);
        if magic != MAGIC {
            return Err(TesselError::InvalidFormat(format!(
                "invalid .tssl magic: 0x{magic:08x} (expected 0x{MAGIC:08x})"
            )));
        }
        let version = read_u32(1);
        if version != VERSION {
            return Err(TesselError::InvalidFormat(format!(
                "unsupported .tssl version: {version} (expected {VERSION})"
            )));
        }
        let n_docs = read_u32(2);
        let n_stored = read_u32(3);
        let p_parents = read_u32(4);
        let c_leaves = read_u32(5);
        let dims = read_u32(6);
        let seam_m = read_u32(7);
        if c_leaves > u16::MAX as u32 {
            return Err(TesselError::InvalidFormat(format!(
                "c_leaves={c_leaves} exceeds u16::MAX ({})",
                u16::MAX
            )));
        }
        if n_docs == 0 || n_stored < n_docs || p_parents == 0 || c_leaves == 0 || dims == 0 {
            return Err(TesselError::InvalidFormat(format!(
                "invalid header dimensions: n_docs={n_docs}, n_stored={n_stored}, p_parents={p_parents}, c_leaves={c_leaves}, dims={dims}"
            )));
        }
        Ok(Header {
            magic,
            version,
            n_docs,
            n_stored,
            p_parents,
            c_leaves,
            dims,
            seam_m,
            dtype: DType::from_u32(read_u32(8))?,
            flags: read_u32(9),
            reserved_0: read_u32(10),
            reserved_1: read_u32(11),
        })
    }
}

#[derive(Debug, Clone)]
pub struct SectionOffsets {
    pub l1_centroids: usize,
    pub l0_centroids: usize,
    pub parent_offsets: usize,
    pub parent_children: usize,
    pub leaf_offsets: usize,
    pub quant_params: usize,
    pub doc_ids: usize,
    pub seam_neighbors: usize,
    pub seam_pad_bytes: usize,
    pub vectors: usize,
    pub total_bytes: usize,
}

/// Compute strictly 4-byte-aligned byte offsets for every `.tssl` v1 section.
pub fn compute_offsets(h: &Header) -> Result<SectionOffsets, TesselError> {
    let overflow =
        || TesselError::InvalidFormat("section byte-size overflow in .tssl header".into());

    let n_rep = h.n_stored as usize;
    let p = h.p_parents as usize;
    let c = h.c_leaves as usize;
    let d = h.dims as usize;
    let m = h.seam_m as usize;

    let l1_centroids = HEADER_BYTES;
    let l1_bytes = p
        .checked_mul(d)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(overflow)?;
    let l0_centroids = l1_centroids.checked_add(l1_bytes).ok_or_else(overflow)?;

    let l0_bytes = c
        .checked_mul(d)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(overflow)?;
    let parent_offsets = l0_centroids.checked_add(l0_bytes).ok_or_else(overflow)?;

    let po_bytes = p
        .checked_add(1)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(overflow)?;
    let parent_children = parent_offsets.checked_add(po_bytes).ok_or_else(overflow)?;

    let pc_bytes = c.checked_mul(4).ok_or_else(overflow)?;
    let leaf_offsets = parent_children.checked_add(pc_bytes).ok_or_else(overflow)?;

    let lo_bytes = c
        .checked_add(1)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(overflow)?;
    let quant_params = leaf_offsets.checked_add(lo_bytes).ok_or_else(overflow)?;

    let quant_bytes = if h.dtype == DType::U8 {
        d.checked_mul(8).ok_or_else(overflow)?
    } else {
        0
    };
    let doc_ids = quant_params.checked_add(quant_bytes).ok_or_else(overflow)?;

    let doc_bytes = n_rep.checked_mul(4).ok_or_else(overflow)?;
    let seam_neighbors = doc_ids.checked_add(doc_bytes).ok_or_else(overflow)?;

    let seam_raw_bytes = c
        .checked_mul(m)
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(overflow)?;
    let seam_pad_bytes = (4 - (seam_raw_bytes % 4)) % 4;
    let vectors = seam_neighbors
        .checked_add(seam_raw_bytes)
        .and_then(|v| v.checked_add(seam_pad_bytes))
        .ok_or_else(overflow)?;

    let vec_bytes = match h.dtype {
        DType::F32 => n_rep
            .checked_mul(d)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(overflow)?,
        DType::U8 => n_rep.checked_mul(d).ok_or_else(overflow)?,
    };
    let total_bytes = vectors.checked_add(vec_bytes).ok_or_else(overflow)?;

    Ok(SectionOffsets {
        l1_centroids,
        l0_centroids,
        parent_offsets,
        parent_children,
        leaf_offsets,
        quant_params,
        doc_ids,
        seam_neighbors,
        seam_pad_bytes,
        vectors,
        total_bytes,
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_tssl_v1(
    header: &Header,
    l1_centroids: &[f32],
    l0_centroids: &[f32],
    parent_offsets: &[u32],
    parent_children: &[u32],
    leaf_offsets: &[u32],
    dmin: &[f32],
    dscale: &[f32],
    doc_ids: &[u32],
    seam_neighbors: &[u16],
    vectors_f32: &[f32],
    vectors_u8: &[u8],
) -> Vec<u8> {
    let off = compute_offsets(header).expect("valid in-memory header offsets");
    let mut out = Vec::with_capacity(off.total_bytes);
    out.extend_from_slice(&header.to_bytes());
    push_f32_slice(&mut out, l1_centroids);
    push_f32_slice(&mut out, l0_centroids);
    push_u32_slice(&mut out, parent_offsets);
    push_u32_slice(&mut out, parent_children);
    push_u32_slice(&mut out, leaf_offsets);
    if header.dtype == DType::U8 {
        push_f32_slice(&mut out, dmin);
        push_f32_slice(&mut out, dscale);
    }
    push_u32_slice(&mut out, doc_ids);
    push_u16_slice(&mut out, seam_neighbors);
    out.resize(out.len() + off.seam_pad_bytes, 0);
    match header.dtype {
        DType::F32 => push_f32_slice(&mut out, vectors_f32),
        DType::U8 => out.extend_from_slice(vectors_u8),
    }
    debug_assert_eq!(out.len(), off.total_bytes);
    out
}

pub fn read_f32_vec(bytes: &[u8], offset: usize, count: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let o = offset + i * 4;
        out.push(f32::from_le_bytes([
            bytes[o],
            bytes[o + 1],
            bytes[o + 2],
            bytes[o + 3],
        ]));
    }
    out
}

pub fn read_u32_vec(bytes: &[u8], offset: usize, count: usize) -> Vec<u32> {
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let o = offset + i * 4;
        out.push(u32::from_le_bytes([
            bytes[o],
            bytes[o + 1],
            bytes[o + 2],
            bytes[o + 3],
        ]));
    }
    out
}

pub fn read_u16_vec(bytes: &[u8], offset: usize, count: usize) -> Vec<u16> {
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let o = offset + i * 2;
        out.push(u16::from_le_bytes([bytes[o], bytes[o + 1]]));
    }
    out
}

pub fn push_f32_slice(dst: &mut Vec<u8>, src: &[f32]) {
    for &x in src {
        dst.extend_from_slice(&x.to_le_bytes());
    }
}

pub fn push_u32_slice(dst: &mut Vec<u8>, src: &[u32]) {
    for &x in src {
        dst.extend_from_slice(&x.to_le_bytes());
    }
}

pub fn push_u16_slice(dst: &mut Vec<u8>, src: &[u16]) {
    for &x in src {
        dst.extend_from_slice(&x.to_le_bytes());
    }
}
