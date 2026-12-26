//! Load-time `128-byte`-aligned physical sub-layer weight cache, pre-decoded `nGPT` 1D scale
//! vectors, and `ChatML` / `<think>` stop-token metadata alignment for `Dory1.0`.
//!
//! `Dory1.0-4B` reuses its physical recurrent sub-layers across `n_loops` iterations (`1..=4`,
//! `112` virtual sub-layers over `72` or `40` physical sub-layers). [`DoryPhysicalCache`] repacks
//! each physical 2D projection matrix once at model load time into [`DoryCachedWeight`]
//! (wrapping `jero_kernels_rvv::RepackedWeight` when `with-kernels` is enabled) and decodes all
//! 1D `nGPT` vectors (`sqk`, `suv`, `attn_alpha`, `mlp_alpha`, `attn_gate`, `mlp_gate`, and
//! optional `output_scale`) once into `128-byte`-aligned `f32` storage ([`AlignedF32Vec`]).

use std::borrow::Cow;
use std::collections::{HashMap, VecDeque};
use std::ops::Deref;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{OnceLock, RwLock};

#[cfg(feature = "with-kernels")]
use jero_core::ScratchWorkspace;
use jero_core::{GgufArray, GgufFile, K3Error, ModelWeights, QuantType, StopCriteria, TensorView};
#[cfg(all(feature = "with-kernels", not(miri)))]
use jero_kernels_rvv::matmul_prequant_q8_parallel;
#[cfg(feature = "with-kernels")]
use jero_kernels_rvv::{
    PreQuantizedInput, QuantizedActQ8, QuantizedActQ8View, RepackedWeight, gemm_repacked_f32,
    gemm_repacked_rows, precompute_rope_inv_freq,
};
#[cfg(not(miri))]
use rayon::prelude::*;

use crate::quant;
use crate::recipe::{DoryRecipe, DorySubLayerKind, f16_bits_to_f32_finite};

/// Canonical Dory1.0 beginning-of-sequence token string (`"<s>"`).
pub const DORY_BOS_TOKEN: &str = "<s>";

/// Canonical Dory1.0 end-of-turn / end-of-sequence `ChatML` stop token string (`"<|im_end|>"`).
pub const DORY_EOS_TOKEN: &str = "<|im_end|>";

/// Canonical `ChatML` turn-start token string (`"<|im_start|>"`).
pub const DORY_IM_START_TOKEN: &str = "<|im_start|>";

/// Opening delimiter for Dory1.0 reasoning spans (`"<think>"`).
pub const DORY_THINK_OPEN_TOKEN: &str = "<think>";

/// Closing delimiter for Dory1.0 reasoning spans (`"</think>"`).
pub const DORY_THINK_CLOSE_TOKEN: &str = "</think>";

/// Canonical suffix appended under `"medium"` reasoning effort in Dory1.0 `ChatML` formatting.
pub const DORY_MEDIUM_REASONING_SUFFIX: &str = " {reasoning effort: efficient}";

/// Number of `f32` scalars contained in a single `128-byte`-aligned block (`128 / 4 = 32`).
const F32_PER_ALIGNED128: usize = 32;

/// A `128-byte`-aligned block of `32` `f32` scalars (`128` bytes total, zero padding).
#[repr(C, align(128))]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AlignedF32Block(pub [f32; F32_PER_ALIGNED128]);

impl Default for AlignedF32Block {
    fn default() -> Self {
        Self::zeroed()
    }
}

impl AlignedF32Block {
    /// Returns a zero-initialized `128-byte`-aligned `f32` block.
    #[must_use]
    pub const fn zeroed() -> Self {
        Self([0.0_f32; F32_PER_ALIGNED128])
    }
}

const _: () = {
    assert!(size_of::<AlignedF32Block>() == 128);
    assert!(align_of::<AlignedF32Block>() == 128);
};

#[repr(C, align(128))]
#[derive(Debug, Clone, Copy)]
struct RawAligned128([u8; 128]);

impl Default for RawAligned128 {
    fn default() -> Self {
        Self([0_u8; 128])
    }
}

const MAX_CACHED_SCALE_VECTORS: usize = 2048;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct ScaleCacheKey {
    ptr: usize,
    byte_len: usize,
    quant: QuantType,
    expected_len: usize,
    fingerprint: u64,
}

#[derive(Debug, Default)]
struct ScaleVectorCache {
    entries: HashMap<ScaleCacheKey, AlignedF32Vec>,
    order: VecDeque<ScaleCacheKey>,
}

static SCALE_VECTOR_CACHE: OnceLock<RwLock<ScaleVectorCache>> = OnceLock::new();
static SCALE_CACHE_HITS: AtomicUsize = AtomicUsize::new(0);

fn scale_vector_cache() -> &'static RwLock<ScaleVectorCache> {
    SCALE_VECTOR_CACHE.get_or_init(|| RwLock::new(ScaleVectorCache::default()))
}

fn fingerprint_scale_bytes(raw: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64 ^ (raw.len() as u64);
    for &b in raw {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

/// Returns the number of cached 1D norm/scale vectors currently stored in `OnceLock`.
#[must_use]
pub fn cached_scale_vector_count() -> usize {
    scale_vector_cache()
        .read()
        .map_or(0, |guard| guard.entries.len())
}

/// Returns the cumulative number of `OnceLock` 1D norm/scale vector cache hits.
#[must_use]
pub fn scale_cache_hits() -> usize {
    SCALE_CACHE_HITS.load(Ordering::Relaxed)
}

#[cfg(feature = "with-kernels")]
#[inline]
pub(crate) const fn is_iq_streaming_quant(quant: QuantType) -> bool {
    matches!(
        quant,
        QuantType::Q4_0
            | QuantType::Q4_1
            | QuantType::Q5_0
            | QuantType::Q5_1
            | QuantType::Q8_0
            | QuantType::Q2_K
            | QuantType::Q3_K
            | QuantType::Q4_K_M
            | QuantType::Q5_K
            | QuantType::Q6_K
            | QuantType::IQ4_NL
            | QuantType::IQ2_XXS
            | QuantType::IQ2_XS
            | QuantType::IQ2_S
            | QuantType::IQ1_S
            | QuantType::IQ1_M
            | QuantType::IQ3_XXS
            | QuantType::IQ3_S
            | QuantType::IQ4_XS
            | QuantType::NVFP4
            | QuantType::MXFP8
    )
}

/// Pre-decoded 1D `nGPT` scale vector backed by `128-byte`-aligned [`AlignedF32Block`] storage.
#[derive(Debug, Clone, PartialEq)]
pub struct AlignedF32Vec {
    len: usize,
    blocks: Vec<AlignedF32Block>,
}

impl Default for AlignedF32Vec {
    fn default() -> Self {
        Self::empty()
    }
}

impl AlignedF32Vec {
    /// Returns an empty `128-byte`-aligned `f32` vector.
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            len: 0,
            blocks: Vec::new(),
        }
    }

    /// Allocates and copies `values` into `128-byte`-aligned storage.
    #[must_use]
    pub fn from_slice(values: &[f32]) -> Self {
        if values.is_empty() {
            return Self::empty();
        }
        let mut out = Self::with_zeroed_len(values.len());
        out.as_mut_f32_capacity()[..values.len()].copy_from_slice(values);
        out
    }

    /// Allocates a `128-byte`-aligned vector of length `len` filled with finite `value`
    /// (`0.0` if non-finite).
    #[must_use]
    pub fn splat(value: f32, len: usize) -> Self {
        if len == 0 {
            return Self::empty();
        }
        let finite = if value.is_finite() { value } else { 0.0_f32 };
        let mut out = Self::with_zeroed_len(len);
        out.as_mut_f32_capacity()[..len].fill(finite);
        out
    }

    /// Validates and decodes a 1D `F32`/`F16`/`BF16` scale tensor from `weights` once into
    /// `128-byte`-aligned `f32` storage.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::TensorBoundsError`] on missing tensors, element count mismatch, or
    /// truncated backing bytes, or [`K3Error::CapabilityMismatch`] if `quant` is not
    /// `F32`, `F16`, or `BF16`.
    pub fn decode_tensor(
        weights: &dyn ModelWeights,
        name: &str,
        expected_len: usize,
    ) -> Result<Self, K3Error> {
        let view = weights.tensor(name)?;
        Self::decode_view_cached(&view, expected_len)
    }

    /// Validates, decodes, and caches a 1D `F32`/`F16`/`BF16` scale or norm tensor view in a
    /// `OnceLock`-backed cache keyed by tensor address, byte length, format, and fingerprint.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::TensorBoundsError`] on element count or byte length mismatch, or
    /// [`K3Error::CapabilityMismatch`] if `view.quant()` is not `F32`, `F16`, or `BF16`.
    pub fn decode_view_cached(view: &TensorView<'_>, expected_len: usize) -> Result<Self, K3Error> {
        let required_bytes = validate_1d_scale_view(view, expected_len)?;
        if expected_len == 0 {
            return Ok(Self::empty());
        }

        let raw = &view.as_bytes()[..required_bytes];
        let key = ScaleCacheKey {
            ptr: raw.as_ptr() as usize,
            byte_len: raw.len(),
            quant: view.quant(),
            expected_len,
            fingerprint: fingerprint_scale_bytes(raw),
        };
        if let Ok(guard) = scale_vector_cache().read()
            && let Some(cached) = guard.entries.get(&key)
        {
            let cloned = cached.clone();
            SCALE_CACHE_HITS.fetch_add(1, Ordering::Relaxed);
            return Ok(cloned);
        }

        let mut out = Self::with_zeroed_len(expected_len);
        let dst = &mut out.as_mut_f32_capacity()[..expected_len];

        match view.quant() {
            QuantType::F32 => {
                for (slot, chunk) in dst.iter_mut().zip(raw.chunks_exact(4)) {
                    let val = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    *slot = if val.is_finite() { val } else { 0.0_f32 };
                }
            }
            QuantType::F16 => {
                for (slot, chunk) in dst.iter_mut().zip(raw.chunks_exact(2)) {
                    let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                    *slot = f16_bits_to_f32_finite(bits);
                }
            }
            QuantType::BF16 => {
                for (slot, chunk) in dst.iter_mut().zip(raw.chunks_exact(2)) {
                    let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                    *slot = quant::bf16_to_f32_finite(bits);
                }
            }
            _ => unreachable!("validate_1d_scale_view permits only F32, F16, and BF16"),
        }

        if let Ok(mut guard) = scale_vector_cache().write()
            && !guard.entries.contains_key(&key)
        {
            while guard.entries.len() >= MAX_CACHED_SCALE_VECTORS {
                if let Some(evicted) = guard.order.pop_front() {
                    guard.entries.remove(&evicted);
                } else {
                    break;
                }
            }
            guard.order.push_back(key);
            guard.entries.insert(key, out.clone());
        }

        Ok(out)
    }

    /// Decodes `name` from `weights` if present, otherwise returns `Self::splat(default_val, expected_len)`.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error`] if `name` exists in `weights` but has invalid dimensions, format, or bytes.
    pub fn decode_tensor_or_default(
        weights: &dyn ModelWeights,
        name: &str,
        expected_len: usize,
        default_val: f32,
    ) -> Result<Self, K3Error> {
        if weights.contains_tensor(name) {
            Self::decode_tensor(weights, name, expected_len)
        } else {
            Ok(Self::splat(default_val, expected_len))
        }
    }

    /// Returns the number of `f32` elements stored in this vector.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if the vector contains zero elements.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns the required byte alignment (`128`).
    #[must_use]
    pub const fn alignment_bytes(&self) -> usize {
        align_of::<AlignedF32Block>()
    }

    /// Returns the total byte capacity occupied by the backing `128-byte`-aligned blocks.
    #[must_use]
    pub fn aligned_bytes(&self) -> usize {
        self.blocks
            .len()
            .saturating_mul(size_of::<AlignedF32Block>())
    }

    /// Returns `true` when the base pointer satisfies `ptr % 128 == 0`.
    #[must_use]
    pub fn is_aligned_128(&self) -> bool {
        (self.as_slice().as_ptr() as usize) % 128 == 0
    }

    /// Borrows the decoded `f32` elements as a `128-byte`-aligned slice.
    #[must_use]
    pub fn as_slice(&self) -> &[f32] {
        if self.len == 0 {
            // SAFETY: `NonNull::<AlignedF32Block>::dangling()` is `128-byte`-aligned (>= `4`)
            // and reading zero `f32` elements creates a valid empty aligned slice.
            return unsafe {
                core::slice::from_raw_parts(
                    core::ptr::NonNull::<AlignedF32Block>::dangling()
                        .as_ptr()
                        .cast::<f32>(),
                    0,
                )
            };
        }
        // SAFETY: `AlignedF32Block` is `#[repr(C, align(128))]` wrapping `[f32; 32]` with no
        // padding; `self.len <= self.blocks.len() * 32` is invariant-enforced in constructors.
        unsafe { core::slice::from_raw_parts(self.blocks.as_ptr().cast::<f32>(), self.len) }
    }

    fn with_zeroed_len(len: usize) -> Self {
        let block_count = len.div_ceil(F32_PER_ALIGNED128);
        Self {
            len,
            blocks: vec![AlignedF32Block::zeroed(); block_count],
        }
    }

    fn as_mut_f32_capacity(&mut self) -> &mut [f32] {
        let cap = self.blocks.len() * F32_PER_ALIGNED128;
        // SAFETY: `AlignedF32Block` is `#[repr(C, align(128))]` wrapping `[f32; 32]` with zero
        // padding, and `cap == self.blocks.len() * 32`.
        unsafe { core::slice::from_raw_parts_mut(self.blocks.as_mut_ptr().cast::<f32>(), cap) }
    }
}

impl Deref for AlignedF32Vec {
    type Target = [f32];

    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl AsRef<[f32]> for AlignedF32Vec {
    fn as_ref(&self) -> &[f32] {
        self.as_slice()
    }
}

/// Validates that a 1D scale tensor `view` has `expected_len` elements and valid `F32`/`F16`/`BF16`
/// byte storage, returning the required byte count.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] on shape/byte mismatches or [`K3Error::CapabilityMismatch`]
/// on unsupported quantization types.
pub(crate) fn validate_1d_scale_view(
    view: &TensorView<'_>,
    expected_len: usize,
) -> Result<usize, K3Error> {
    if view.num_elements() != expected_len {
        return Err(K3Error::TensorBoundsError {
            tensor_name: view.name().to_owned(),
            offset: view.offset(),
            byte_len: view.byte_len(),
            buffer_len: view.as_bytes().len(),
            reason: format!(
                "scale vector '{}' expected {expected_len} elements, got {}",
                view.name(),
                view.num_elements()
            ),
        });
    }
    let elem_bytes = match view.quant() {
        QuantType::F32 => 4,
        QuantType::F16 | QuantType::BF16 => 2,
        other => {
            return Err(K3Error::CapabilityMismatch {
                architecture: "dory".to_owned(),
                reason: format!(
                    "1D scale vector '{}' must be F32, F16, or BF16, got {other}",
                    view.name()
                ),
            });
        }
    };
    let required = expected_len.saturating_mul(elem_bytes);
    if view.as_bytes().len() < required {
        return Err(K3Error::TensorBoundsError {
            tensor_name: view.name().to_owned(),
            offset: view.offset(),
            byte_len: required,
            buffer_len: view.as_bytes().len(),
            reason: format!(
                "scale vector '{}' byte length {} smaller than required {required}",
                view.name(),
                view.as_bytes().len()
            ),
        });
    }
    Ok(required)
}

/// Load-time `128-byte`-aligned physical weight matrix stored inside [`DoryPhysicalSubLayer`].
///
/// When the `with-kernels` feature is active (default), quantized block formats (`Q4_0`, `Q4_1`,
/// `Q5_0`, `Q5_1`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K_M`, `Q5_K`, `Q6_K`, `IQ*`) are stored in
/// `128-byte`-aligned raw layout and stream directly through `jero_kernels_rvv` Q8 GEMV/GEMM
/// kernels without `RepackedWeight` heap expansion; dense float/half tensors (`F32`, `F16`, `BF16`)
/// wrap `jero_kernels_rvv::RepackedWeight`. When built with `--no-default-features`, it copies the
/// tensor bytes into `128-byte`-aligned storage once at load time and evaluates through the scalar
/// fallback kernels.
#[derive(Debug, Clone)]
pub struct DoryCachedWeight {
    #[cfg(feature = "with-kernels")]
    inner: Option<RepackedWeight>,
    tensor_name: String,
    quant: QuantType,
    rows: usize,
    cols: usize,
    byte_len: usize,
    nvfp4_global_scale: f32,
    blocks: Vec<RawAligned128>,
}

#[cfg(all(feature = "with-kernels", not(miri)))]
#[derive(Clone, Copy)]
struct SyncOutPtr {
    ptr: *mut f32,
    len: usize,
}

#[cfg(all(feature = "with-kernels", not(miri)))]
// SAFETY: Workers write strictly disjoint column ranges `[start..end)` inside `[m, rows]`.
unsafe impl Send for SyncOutPtr {}
#[cfg(all(feature = "with-kernels", not(miri)))]
// SAFETY: No two chunk tasks overlap in column index `start..end`.
unsafe impl Sync for SyncOutPtr {}

#[cfg(all(feature = "with-kernels", not(miri)))]
impl SyncOutPtr {
    /// # Safety
    ///
    /// Caller must ensure `start..start + src.len()` is disjoint across parallel chunks and
    /// `dst_off + src.len() <= self.len`.
    #[inline]
    unsafe fn write_row(self, row_m: usize, rows: usize, start: usize, src: &[f32]) {
        let dst_off = row_m * rows + start;
        debug_assert!(dst_off + src.len() <= self.len);
        // SAFETY: Verified non-overlapping column range within `[m, rows]`.
        let dst = unsafe { core::slice::from_raw_parts_mut(self.ptr.add(dst_off), src.len()) };
        dst.copy_from_slice(src);
    }
}

impl DoryCachedWeight {
    /// Repacks a 2D weight tensor view with expected `(expected_rows, expected_cols)` into a
    /// `128-byte`-aligned matrix cache entry.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::CapabilityMismatch`] if `view.quant()` is unsupported by `DoryRecipe`,
    /// or [`K3Error::TensorBoundsError`] on dimension or backing byte mismatches.
    pub fn from_tensor_view(
        view: &TensorView<'_>,
        expected_rows: usize,
        expected_cols: usize,
    ) -> Result<Self, K3Error> {
        Self::from_tensor_view_with_scale(view, expected_rows, expected_cols, 1.0_f32)
    }

    /// Repacks or stores a 2D weight tensor view with expected `(expected_rows, expected_cols)`
    /// into `128-byte`-aligned storage, attaching `nvfp4_global_scale` for `QuantType::NVFP4`
    /// streaming micro-blocks.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::CapabilityMismatch`] if `view.quant()` is unsupported by `DoryRecipe`
    /// or `nvfp4_global_scale` is non-finite for `NVFP4`, or [`K3Error::TensorBoundsError`] on
    /// dimension or backing byte mismatches.
    pub fn from_tensor_view_with_scale(
        view: &TensorView<'_>,
        expected_rows: usize,
        expected_cols: usize,
        nvfp4_global_scale: f32,
    ) -> Result<Self, K3Error> {
        if !DoryRecipe::is_supported_quant(view.quant()) {
            return Err(K3Error::unsupported_tensor_quant(
                "dory",
                view.name(),
                view.quant(),
            ));
        }
        if view.quant() == QuantType::NVFP4 && !nvfp4_global_scale.is_finite() {
            return Err(K3Error::CapabilityMismatch {
                architecture: "dory".to_owned(),
                reason: format!(
                    "non-finite NVFP4 global_scale ({nvfp4_global_scale}) for tensor '{}'",
                    view.name()
                ),
            });
        }
        quant::validate_2d_dims(view, expected_rows, expected_cols)?;

        #[cfg(feature = "with-kernels")]
        let (inner, byte_len, blocks) = if is_iq_streaming_quant(view.quant()) {
            let raw = view.as_bytes();
            let byte_len = raw.len();
            let mut blocks = vec![RawAligned128::default(); byte_len.div_ceil(128).max(1)];
            // SAFETY: `RawAligned128` is `#[repr(C, align(128))]` wrapping `[u8; 128]` with zero
            // padding; `byte_len <= blocks.len() * 128`.
            let dst = unsafe {
                core::slice::from_raw_parts_mut(blocks.as_mut_ptr().cast::<u8>(), byte_len)
            };
            dst.copy_from_slice(raw);
            (None, byte_len, blocks)
        } else {
            (
                Some(if cfg!(target_arch = "aarch64") {
                    RepackedWeight::from_tensor_with_half_limit(
                        view,
                        expected_rows,
                        expected_cols,
                        0,
                    )?
                } else {
                    RepackedWeight::from_tensor(view, expected_rows, expected_cols)?
                }),
                0_usize,
                Vec::new(),
            )
        };
        #[cfg(not(feature = "with-kernels"))]
        let (byte_len, blocks) = {
            let raw = view.as_bytes();
            let byte_len = raw.len();
            let mut blocks = vec![RawAligned128::default(); byte_len.div_ceil(128).max(1)];
            // SAFETY: `RawAligned128` is `#[repr(C, align(128))]` wrapping `[u8; 128]` with zero
            // padding; `byte_len <= blocks.len() * 128`.
            let dst = unsafe {
                core::slice::from_raw_parts_mut(blocks.as_mut_ptr().cast::<u8>(), byte_len)
            };
            dst.copy_from_slice(raw);
            (byte_len, blocks)
        };

        Ok(Self {
            #[cfg(feature = "with-kernels")]
            inner,
            tensor_name: view.name().to_owned(),
            quant: view.quant(),
            rows: expected_rows,
            cols: expected_cols,
            byte_len,
            nvfp4_global_scale,
            blocks,
        })
    }

    /// Loads `tensor_name` from `weights` and repacks or stages it for `(expected_rows, expected_cols)`,
    /// resolving optional `<tensor>.weight_scale_2` global scale when quantized as `NVFP4`.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error`] if `tensor_name` is missing, invalid, or has a non-finite `NVFP4` scale.
    pub fn load_from_weights(
        weights: &dyn ModelWeights,
        tensor_name: &str,
        expected_rows: usize,
        expected_cols: usize,
    ) -> Result<Self, K3Error> {
        let view = weights.tensor(tensor_name)?;
        let global_scale = if view.quant() == QuantType::NVFP4 {
            quant::resolve_nvfp4_global_scale(weights, view.name())?
        } else {
            1.0_f32
        };
        Self::from_tensor_view_with_scale(&view, expected_rows, expected_cols, global_scale)
    }

    /// Returns the global `NVFP4` scale multiplier (`1.0` for non-`NVFP4` or unscaled tensors).
    #[must_use]
    pub const fn nvfp4_global_scale(&self) -> f32 {
        self.nvfp4_global_scale
    }

    /// Borrows the underlying [`jero_kernels_rvv::RepackedWeight`] (`with-kernels` feature).
    ///
    /// # Panics
    ///
    /// Panics if called on a streaming `IQ*` weight matrix (`is_raw_iq() == true`).
    #[cfg(feature = "with-kernels")]
    #[must_use]
    pub fn repacked(&self) -> &RepackedWeight {
        self.inner
            .as_ref()
            .expect("streaming IQ* weights do not use RepackedWeight")
    }

    /// Returns `true` when this weight uses `128-byte`-aligned streaming `IQ*` backing rather than
    /// `RepackedWeight` tiles.
    #[cfg(feature = "with-kernels")]
    #[must_use]
    pub const fn is_raw_iq(&self) -> bool {
        self.inner.is_none()
    }

    /// Number of output rows `N`.
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// Number of logical input columns `K`.
    #[must_use]
    pub const fn cols(&self) -> usize {
        self.cols
    }

    /// Source GGUF [`QuantType`] prior to load-time repacking.
    #[must_use]
    pub const fn quant(&self) -> QuantType {
        self.quant
    }

    /// Total bytes occupied by this cached matrix's `128-byte`-aligned buffer.
    #[must_use]
    pub fn aligned_bytes(&self) -> usize {
        #[cfg(feature = "with-kernels")]
        if let Some(ref inner) = self.inner {
            return inner.aligned_bytes();
        }
        self.blocks.len().saturating_mul(size_of::<RawAligned128>())
    }

    /// Base pointer to the `128-byte`-aligned payload (`ptr as usize % 128 == 0`).
    #[must_use]
    pub fn payload_ptr(&self) -> *const u8 {
        #[cfg(feature = "with-kernels")]
        if let Some(ref inner) = self.inner {
            return inner.payload_ptr();
        }
        self.blocks.as_ptr().cast::<u8>()
    }

    #[inline]
    pub(crate) fn as_raw_matrix(&self) -> quant::RawWeightMatrix<'_> {
        // SAFETY: `RawAligned128` has no padding and `self.byte_len <= self.blocks.len() * 128`.
        let payload = unsafe {
            core::slice::from_raw_parts(self.blocks.as_ptr().cast::<u8>(), self.byte_len)
        };
        quant::RawWeightMatrix {
            name: &self.tensor_name,
            quant: self.quant,
            total_rows: self.rows,
            cols: self.cols,
            raw: payload,
            nvfp4_global_scale: self.nvfp4_global_scale,
        }
    }

    /// Concatenates compatible raw streaming matrices row-wise into one `128-byte`-aligned buffer
    /// so sibling projections (`Q/K/V/gate` or `gate/up`) share a single GEMV/GEMM dispatch.
    #[cfg(feature = "with-kernels")]
    #[must_use]
    pub(crate) fn try_concat_raw_streaming(name: &str, parts: &[&Self]) -> Option<Self> {
        let first = *parts.first()?;
        if !first.is_raw_iq()
            || quant::is_microfp_quant(first.quant)
            || first.quant == QuantType::I2_S
            || first.cols == 0
        {
            return None;
        }
        let mut total_rows = 0_usize;
        let mut total_bytes = 0_usize;
        for part in parts {
            if !part.is_raw_iq()
                || part.quant != first.quant
                || part.cols != first.cols
                || part.nvfp4_global_scale.to_bits() != first.nvfp4_global_scale.to_bits()
                || part.byte_len == 0
            {
                return None;
            }
            total_rows = total_rows.checked_add(part.rows)?;
            total_bytes = total_bytes.checked_add(part.byte_len)?;
        }
        let mut blocks = vec![RawAligned128::default(); total_bytes.div_ceil(128).max(1)];
        // SAFETY: `RawAligned128` has no padding and `total_bytes <= blocks.len() * 128`.
        let dst = unsafe {
            core::slice::from_raw_parts_mut(blocks.as_mut_ptr().cast::<u8>(), total_bytes)
        };
        let mut off = 0_usize;
        for part in parts {
            // SAFETY: Each `part.blocks` holds `part.byte_len` initialized bytes without padding.
            let src = unsafe {
                core::slice::from_raw_parts(part.blocks.as_ptr().cast::<u8>(), part.byte_len)
            };
            dst[off..off + part.byte_len].copy_from_slice(src);
            off += part.byte_len;
        }
        Some(Self {
            inner: None,
            tensor_name: name.to_owned(),
            quant: first.quant,
            rows: total_rows,
            cols: first.cols,
            byte_len: total_bytes,
            nvfp4_global_scale: first.nvfp4_global_scale,
            blocks,
        })
    }

    /// Evaluates single-token `M = 1` row-partitioned GEMV over repacked weights and an
    /// arena-backed [`QuantizedActQ8View`] with zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::TensorBoundsError`] if vector lengths mismatch.
    #[cfg(feature = "with-kernels")]
    pub(crate) fn project_m1_repacked(
        &self,
        output: &mut [f32],
        act: &QuantizedActQ8View<'_>,
        workers: usize,
    ) -> Result<(), K3Error> {
        if output.len() != self.rows {
            return Err(K3Error::TensorBoundsError {
                tensor_name: self.tensor_name.clone(),
                offset: 0,
                byte_len: size_of_val(output),
                buffer_len: self.rows,
                reason: format!(
                    "output len {} does not match cached weight rows {}",
                    output.len(),
                    self.rows
                ),
            });
        }
        let Some(ref inner) = self.inner else {
            return Err(K3Error::CapabilityMismatch {
                architecture: "dory".to_owned(),
                reason: format!(
                    "streaming IQ format {:?} requires project_m1_raw_with_input",
                    self.quant
                ),
            });
        };
        quant::project_repacked_rows_partitioned(output, inner, act, workers)
    }

    /// Evaluates single-token `M = 1` row-partitioned GEMV over streaming raw (`IQ*`) storage
    /// using caller-supplied `M1Activation` scratch.
    #[cfg(feature = "with-kernels")]
    pub(crate) fn project_m1_raw_with_input(
        &self,
        output: &mut [f32],
        act: &quant::M1Activation<'_>,
        workers: usize,
    ) -> Result<(), K3Error> {
        if output.len() != self.rows {
            return Err(K3Error::TensorBoundsError {
                tensor_name: self.tensor_name.clone(),
                offset: 0,
                byte_len: size_of_val(output),
                buffer_len: self.rows,
                reason: format!(
                    "output len {} does not match cached weight rows {}",
                    output.len(),
                    self.rows
                ),
            });
        }
        quant::project_raw_rows_partitioned(output, self.as_raw_matrix(), act, workers)
    }

    /// Evaluates single-token `M = 1` row-partitioned GEMV from scalar activation slices without
    /// per-token heap allocations (`--no-default-features` path).
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::TensorBoundsError`] if vector lengths mismatch.
    #[cfg(not(feature = "with-kernels"))]
    pub(crate) fn project_m1_prequantized(
        &self,
        output: &mut [f32],
        act: &quant::M1Activation<'_>,
        workers: usize,
    ) -> Result<(), K3Error> {
        if output.len() != self.rows {
            return Err(K3Error::TensorBoundsError {
                tensor_name: self.tensor_name.clone(),
                offset: 0,
                byte_len: size_of_val(output),
                buffer_len: self.rows,
                reason: format!(
                    "output len {} does not match cached weight rows {}",
                    output.len(),
                    self.rows
                ),
            });
        }
        quant::project_raw_rows_partitioned(output, self.as_raw_matrix(), act, workers)
    }

    /// Evaluates single-token matrix-vector projection `output = self * input` (`output.len() == self.rows()`,
    /// `input.len() == self.cols()`).
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::TensorBoundsError`] if vector lengths mismatch.
    pub fn project_f32(&self, output: &mut [f32], input: &[f32]) -> Result<(), K3Error> {
        if output.len() != self.rows {
            return Err(K3Error::TensorBoundsError {
                tensor_name: self.tensor_name.clone(),
                offset: 0,
                byte_len: size_of_val(output),
                buffer_len: self.rows,
                reason: format!(
                    "output len {} does not match cached weight rows {}",
                    output.len(),
                    self.rows
                ),
            });
        }
        self.project_prefix_f32(output, input)
    }

    /// Evaluates a leading-row prefix GEMV (`0 < output.len() <= self.rows()`).
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::TensorBoundsError`] on empty/oversized `output` or mismatched `input`.
    pub fn project_prefix_f32(&self, output: &mut [f32], input: &[f32]) -> Result<(), K3Error> {
        if input.len() != self.cols {
            return Err(K3Error::TensorBoundsError {
                tensor_name: self.tensor_name.clone(),
                offset: 0,
                byte_len: size_of_val(input),
                buffer_len: self.cols,
                reason: format!(
                    "input len {} does not match cached weight cols {}",
                    input.len(),
                    self.cols
                ),
            });
        }
        let workers = quant::effective_worker_count(None);
        #[cfg(feature = "with-kernels")]
        {
            if let Some(ref inner) = self.inner {
                let req = QuantizedActQ8View::scratch_bytes_for_row(self.cols);
                let mut ws = ScratchWorkspace::new(req)?;
                let view = QuantizedActQ8View::quantize_row_in_scratch(input, &mut ws)?;
                return quant::project_repacked_rows_partitioned(output, inner, &view, workers);
            }
            let raw_mat = self.as_raw_matrix();
            let act_bytes = quant::m1_act_scratch_bytes(self.cols);
            let mut ws = ScratchWorkspace::new(act_bytes.max(128))?;
            let scope = ws.scope();
            let act_raw = if act_bytes > 0 {
                scope.alloc_u8(act_bytes)?
            } else {
                &mut []
            };
            let act = quant::prepare_m1_activation(input, self.quant, act_raw)?;
            quant::project_raw_rows_partitioned(output, raw_mat, &act, workers)
        }
        #[cfg(not(feature = "with-kernels"))]
        {
            quant::project_matrix_rows_stack(output, self.as_raw_matrix(), input, workers)
        }
    }

    /// Evaluates batched multi-token GEMM (`[m, cols] x [rows, cols]^T -> [m, rows]`).
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::TensorBoundsError`] if dimensions mismatch.
    pub fn project_batch_f32(
        &self,
        output: &mut [f32],
        input: &[f32],
        m: usize,
    ) -> Result<(), K3Error> {
        #[cfg(feature = "with-kernels")]
        {
            if let Some(ref inner) = self.inner {
                return gemm_repacked_f32(output, inner, input, m);
            }
            let mut pq = PreQuantizedInput::new();
            pq.begin_batch(m, self.cols);
            self.project_batch_raw_iq(output, input, m, &mut pq)
        }
        #[cfg(not(feature = "with-kernels"))]
        {
            if m == 0 || input.len() != m.saturating_mul(self.cols) {
                return Err(K3Error::TensorBoundsError {
                    tensor_name: self.tensor_name.clone(),
                    offset: 0,
                    byte_len: size_of_val(input),
                    buffer_len: m.saturating_mul(self.cols).saturating_mul(size_of::<f32>()),
                    reason: format!(
                        "batched input len {} != m ({m}) * cols ({})",
                        input.len(),
                        self.cols
                    ),
                });
            }
            if output.len() != m.saturating_mul(self.rows) {
                return Err(K3Error::TensorBoundsError {
                    tensor_name: self.tensor_name.clone(),
                    offset: 0,
                    byte_len: size_of_val(output),
                    buffer_len: m.saturating_mul(self.rows).saturating_mul(size_of::<f32>()),
                    reason: format!(
                        "batched output len {} != m ({m}) * rows ({})",
                        output.len(),
                        self.rows
                    ),
                });
            }
            for r in 0..m {
                let x_row = &input[r * self.cols..(r + 1) * self.cols];
                let y_row = &mut output[r * self.rows..(r + 1) * self.rows];
                self.project_f32(y_row, x_row)?;
            }
            Ok(())
        }
    }

    /// Evaluates batched multi-token GEMM (`[M, cols] x [rows, cols]^T -> [M, rows]`) from a
    /// pre-quantized `QuantizedActQ8` activation buffer via `gemm_repacked_rows`.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::TensorBoundsError`] if dimensions mismatch.
    #[cfg(feature = "with-kernels")]
    fn project_batch_raw_iq(
        &self,
        output: &mut [f32],
        input: &[f32],
        m: usize,
        prequant: &mut PreQuantizedInput,
    ) -> Result<(), K3Error> {
        if m == 0
            || input.len() != m.saturating_mul(self.cols)
            || output.len() != m.saturating_mul(self.rows)
        {
            return Err(K3Error::TensorBoundsError {
                tensor_name: self.tensor_name.clone(),
                offset: 0,
                byte_len: size_of_val(output),
                buffer_len: m.saturating_mul(self.rows).saturating_mul(size_of::<f32>()),
                reason: format!(
                    "streaming IQ batched GEMM mismatch: m={m}, rows={}, cols={}, in={}, out={}",
                    self.rows,
                    self.cols,
                    input.len(),
                    output.len()
                ),
            });
        }
        let raw_mat = self.as_raw_matrix();
        let shape_2d = [self.cols, self.rows];
        let view =
            TensorView::from_bytes(&self.tensor_name, self.quant, &shape_2d, 0, raw_mat.raw)?;
        #[cfg(not(miri))]
        {
            if quant::is_microfp_quant(self.quant) {
                let workers = quant::effective_worker_count(None);
                for r in 0..m {
                    let x_row = &input[r * self.cols..(r + 1) * self.cols];
                    let y_row = &mut output[r * self.rows..(r + 1) * self.rows];
                    let act = quant::M1Activation {
                        input: x_row,
                        q8_0: &[],
                        q8_k: &[],
                    };
                    quant::project_raw_rows_partitioned(y_row, raw_mat, &act, workers)?;
                }
                return Ok(());
            }
            matmul_prequant_q8_parallel(output, &view, input, prequant, m)
        }
        #[cfg(miri)]
        {
            let _ = (&view, prequant);
            let workers = quant::effective_worker_count(None);
            let act_bytes = quant::m1_act_scratch_bytes(self.cols);
            let mut ws = ScratchWorkspace::new(act_bytes.max(128))?;
            for r in 0..m {
                ws.reset();
                let scope = ws.scope();
                let act_raw = if act_bytes > 0 {
                    scope.alloc_u8(act_bytes)?
                } else {
                    &mut []
                };
                let x_row = &input[r * self.cols..(r + 1) * self.cols];
                let y_row = &mut output[r * self.rows..(r + 1) * self.rows];
                let act = quant::prepare_m1_activation(x_row, self.quant, act_raw)?;
                quant::project_raw_rows_partitioned(y_row, raw_mat, &act, workers)?;
            }
            Ok(())
        }
    }

    /// Evaluates batched multi-token GEMM (`[M, cols] x [rows, cols]^T -> [M, rows]`) using
    /// pre-quantized `QuantizedActQ8` activations.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::CapabilityMismatch`] when called on streaming `IQ*` weights (use
    /// [`Self::project_batch_with_prequant`] instead), or [`K3Error::TensorBoundsError`] on
    /// dimension mismatch.
    #[cfg(feature = "with-kernels")]
    pub fn project_batch_act(
        &self,
        output: &mut [f32],
        act: &QuantizedActQ8,
    ) -> Result<(), K3Error> {
        let Some(ref inner) = self.inner else {
            return Err(K3Error::CapabilityMismatch {
                architecture: "dory".to_owned(),
                reason: format!(
                    "streaming IQ format {:?} requires project_batch_with_prequant",
                    self.quant
                ),
            });
        };
        #[cfg(not(miri))]
        let m = act.m();
        let rows = inner.rows();
        #[cfg(not(miri))]
        if rows >= 32 && m >= 1 && output.len() == m.saturating_mul(rows) {
            let workers = quant::effective_worker_count(None);
            if workers > 1 {
                let chunk_rows = quant::aligned_partition_rows(rows, workers * 2);
                if chunk_rows < rows {
                    if m == 1 {
                        return output.par_chunks_mut(chunk_rows).enumerate().try_for_each(
                            |(chunk_idx, out_chunk)| {
                                let start = chunk_idx * chunk_rows;
                                gemm_repacked_rows(
                                    out_chunk,
                                    inner,
                                    act,
                                    start..start + out_chunk.len(),
                                )
                            },
                        );
                    }
                    let out_ptr = SyncOutPtr {
                        ptr: output.as_mut_ptr(),
                        len: output.len(),
                    };
                    let n_chunks = rows.div_ceil(chunk_rows);
                    return (0..n_chunks).into_par_iter().try_for_each_init(
                        || vec![0.0_f32; m * chunk_rows],
                        |tmp, chunk_idx| -> Result<(), K3Error> {
                            let start = chunk_idx * chunk_rows;
                            let end = (start + chunk_rows).min(rows);
                            let sub_n = end - start;
                            let sub_out = &mut tmp[..m * sub_n];
                            gemm_repacked_rows(sub_out, inner, act, start..end)?;
                            for row_m in 0..m {
                                // SAFETY: `[start..end)` is disjoint across `chunk_idx` tasks.
                                unsafe {
                                    out_ptr.write_row(
                                        row_m,
                                        rows,
                                        start,
                                        &sub_out[row_m * sub_n..(row_m + 1) * sub_n],
                                    );
                                }
                            }
                            Ok(())
                        },
                    );
                }
            }
        }
        gemm_repacked_rows(output, inner, act, 0..rows)
    }

    /// Evaluates batched multi-token GEMM (`[M, cols] x [rows, cols]^T -> [M, rows]`) reusing
    /// either `act`'s `QuantizedActQ8` (for `RepackedWeight`) or `prequant` (`PreQuantizedInput`)
    /// when `self` uses streaming `IQ*` backing.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::TensorBoundsError`] if dimensions mismatch.
    #[cfg(feature = "with-kernels")]
    pub fn project_batch_with_prequant(
        &self,
        output: &mut [f32],
        act: &DoryBatchAct,
        prequant: &mut PreQuantizedInput,
    ) -> Result<(), K3Error> {
        if self.inner.is_some() {
            self.project_batch_act(output, &act.inner)
        } else {
            self.project_batch_raw_iq(output, &act.raw_f32, act.m, prequant)
        }
    }

    #[cfg(feature = "with-kernels")]
    pub(crate) fn project_batch_raw_slice(
        &self,
        output: &mut [f32],
        raw_act: &[f32],
        m: usize,
        prequant: &mut PreQuantizedInput,
    ) -> Result<(), K3Error> {
        self.project_batch_raw_iq(output, raw_act, m, prequant)
    }

    /// Evaluates batched multi-token GEMM (`[M, cols] x [rows, cols]^T -> [M, rows]`) from a
    /// prepared [`DoryBatchAct`] scratch buffer, reusing activation quantization across sibling
    /// projections (`Wq`/`Wk`/`Wv`/`Wgate` and `Wup`/`Wgate`).
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::TensorBoundsError`] if dimensions mismatch.
    pub fn project_batch_prepared(
        &self,
        output: &mut [f32],
        act: &DoryBatchAct,
    ) -> Result<(), K3Error> {
        #[cfg(feature = "with-kernels")]
        {
            if self.inner.is_some() {
                return self.project_batch_act(output, &act.inner);
            }
            let mut pq = PreQuantizedInput::new();
            pq.begin_batch(act.m, act.k);
            self.project_batch_raw_iq(output, &act.raw_f32, act.m, &mut pq)
        }
        #[cfg(not(feature = "with-kernels"))]
        {
            self.project_batch_f32(output, &act.raw, act.m)
        }
    }
}

/// Reusable batched `[M, K]` activation scratch container shared across sibling GEMM projections.
///
/// Under `with-kernels`, wraps `QuantizedActQ8` (`quantize_into`) and raw `f32` activation copy
/// so sibling projections (`Wq`, `Wk`, `Wv`, `Wgate` or `Wup`, `Wgate`) quantize activations once
/// per sub-layer while reusing heap allocations across layers. Under `--no-default-features`,
/// retains validated row-major `f32` activations for uniform batched execution.
#[derive(Debug, Clone, Default)]
pub struct DoryBatchAct {
    #[cfg(feature = "with-kernels")]
    inner: QuantizedActQ8,
    #[cfg(feature = "with-kernels")]
    raw_f32: Vec<f32>,
    #[cfg(not(feature = "with-kernels"))]
    raw: Vec<f32>,
    m: usize,
    k: usize,
}

impl DoryBatchAct {
    /// Creates an empty reusable [`DoryBatchAct`] buffer.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            #[cfg(feature = "with-kernels")]
            inner: QuantizedActQ8::new(),
            #[cfg(feature = "with-kernels")]
            raw_f32: Vec::new(),
            #[cfg(not(feature = "with-kernels"))]
            raw: Vec::new(),
            m: 0,
            k: 0,
        }
    }

    /// Prepares `[m, k]` row-major `f32` activations into `self`, reusing prior allocations.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::TensorBoundsError`] if `m == 0`, `k == 0`, or `act.len() != m * k`.
    pub fn prepare_into(&mut self, act: &[f32], m: usize, k: usize) -> Result<(), K3Error> {
        self.prepare_into_with_quant(act, m, k, true)
    }

    /// Prepares `[m, k]` row-major `f32` activations into `self`, skipping `QuantizedActQ8`
    /// `8x16` tile packing when `quantize_tiles` is `false` (all consuming weights stream raw).
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::TensorBoundsError`] if `m == 0`, `k == 0`, or `act.len() != m * k`.
    pub fn prepare_into_with_quant(
        &mut self,
        act: &[f32],
        m: usize,
        k: usize,
        quantize_tiles: bool,
    ) -> Result<(), K3Error> {
        let expected = m.checked_mul(k).ok_or_else(|| K3Error::TensorBoundsError {
            tensor_name: "DoryBatchAct".to_owned(),
            offset: 0,
            byte_len: size_of_val(act),
            buffer_len: usize::MAX,
            reason: "m * k overflow preparing DoryBatchAct".to_owned(),
        })?;
        if m == 0 || k == 0 || act.len() != expected {
            return Err(K3Error::TensorBoundsError {
                tensor_name: "DoryBatchAct".to_owned(),
                offset: 0,
                byte_len: size_of_val(act),
                buffer_len: expected.saturating_mul(size_of::<f32>()),
                reason: format!(
                    "batched activation length {} != m ({m}) * k ({k})",
                    act.len()
                ),
            });
        }
        #[cfg(feature = "with-kernels")]
        {
            self.raw_f32.clear();
            self.raw_f32.extend_from_slice(act);
            if quantize_tiles {
                self.inner.quantize_into(act, m, k)?;
            }
        }
        #[cfg(not(feature = "with-kernels"))]
        {
            let _ = quantize_tiles;
            self.raw.clear();
            self.raw.extend_from_slice(act);
        }
        self.m = m;
        self.k = k;
        Ok(())
    }

    /// Returns the number of token rows `M` currently stored.
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.m
    }

    /// Returns the logical feature width `K` currently stored.
    #[must_use]
    pub const fn cols(&self) -> usize {
        self.k
    }
}

/// Physical sub-layer cache entry holding `128-byte`-aligned repacked matrices and pre-decoded
/// `nGPT` 1D scale vectors shared across all `n_loops` recurrent virtual steps.
#[cfg_attr(
    feature = "with-kernels",
    expect(
        clippy::large_enum_variant,
        reason = "Attention sub-layer stores 5 repacked projections and 3 aligned scale vectors vs 3 + 3 for MLP"
    )
)]
#[derive(Debug, Clone)]
pub enum DoryPhysicalSubLayer {
    /// Disaggregated attention sub-layer (`'S'` sliding-window or `'*'` / `'g'` full-context).
    Attention {
        /// Physical sub-layer index (`0..physical_layer_count`).
        physical_idx: u32,
        /// Attention sub-layer kind (`SlidingAttention` or `FullAttention`).
        kind: DorySubLayerKind,
        /// Repacked query projection (`blk.{p}.attn_q.weight`, `[q_dim, hidden_dim]`).
        wq: DoryCachedWeight,
        /// Repacked key projection (`blk.{p}.attn_k.weight`, `[kv_dim, hidden_dim]`).
        wk: DoryCachedWeight,
        /// Repacked value projection (`blk.{p}.attn_v.weight`, `[kv_dim, hidden_dim]`).
        wv: DoryCachedWeight,
        /// Repacked sigmoid gate linear projection (`blk.{p}.attn_gate.weight`, `[q_dim, hidden_dim]`).
        wgate: DoryCachedWeight,
        /// Optional row-concatenated raw streaming `[wq; wk; wv; wgate]` matrix for single-dispatch projection.
        #[cfg(feature = "with-kernels")]
        fused_qkvg: Option<DoryCachedWeight>,
        /// Optional row-concatenated raw streaming `[wq; wk; wgate]` matrix when `wv` uses a distinct quant (`Q6_K`).
        #[cfg(feature = "with-kernels")]
        fused_qkg: Option<DoryCachedWeight>,
        /// Repacked attention output projection (`blk.{p}.attn_output.weight`, `[hidden_dim, q_dim]`).
        wo: DoryCachedWeight,
        /// Pre-decoded `128-byte`-aligned QK scale vector (`blk.{p}.attn_qk_scale.weight`).
        sqk: AlignedF32Vec,
        /// Pre-decoded `128-byte`-aligned eigen-rate residual vector (`blk.{p}.residual_alpha.weight`).
        attn_alpha: AlignedF32Vec,
        /// Multiplier applied to `attn_alpha` (`alpha_init / init_std` when explicit, `1.0` when default-filled).
        alpha_scale: f32,
        /// Pre-decoded `128-byte`-aligned sigmoid gate scale vector (`blk.{p}.attn_gate_scale.weight`).
        attn_gate: AlignedF32Vec,
    },
    /// Disaggregated gated `SwiGLU` MLP sub-layer (`'-'`).
    Mlp {
        /// Physical sub-layer index (`0..physical_layer_count`).
        physical_idx: u32,
        /// Repacked up projection (`blk.{p}.ffn_up.weight`, `[ffn_dim, hidden_dim]`).
        wup: DoryCachedWeight,
        /// Repacked gate projection (`blk.{p}.ffn_gate.weight`, `[ffn_dim, hidden_dim]`).
        wgate: DoryCachedWeight,
        /// Optional row-concatenated raw streaming `[wgate; wup]` matrix for single-dispatch projection.
        #[cfg(feature = "with-kernels")]
        fused_gate_up: Option<DoryCachedWeight>,
        /// Repacked down projection (`blk.{p}.ffn_down.weight`, `[hidden_dim, ffn_dim]`).
        wdown: DoryCachedWeight,
        /// Pre-decoded `128-byte`-aligned up scale vector (`blk.{p}.ffn_up_scale.weight`).
        suv: AlignedF32Vec,
        /// Pre-decoded `128-byte`-aligned eigen-rate residual vector (`blk.{p}.residual_alpha.weight`).
        mlp_alpha: AlignedF32Vec,
        /// Multiplier applied to `mlp_alpha` (`alpha_init / init_std` when explicit, `1.0` when default-filled).
        alpha_scale: f32,
        /// Pre-decoded `128-byte`-aligned gate scale vector (`blk.{p}.ffn_gate_scale.weight`).
        mlp_gate: AlignedF32Vec,
    },
}

impl DoryPhysicalSubLayer {
    /// Extracts, repacks, and pre-decodes one physical sub-layer (`0..physical_layer_count`).
    ///
    /// # Errors
    ///
    /// Returns [`K3Error`] if sub-layer metadata, dimensions, or tensor bytes are missing or invalid.
    pub fn extract(
        recipe: &DoryRecipe,
        physical_idx: u32,
        weights: &dyn ModelWeights,
    ) -> Result<Self, K3Error> {
        let kind = recipe.sublayer_kind(physical_idx)?;
        match kind {
            DorySubLayerKind::SlidingAttention | DorySubLayerKind::FullAttention => {
                Self::extract_attention_with_kind(recipe, physical_idx, kind, weights)
            }
            DorySubLayerKind::Mlp => Self::extract_mlp_with_kind(recipe, physical_idx, weights),
        }
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "architectural dims fit cleanly in f32"
    )]
    pub(crate) fn extract_attention_with_kind(
        recipe: &DoryRecipe,
        physical_idx: u32,
        kind: DorySubLayerKind,
        weights: &dyn ModelWeights,
    ) -> Result<Self, K3Error> {
        let hidden_dim = (recipe.hidden_dim as usize).max(2);
        let alpha_name = format!("blk.{physical_idx}.residual_alpha.weight");
        let alpha_scale = if weights.contains_tensor(&alpha_name) {
            recipe.alpha_init / recipe.init_std.max(1e-6)
        } else {
            1.0_f32
        };
        let attn_alpha = AlignedF32Vec::decode_tensor_or_default(
            weights,
            &alpha_name,
            hidden_dim,
            recipe.alpha_init,
        )?;
        let num_heads = (recipe.num_heads as usize).max(1);
        let num_kv_heads = (recipe.num_kv_heads as usize).max(1).min(num_heads);
        let head_dim = (recipe.head_dim as usize).max(2);
        let q_dim = num_heads * head_dim;
        let kv_dim = num_kv_heads * head_dim;

        let wq = DoryCachedWeight::load_from_weights(
            weights,
            &format!("blk.{physical_idx}.attn_q.weight"),
            q_dim,
            hidden_dim,
        )?;
        let wk = DoryCachedWeight::load_from_weights(
            weights,
            &format!("blk.{physical_idx}.attn_k.weight"),
            kv_dim,
            hidden_dim,
        )?;
        let wv = DoryCachedWeight::load_from_weights(
            weights,
            &format!("blk.{physical_idx}.attn_v.weight"),
            kv_dim,
            hidden_dim,
        )?;
        let wgate = DoryCachedWeight::load_from_weights(
            weights,
            &format!("blk.{physical_idx}.attn_gate.weight"),
            q_dim,
            hidden_dim,
        )?;
        let wo = DoryCachedWeight::load_from_weights(
            weights,
            &format!("blk.{physical_idx}.attn_output.weight"),
            hidden_dim,
            q_dim,
        )?;

        let sqk = AlignedF32Vec::decode_tensor_or_default(
            weights,
            &format!("blk.{physical_idx}.attn_qk_scale.weight"),
            q_dim,
            recipe.init_std / (head_dim as f32).sqrt(),
        )?;
        let attn_gate = AlignedF32Vec::decode_tensor_or_default(
            weights,
            &format!("blk.{physical_idx}.attn_gate_scale.weight"),
            q_dim,
            recipe.init_std / recipe.gate_init.max(1e-6).sqrt(),
        )?;

        #[cfg(feature = "with-kernels")]
        let fused_qkvg = DoryCachedWeight::try_concat_raw_streaming(
            &format!("blk.{physical_idx}.attn_qkvg.fused"),
            &[&wq, &wk, &wv, &wgate],
        );
        #[cfg(feature = "with-kernels")]
        let fused_no_v = if fused_qkvg.is_none() {
            DoryCachedWeight::try_concat_raw_streaming(
                &format!("blk.{physical_idx}.attn_qkg.fused"),
                &[&wq, &wk, &wgate],
            )
        } else {
            None
        };

        Ok(Self::Attention {
            physical_idx,
            kind,
            wq,
            wk,
            wv,
            wgate,
            #[cfg(feature = "with-kernels")]
            fused_qkvg,
            #[cfg(feature = "with-kernels")]
            fused_qkg: fused_no_v,
            wo,
            sqk,
            attn_alpha,
            alpha_scale,
            attn_gate,
        })
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "architectural dims fit cleanly in f32"
    )]
    pub(crate) fn extract_mlp_with_kind(
        recipe: &DoryRecipe,
        physical_idx: u32,
        weights: &dyn ModelWeights,
    ) -> Result<Self, K3Error> {
        let hidden_dim = (recipe.hidden_dim as usize).max(2);
        let alpha_name = format!("blk.{physical_idx}.residual_alpha.weight");
        let alpha_scale = if weights.contains_tensor(&alpha_name) {
            recipe.alpha_init / recipe.init_std.max(1e-6)
        } else {
            1.0_f32
        };
        let mlp_alpha = AlignedF32Vec::decode_tensor_or_default(
            weights,
            &alpha_name,
            hidden_dim,
            recipe.alpha_init,
        )?;
        let ffn_dim = (recipe.ffn_dim as usize).max(1);

        let wup = DoryCachedWeight::load_from_weights(
            weights,
            &format!("blk.{physical_idx}.ffn_up.weight"),
            ffn_dim,
            hidden_dim,
        )?;
        let wgate = DoryCachedWeight::load_from_weights(
            weights,
            &format!("blk.{physical_idx}.ffn_gate.weight"),
            ffn_dim,
            hidden_dim,
        )?;
        let wdown = DoryCachedWeight::load_from_weights(
            weights,
            &format!("blk.{physical_idx}.ffn_down.weight"),
            hidden_dim,
            ffn_dim,
        )?;

        let sqrt_embd = (hidden_dim as f32).sqrt();
        let suv = AlignedF32Vec::decode_tensor_or_default(
            weights,
            &format!("blk.{physical_idx}.ffn_up_scale.weight"),
            ffn_dim,
            1.0_f32 / sqrt_embd,
        )?;
        let mlp_gate = AlignedF32Vec::decode_tensor_or_default(
            weights,
            &format!("blk.{physical_idx}.ffn_gate_scale.weight"),
            ffn_dim,
            1.0_f32 / sqrt_embd,
        )?;

        #[cfg(feature = "with-kernels")]
        let fused_gate_up = DoryCachedWeight::try_concat_raw_streaming(
            &format!("blk.{physical_idx}.ffn_gate_up.fused"),
            &[&wgate, &wup],
        );

        Ok(Self::Mlp {
            physical_idx,
            wup,
            wgate,
            #[cfg(feature = "with-kernels")]
            fused_gate_up,
            wdown,
            suv,
            mlp_alpha,
            alpha_scale,
            mlp_gate,
        })
    }

    /// Physical sub-layer index (`0..physical_layer_count`).
    #[must_use]
    pub const fn physical_idx(&self) -> u32 {
        match self {
            Self::Attention { physical_idx, .. } | Self::Mlp { physical_idx, .. } => *physical_idx,
        }
    }

    /// Borrows the pre-decoded `128-byte`-aligned eigen-rate residual interpolation vector (`residual_alpha`).
    #[must_use]
    pub const fn residual_alpha(&self) -> &AlignedF32Vec {
        match self {
            Self::Attention { attn_alpha, .. } => attn_alpha,
            Self::Mlp { mlp_alpha, .. } => mlp_alpha,
        }
    }

    /// Multiplier applied to [`Self::residual_alpha`] (`alpha_init / init_std` when explicit, `1.0` for default fallback).
    #[must_use]
    pub(crate) const fn residual_alpha_scale(&self) -> f32 {
        match self {
            Self::Attention { alpha_scale, .. } | Self::Mlp { alpha_scale, .. } => *alpha_scale,
        }
    }

    /// Number of repacked 2D projection matrices stored in this physical sub-layer (`5` for attention, `3` for MLP).
    #[must_use]
    pub const fn repacked_matrix_count(&self) -> usize {
        match self {
            Self::Attention { .. } => 5,
            Self::Mlp { .. } => 3,
        }
    }

    /// Total `128-byte`-aligned byte footprint across projection matrices and cached scale vectors.
    #[must_use]
    pub fn aligned_bytes(&self) -> usize {
        match self {
            Self::Attention {
                wq,
                wk,
                wv,
                wgate,
                wo,
                sqk,
                attn_alpha,
                attn_gate,
                ..
            } => {
                wq.aligned_bytes()
                    + wk.aligned_bytes()
                    + wv.aligned_bytes()
                    + wgate.aligned_bytes()
                    + wo.aligned_bytes()
                    + sqk.aligned_bytes()
                    + attn_alpha.aligned_bytes()
                    + attn_gate.aligned_bytes()
            }
            Self::Mlp {
                wup,
                wgate,
                wdown,
                suv,
                mlp_alpha,
                mlp_gate,
                ..
            } => {
                wup.aligned_bytes()
                    + wgate.aligned_bytes()
                    + wdown.aligned_bytes()
                    + suv.aligned_bytes()
                    + mlp_alpha.aligned_bytes()
                    + mlp_gate.aligned_bytes()
            }
        }
    }
}

/// Dory1.0 `ChatML` (`bos = "<s>"`, `eos = "<|im_end|>"`) and `<think>` / `</think>`
/// reasoning boundary token metadata aligned with `jero-tokenizer`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DoryStopMetadata {
    /// Beginning-of-sequence token ID (`tokenizer.ggml.bos_token_id` or `"<s>"`).
    pub bos_token_id: Option<u32>,
    /// Primary end-of-sequence token ID (`tokenizer.ggml.eos_token_id`).
    pub eos_token_id: Option<u32>,
    /// Optional end-of-turn token ID (`tokenizer.ggml.eot_token_id`).
    pub eot_token_id: Option<u32>,
    /// `ChatML` turn-start token ID (`"<|im_start|>"`) resolved from vocabulary if present.
    pub im_start_token_id: Option<u32>,
    /// `ChatML` end-of-turn stop token ID (`"<|im_end|>"`) resolved from vocabulary if present.
    pub im_end_token_id: Option<u32>,
    /// Reasoning span opener token ID (`"<think>"`) resolved from vocabulary if present.
    pub think_open_token_id: Option<u32>,
    /// Reasoning span closer token ID (`"</think>"`) resolved from vocabulary if present.
    pub think_close_token_id: Option<u32>,
    /// Deduplicated generation-halting token IDs (contains EOS, EOT, and `<|im_end|>`, never `<think>`/`</think>`).
    pub stop_token_ids: Vec<u32>,
    /// Canonical text stop sequences (`"<|im_end|>"`, `"</s>"`).
    pub stop_sequences: Cow<'static, [&'static str]>,
    /// Whether `tokenizer.chat_template` / special tokens align with `ChatML` `<|im_end|>` semantics.
    pub chatml_template_aligned: bool,
    /// Whether `<think>` / `</think>` reasoning markers are present in metadata or vocabulary.
    pub has_think_tokens: bool,
}

impl Default for DoryStopMetadata {
    fn default() -> Self {
        Self::new()
    }
}

impl DoryStopMetadata {
    /// Constructs default Dory1.0 `ChatML` stop metadata (`<|im_end|>` and `</s>` text sequences).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            bos_token_id: None,
            eos_token_id: None,
            eot_token_id: None,
            im_start_token_id: None,
            im_end_token_id: None,
            think_open_token_id: None,
            think_close_token_id: None,
            stop_token_ids: Vec::new(),
            stop_sequences: Cow::Borrowed(&[DORY_EOS_TOKEN, "</s>"]),
            chatml_template_aligned: false,
            has_think_tokens: false,
        }
    }

    /// Hydrates and validates Dory1.0 `ChatML` + `<think>` boundary token metadata from a [`GgufFile`].
    ///
    /// Note that `<think>` and `</think>` are tracked separately as reasoning boundaries and are
    /// intentionally **excluded** from [`Self::stop_token_ids`] so generation continues past
    /// `</think>` until `<|im_end|>` / EOS.
    ///
    /// # Errors
    ///
    /// Currently infallible on valid [`GgufFile`] headers, returning [`K3Error`] only if malformed
    /// tokenizer stop metadata is encountered in future strict modes.
    pub fn from_gguf(gguf: &GgufFile<'_>) -> Result<Self, K3Error> {
        let mut meta = Self::new();
        meta.bos_token_id = gguf
            .metadata_value("tokenizer.ggml.bos_token_id")
            .and_then(jero_core::GgufValue::as_u32);
        meta.eos_token_id = gguf
            .metadata_value("tokenizer.ggml.eos_token_id")
            .and_then(jero_core::GgufValue::as_u32);
        meta.eot_token_id = gguf
            .metadata_value("tokenizer.ggml.eot_token_id")
            .and_then(jero_core::GgufValue::as_u32);

        let mut legacy_eos_id = None;
        if let Some(tokens_val) = gguf.metadata_value("tokenizer.ggml.tokens")
            && let Some(GgufArray::String(tokens)) = tokens_val.as_array()
        {
            for (idx, &tok) in tokens.iter().enumerate() {
                let Ok(id) = u32::try_from(idx) else {
                    break;
                };
                match tok {
                    DORY_BOS_TOKEN if meta.bos_token_id.is_none() => meta.bos_token_id = Some(id),
                    DORY_IM_START_TOKEN => meta.im_start_token_id = Some(id),
                    DORY_EOS_TOKEN => meta.im_end_token_id = Some(id),
                    DORY_THINK_OPEN_TOKEN => meta.think_open_token_id = Some(id),
                    DORY_THINK_CLOSE_TOKEN => meta.think_close_token_id = Some(id),
                    "</s>" => legacy_eos_id = Some(id),
                    _ => {}
                }
            }
        }

        for candidate in [
            meta.eos_token_id,
            meta.eot_token_id,
            meta.im_end_token_id,
            if meta.eos_token_id.is_none() && meta.im_end_token_id.is_none() {
                legacy_eos_id
            } else {
                None
            },
        ]
        .into_iter()
        .flatten()
        {
            if !meta.stop_token_ids.contains(&candidate) {
                meta.stop_token_ids.push(candidate);
            }
        }

        let tmpl = gguf
            .metadata_value("tokenizer.chat_template")
            .and_then(jero_core::GgufValue::as_str)
            .unwrap_or_default();

        meta.chatml_template_aligned = meta.im_end_token_id.is_some()
            || tmpl.contains(DORY_EOS_TOKEN)
            || tmpl.contains(DORY_IM_START_TOKEN);
        meta.has_think_tokens = meta.think_open_token_id.is_some()
            || meta.think_close_token_id.is_some()
            || tmpl.contains(DORY_THINK_OPEN_TOKEN);

        Ok(meta)
    }

    /// Returns `true` when `token_id` halts autoregressive generation (`eos` / `eot` / `<|im_end|>`).
    #[must_use]
    pub fn is_stop_token(&self, token_id: u32) -> bool {
        self.stop_token_ids.contains(&token_id)
    }

    /// Returns `true` when `token_id` marks `<think>` or `</think>` reasoning boundaries.
    #[must_use]
    pub fn is_reasoning_token(&self, token_id: u32) -> bool {
        Some(token_id) == self.think_open_token_id || Some(token_id) == self.think_close_token_id
    }

    /// Constructs a [`jero_core::StopCriteria`] bound to the deduplicated generation stop token IDs.
    #[must_use]
    pub fn stop_criteria(&self, max_tokens: usize, n_ctx: usize) -> StopCriteria<'_> {
        StopCriteria::new(&self.stop_token_ids, max_tokens, n_ctx)
    }

    /// Formats a user prompt using Dory1.0's canonical `ChatML` + `<think>` template.
    #[must_use]
    pub fn format_chatml_prompt(
        &self,
        user_prompt: &str,
        reasoning_effort: Option<&str>,
        enable_thinking: bool,
    ) -> String {
        let is_medium = reasoning_effort
            .map(str::trim)
            .is_some_and(|e| e.eq_ignore_ascii_case("medium"));
        let is_low = reasoning_effort
            .map(str::trim)
            .is_some_and(|e| e.eq_ignore_ascii_case("low"));

        let effective_thinking = enable_thinking && !is_low;
        let user_turn = if is_medium {
            format!("{user_prompt}{DORY_MEDIUM_REASONING_SUFFIX}")
        } else {
            user_prompt.to_owned()
        };

        if effective_thinking {
            format!(
                "{DORY_BOS_TOKEN}{DORY_IM_START_TOKEN}user\n{user_turn}{DORY_EOS_TOKEN}\n{DORY_IM_START_TOKEN}assistant\n{DORY_THINK_OPEN_TOKEN}\n"
            )
        } else {
            format!(
                "{DORY_BOS_TOKEN}{DORY_IM_START_TOKEN}user\n{user_turn}{DORY_EOS_TOKEN}\n{DORY_IM_START_TOKEN}assistant\n{DORY_THINK_OPEN_TOKEN}{DORY_THINK_CLOSE_TOKEN}"
            )
        }
    }
}

/// Model-scoped physical sub-layer weight and scale-vector cache for [`DoryRecipe`].
///
/// Stores strictly `recipe.physical_layer_count()` entries (`0..40` or `0..72`, never `112`
/// duplicated virtual copies), preserving `RLIMIT_MEMLOCK` headroom while avoiding per-token
/// block repacking and per-step `extract_scale_vector_f32` calls.
#[derive(Debug, Clone)]
pub struct DoryPhysicalCache {
    sublayers: Vec<DoryPhysicalSubLayer>,
    has_output_weight: bool,
    token_embd_nvfp4_scale: f32,
    lm_head_nvfp4_scale: f32,
    output_scale: Option<AlignedF32Vec>,
    inv_freq_swa: AlignedF32Vec,
    inv_freq_full: AlignedF32Vec,
    stop_metadata: DoryStopMetadata,
}

fn build_rope_inv_freq_vec(head_dim: usize, theta: f32) -> Result<AlignedF32Vec, K3Error> {
    #[cfg(feature = "with-kernels")]
    {
        let table = precompute_rope_inv_freq(head_dim, theta, None, head_dim)?;
        Ok(AlignedF32Vec::from_slice(&table))
    }
    #[cfg(not(feature = "with-kernels"))]
    {
        let half = head_dim / 2;
        if half == 0 || head_dim % 2 != 0 || !theta.is_finite() || theta <= 0.0 {
            return Err(K3Error::CapabilityMismatch {
                architecture: "dory".to_owned(),
                reason: format!("invalid Dory RoPE parameters head_dim={head_dim}, theta={theta}"),
            });
        }
        let mut table = AlignedF32Vec::with_zeroed_len(half);
        #[expect(clippy::cast_precision_loss, reason = "head_dim fits cleanly in f32")]
        let denom = head_dim as f32;
        for (i, slot) in table.as_mut_f32_capacity()[..half].iter_mut().enumerate() {
            #[expect(clippy::cast_precision_loss, reason = "pair index fits f32")]
            let exp = (2 * i) as f32 / denom;
            *slot = 1.0_f32 / theta.powf(exp);
        }
        Ok(table)
    }
}

impl DoryPhysicalCache {
    /// Builds a physical cache from `recipe` and `weights`, repacking all `0..recipe.physical_layer_count()`
    /// projection matrices once and pre-decoding all 1D `nGPT` scale vectors into `128-byte`-aligned
    /// `f32` storage.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error`] if `weights` is empty (`tensor_count() == 0`), any required sub-layer
    /// tensor is missing, dimensions mismatch, or quantization formats are unsupported.
    pub fn build(recipe: &DoryRecipe, weights: &dyn ModelWeights) -> Result<Self, K3Error> {
        recipe.validate_hyperparams()?;
        if weights.tensor_count() == 0 {
            return Err(K3Error::TensorBoundsError {
                tensor_name: "blk.0.attn_q.weight".to_owned(),
                offset: 0,
                byte_len: 0,
                buffer_len: 0,
                reason: "DoryPhysicalCache::build requires loaded model weights (tensor_count > 0)"
                    .to_owned(),
            });
        }
        #[cfg(all(
            feature = "with-kernels",
            target_os = "macos",
            target_arch = "aarch64",
            not(miri)
        ))]
        let _ = rayon::broadcast(|_| {
            let _ = jero_kernels_rvv::try_parallel_for_m5(2, |_| {});
        });

        let n_physical = recipe.physical_layer_count();
        #[cfg(not(miri))]
        let sublayers = if n_physical >= 4 && rayon::current_num_threads() > 1 {
            (0..n_physical)
                .into_par_iter()
                .map(|p| DoryPhysicalSubLayer::extract(recipe, p, weights))
                .collect::<Result<Vec<_>, K3Error>>()?
        } else {
            let mut v = Vec::with_capacity(n_physical as usize);
            for p in 0..n_physical {
                v.push(DoryPhysicalSubLayer::extract(recipe, p, weights)?);
            }
            v
        };
        #[cfg(miri)]
        let sublayers = {
            let mut v = Vec::with_capacity(n_physical as usize);
            for p in 0..n_physical {
                v.push(DoryPhysicalSubLayer::extract(recipe, p, weights)?);
            }
            v
        };

        let hidden_dim = (recipe.hidden_dim as usize).max(2);
        quant::warmup_f16_lut();
        let has_output_weight = weights.contains_tensor("output.weight");
        let token_embd_nvfp4_scale = if weights.contains_tensor("token_embd.weight") {
            let embd = weights.tensor("token_embd.weight")?;
            if embd.quant() == QuantType::NVFP4 {
                quant::resolve_nvfp4_global_scale(weights, embd.name())?
            } else {
                1.0_f32
            }
        } else {
            1.0_f32
        };
        let lm_head_nvfp4_scale = if has_output_weight {
            let lm = weights.tensor("output.weight")?;
            if lm.quant() == QuantType::NVFP4 {
                quant::resolve_nvfp4_global_scale(weights, lm.name())?
            } else {
                1.0_f32
            }
        } else {
            token_embd_nvfp4_scale
        };
        let output_scale = if weights.contains_tensor("output_scale.weight") {
            let vocab_rows = if has_output_weight {
                quant::resolve_2d_dims(&weights.tensor("output.weight")?, hidden_dim)?.0
            } else if weights.contains_tensor("token_embd.weight") {
                quant::resolve_2d_dims(&weights.tensor("token_embd.weight")?, hidden_dim)?.0
            } else {
                recipe.vocab_size
            };
            Some(AlignedF32Vec::decode_tensor(
                weights,
                "output_scale.weight",
                vocab_rows,
            )?)
        } else {
            None
        };

        let head_dim = (recipe.head_dim as usize).max(2);
        let inv_freq_swa = build_rope_inv_freq_vec(head_dim, recipe.rope_theta_swa)?;
        let inv_freq_full = build_rope_inv_freq_vec(head_dim, recipe.rope_theta_full)?;

        Ok(Self {
            sublayers,
            has_output_weight,
            token_embd_nvfp4_scale,
            lm_head_nvfp4_scale,
            output_scale,
            inv_freq_swa,
            inv_freq_full,
            stop_metadata: recipe.stop_metadata.clone(),
        })
    }

    /// Builds a [`DoryPhysicalCache`] directly from a parsed [`GgufFile`], synchronizing both the
    /// repacked physical sub-layers and `ChatML` / `<think>` stop-token metadata.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error`] if `recipe` hyperparameters, tensors, or tokenizer metadata are invalid.
    pub fn from_gguf(recipe: &DoryRecipe, gguf: &GgufFile<'_>) -> Result<Self, K3Error> {
        let mut cache = Self::build(recipe, gguf)?;
        cache.stop_metadata = DoryStopMetadata::from_gguf(gguf)?;
        Ok(cache)
    }

    /// Overrides the aligned `ChatML` / `<think>` stop-token metadata stored on this cache.
    #[must_use]
    pub fn with_stop_metadata(mut self, stop_metadata: DoryStopMetadata) -> Self {
        self.stop_metadata = stop_metadata;
        self
    }

    /// Number of physical sub-layers cached (`recipe.physical_layer_count()`, never `virtual_layer_count()`).
    #[must_use]
    pub fn len(&self) -> usize {
        self.sublayers.len()
    }

    /// Returns `true` if no physical sub-layers are cached.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.sublayers.is_empty()
    }

    /// Borrows all cached physical sub-layers (`0..physical_layer_count`).
    #[must_use]
    pub fn sublayers(&self) -> &[DoryPhysicalSubLayer] {
        &self.sublayers
    }

    /// Borrows the cached physical sub-layer at `physical_idx`.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::TensorBoundsError`] if `physical_idx >= self.len()`.
    pub fn get(&self, physical_idx: u32) -> Result<&DoryPhysicalSubLayer, K3Error> {
        self.sublayers
            .get(physical_idx as usize)
            .ok_or_else(|| K3Error::TensorBoundsError {
                tensor_name: format!("blk.{physical_idx}"),
                offset: physical_idx as usize,
                byte_len: 0,
                buffer_len: self.sublayers.len(),
                reason: format!(
                    "physical_idx {physical_idx} out of bounds for DoryPhysicalCache len {}",
                    self.sublayers.len()
                ),
            })
    }

    /// Borrows the optional pre-decoded `output_scale.weight` vector (`128-byte`-aligned).
    #[must_use]
    pub const fn output_scale(&self) -> Option<&AlignedF32Vec> {
        self.output_scale.as_ref()
    }

    /// Returns `true` when `output.weight` exists (untied LM head); `false` selects tied
    /// `token_embd.weight` without probing `weights.contains_tensor("output.weight")` per token.
    #[must_use]
    pub const fn has_output_weight(&self) -> bool {
        self.has_output_weight
    }

    /// Returns the resolved global `NVFP4` scale for `token_embd.weight` (`1.0` when absent or non-`NVFP4`).
    #[must_use]
    pub const fn token_embd_nvfp4_scale(&self) -> f32 {
        self.token_embd_nvfp4_scale
    }

    /// Returns the resolved global `NVFP4` scale for `output.weight` / tied LM head (`1.0` when absent or non-`NVFP4`).
    #[must_use]
    pub const fn lm_head_nvfp4_scale(&self) -> f32 {
        self.lm_head_nvfp4_scale
    }

    /// Borrows the aligned `ChatML` (`<|im_end|>`) and `<think>` stop-token metadata.
    #[must_use]
    pub const fn stop_metadata(&self) -> &DoryStopMetadata {
        &self.stop_metadata
    }

    /// Total number of repacked 2D projection matrices stored across all cached physical sub-layers.
    #[must_use]
    pub fn repacked_matrix_count(&self) -> usize {
        self.sublayers
            .iter()
            .map(DoryPhysicalSubLayer::repacked_matrix_count)
            .sum()
    }

    /// Total `128-byte`-aligned bytes held by this physical cache (projection tiles + scale vectors).
    #[must_use]
    pub fn total_aligned_bytes(&self) -> usize {
        let sub_bytes: usize = self
            .sublayers
            .iter()
            .map(DoryPhysicalSubLayer::aligned_bytes)
            .sum();
        let out_bytes = self
            .output_scale
            .as_ref()
            .map_or(0, AlignedF32Vec::aligned_bytes);
        sub_bytes
            + out_bytes
            + self.inv_freq_swa.aligned_bytes()
            + self.inv_freq_full.aligned_bytes()
    }

    /// Borrows the precomputed `128-byte`-aligned `RoPE` inverse frequency table for sliding-window
    /// attention sub-layers (`dory.rope.freq_base_2`).
    #[must_use]
    pub fn rope_inv_freq_swa(&self) -> &[f32] {
        self.inv_freq_swa.as_slice()
    }

    /// Borrows the precomputed `128-byte`-aligned `RoPE` inverse frequency table for full-attention
    /// sub-layers (`dory.rope.freq_base`).
    #[must_use]
    pub fn rope_inv_freq_full(&self) -> &[f32] {
        self.inv_freq_full.as_slice()
    }
}
