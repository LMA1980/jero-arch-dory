//! NVIDIA Nemotron-Labs Dory1.0 looped latent-recurrent nGPT recipe (`dory`).

use std::borrow::Cow;
use std::sync::{Arc, Mutex, PoisonError};

#[cfg(not(miri))]
#[cfg(all(not(miri), not(all(target_os = "macos", target_arch = "aarch64"))))]
use rayon::prelude::*;

use jero_core::{
    ArchRecipe, ExecutionContext, GgufFile, GgufValue, K3Error, KvCacheView, KvGeometry,
    ModelMetadata, ModelWeights, QuantType, ScratchScope, ScratchWorkspace, TensorView,
};

#[cfg(feature = "with-kernels")]
use jero_kernels_rvv::{
    AttentionMaskConfig, PreQuantizedInput, QuantizedActQ8View, RopeType, apply_rope_with_cos_sin,
    compute_rope_cos_sin, gqa_causal_attention_prefill_f32, gqa_causal_attention_with_scratch_f32,
    l2_norm_f32_in_place, ngpt_residual_lerp_in_place,
};

#[cfg(feature = "with-kernels")]
use crate::physical_cache::DoryCachedWeight;
use crate::physical_cache::{
    AlignedF32Vec, DoryBatchAct, DoryPhysicalCache, DoryPhysicalSubLayer, DoryStopMetadata,
    validate_1d_scale_view,
};
use crate::quant;

/// Canonical 72-layer disaggregated sub-layer pattern for `Dory1.0-4B`.
pub const CANONICAL_DORY_LAYER_PATTERN: &str =
    "S-S-S-*-S-S-S-*-S-S-S-*-S-S-S-*-S-S-S-*-S-S-S-*-S-S-S-*-S-S-S-*-S-S-S-*-";

/// Default hyperspherical L2 normalization epsilon (`1e-6`).
pub const DORY_L2_EPS: f32 = 1e-6;

/// KV cache storage mode across Dory1.0 recurrent loops (`dory.recurrent_kv_cache_mode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DoryKvCacheMode {
    /// Separate KV cache slots per recurrent loop iteration (`"per_loop"`, upstream default).
    #[default]
    PerLoop,
    /// Shared final-loop KV cache slots (`"last_loop"`), keeping KV footprint invariant to `n_loops`.
    LastLoop,
}

impl DoryKvCacheMode {
    /// Converts from `jero_core::DoryKvCacheMode` to `DoryKvCacheMode`.
    #[must_use]
    pub const fn from_core(mode: jero_core::DoryKvCacheMode) -> Self {
        match mode {
            jero_core::DoryKvCacheMode::PerLoop => Self::PerLoop,
            jero_core::DoryKvCacheMode::LastLoop => Self::LastLoop,
        }
    }

    /// Parses the GGUF `dory.recurrent_kv_cache_mode` string (`"per_loop"` or `"last_loop"`).
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] if `mode` is neither `"per_loop"` nor `"last_loop"`.
    pub fn parse_gguf(mode: &str) -> Result<Self, K3Error> {
        match mode {
            "per_loop" => Ok(Self::PerLoop),
            "last_loop" => Ok(Self::LastLoop),
            _ => Err(K3Error::CapabilityMismatch {
                architecture: "dory".to_owned(),
                reason: format!(
                    "unsupported dory.recurrent_kv_cache_mode '{mode}' (expected 'per_loop' or 'last_loop')"
                ),
            }),
        }
    }

    /// Returns the canonical GGUF string representation of this KV cache mode.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PerLoop => "per_loop",
            Self::LastLoop => "last_loop",
        }
    }
}

/// Disaggregated sub-layer kind in `dory.layer_pattern` (`'S'`, `'*'` / `'g'`, `'-'`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DorySubLayerKind {
    /// Sliding-window GQA attention sub-layer (`'S'`, bounded by `sliding_window`).
    SlidingAttention,
    /// Full-context GQA attention sub-layer (`'*'` or `'g'`).
    FullAttention,
    /// Gated `SwiGLU` MLP sub-layer (`'-'`, zero KV cache allocation).
    Mlp,
}

impl DorySubLayerKind {
    /// Parses a single character from `dory.layer_pattern`.
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] if `ch` is not `'S'`, `'*'`, `'g'`, or `'-'`.
    pub fn from_pattern_char(ch: char) -> Result<Self, K3Error> {
        match ch {
            'S' => Ok(Self::SlidingAttention),
            '*' | 'g' => Ok(Self::FullAttention),
            '-' => Ok(Self::Mlp),
            _ => Err(K3Error::CapabilityMismatch {
                architecture: "dory".to_owned(),
                reason: format!(
                    "invalid character '{ch}' in dory.layer_pattern (expected 'S', '*', 'g', or '-')"
                ),
            }),
        }
    }

    /// Returns `true` if this sub-layer allocates KV cache entries (`'S'`, `'*'`, or `'g'`).
    #[must_use]
    pub const fn has_kv_cache(self) -> bool {
        matches!(self, Self::SlidingAttention | Self::FullAttention)
    }
}

/// Converts an IEEE 754 half-precision `f16` bit pattern to finite `f32`.
#[must_use]
pub fn f16_bits_to_f32_finite(bits: u16) -> f32 {
    let sign = u32::from((bits >> 15) & 0x0001);
    let exp = u32::from((bits >> 10) & 0x001F);
    let mant = u32::from(bits & 0x03FF);

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign << 31);
        }
        let mut m = mant;
        let mut e = 127u32 - 14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        return f32::from_bits((sign << 31) | (e << 23) | (m << 13));
    }
    if exp == 31 {
        return if sign == 1 { -0.0625 } else { 0.0625 };
    }
    let e = exp + 127 - 15;
    f32::from_bits((sign << 31) | (e << 23) | (mant << 13))
}

/// Extracts a 1D scale vector (`F32`, `F16`, or `BF16`) from `weights` and converts it to `Vec<f32>`.
///
/// # Errors
///
/// Returns [`K3Error::TensorBoundsError`] if the tensor is missing, truncated, or its element count
/// does not match `expected_len`. Returns [`K3Error::CapabilityMismatch`] if the tensor quantization
/// format is not `F32`, `F16`, or `BF16`.
pub fn extract_scale_vector_f32(
    weights: &dyn ModelWeights,
    name: &str,
    expected_len: usize,
) -> Result<Vec<f32>, K3Error> {
    Ok(AlignedF32Vec::decode_tensor(weights, name, expected_len)?
        .as_slice()
        .to_vec())
}

/// Extracted weight views and 1D hyperspherical scale vectors for a physical Dory sub-layer (`0..71`).
#[expect(
    clippy::large_enum_variant,
    reason = "Attention sub-layer holds 5 TensorViews vs 3 for MLP"
)]
#[derive(Debug, Clone)]
pub enum DoryPhysicalLayerWeights<'a> {
    /// Disaggregated attention sub-layer (`'S'` sliding-window or `'*'` full-context).
    Attention {
        /// Physical sub-layer index (`0..71`).
        physical_idx: u32,
        /// Attention sub-layer kind (`SlidingAttention` or `FullAttention`).
        kind: DorySubLayerKind,
        /// Query projection tensor (`blk.{p}.attn_q.weight`).
        attn_q: TensorView<'a>,
        /// Key projection tensor (`blk.{p}.attn_k.weight`).
        attn_k: TensorView<'a>,
        /// Value projection tensor (`blk.{p}.attn_v.weight`).
        attn_v: TensorView<'a>,
        /// Attention output gate projection tensor (`blk.{p}.attn_gate.weight`).
        attn_gate: TensorView<'a>,
        /// Attention output projection tensor (`blk.{p}.attn_output.weight`).
        attn_output: TensorView<'a>,
        /// Learned per-dimension QK head scaling vector (`blk.{p}.attn_qk_scale.weight`).
        attn_qk_scale: Vec<f32>,
        /// Learned per-dimension sigmoid gate scaling vector (`blk.{p}.attn_gate_scale.weight`).
        attn_gate_scale: Vec<f32>,
        /// Eigen-rate residual interpolation vector (`blk.{p}.residual_alpha.weight`).
        residual_alpha: Vec<f32>,
    },
    /// Disaggregated gated `SwiGLU` MLP sub-layer (`'-'`).
    Mlp {
        /// Physical sub-layer index (`0..71`).
        physical_idx: u32,
        /// Gate projection tensor (`blk.{p}.ffn_gate.weight`).
        ffn_gate: TensorView<'a>,
        /// Up projection tensor (`blk.{p}.ffn_up.weight`).
        ffn_up: TensorView<'a>,
        /// Down projection tensor (`blk.{p}.ffn_down.weight`).
        ffn_down: TensorView<'a>,
        /// Learned gate scale vector (`blk.{p}.ffn_gate_scale.weight`).
        ffn_gate_scale: Vec<f32>,
        /// Learned up scale vector (`blk.{p}.ffn_up_scale.weight`).
        ffn_up_scale: Vec<f32>,
        /// Eigen-rate residual interpolation vector (`blk.{p}.residual_alpha.weight`).
        residual_alpha: Vec<f32>,
    },
}

impl<'a> DoryPhysicalLayerWeights<'a> {
    /// Extracts and validates the weight views and 1D scale vectors for physical sub-layer `p`.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error`] if any required tensor for sub-layer `p` is missing or has invalid dimensions.
    pub fn extract(
        weights: &'a dyn ModelWeights,
        physical_idx: u32,
        kind: DorySubLayerKind,
        hidden_dim: usize,
        ffn_dim: usize,
        q_dim: usize,
    ) -> Result<Self, K3Error> {
        let alpha_name = format!("blk.{physical_idx}.residual_alpha.weight");
        let residual_alpha = extract_scale_vector_f32(weights, &alpha_name, hidden_dim)?;

        match kind {
            DorySubLayerKind::SlidingAttention | DorySubLayerKind::FullAttention => {
                let attn_q = weights.tensor(&format!("blk.{physical_idx}.attn_q.weight"))?;
                let attn_k = weights.tensor(&format!("blk.{physical_idx}.attn_k.weight"))?;
                let attn_v = weights.tensor(&format!("blk.{physical_idx}.attn_v.weight"))?;
                let attn_gate = weights.tensor(&format!("blk.{physical_idx}.attn_gate.weight"))?;
                let attn_output =
                    weights.tensor(&format!("blk.{physical_idx}.attn_output.weight"))?;
                let attn_qk_scale = extract_scale_vector_f32(
                    weights,
                    &format!("blk.{physical_idx}.attn_qk_scale.weight"),
                    q_dim,
                )?;
                let attn_gate_scale = extract_scale_vector_f32(
                    weights,
                    &format!("blk.{physical_idx}.attn_gate_scale.weight"),
                    q_dim,
                )?;
                Ok(Self::Attention {
                    physical_idx,
                    kind,
                    attn_q,
                    attn_k,
                    attn_v,
                    attn_gate,
                    attn_output,
                    attn_qk_scale,
                    attn_gate_scale,
                    residual_alpha,
                })
            }
            DorySubLayerKind::Mlp => {
                let ffn_gate = weights.tensor(&format!("blk.{physical_idx}.ffn_gate.weight"))?;
                let ffn_up = weights.tensor(&format!("blk.{physical_idx}.ffn_up.weight"))?;
                let ffn_down = weights.tensor(&format!("blk.{physical_idx}.ffn_down.weight"))?;
                let ffn_gate_scale = extract_scale_vector_f32(
                    weights,
                    &format!("blk.{physical_idx}.ffn_gate_scale.weight"),
                    ffn_dim,
                )?;
                let ffn_up_scale = extract_scale_vector_f32(
                    weights,
                    &format!("blk.{physical_idx}.ffn_up_scale.weight"),
                    ffn_dim,
                )?;
                Ok(Self::Mlp {
                    physical_idx,
                    ffn_gate,
                    ffn_up,
                    ffn_down,
                    ffn_gate_scale,
                    ffn_up_scale,
                    residual_alpha,
                })
            }
        }
    }
}

/// Canonical vocabulary size for `Dory1.0-4B` (`131,072`).
pub const DORY_DEFAULT_VOCAB_SIZE: usize = 131_072;

/// Architecture recipe for NVIDIA Nemotron-Labs `Dory1.0-4B` (`general.architecture = "dory"`).
#[derive(Debug, Clone)]
pub struct DoryRecipe {
    /// Number of physical input sub-layers (`dory.input_layer_count`, default `16`).
    pub n_input_layers: u32,
    /// Number of physical shared recurrent sub-layers (`dory.recurrent_layer_count`, default `40`).
    pub n_recurrent_layers: u32,
    /// Number of physical output sub-layers (`dory.output_layer_count`, default `16`).
    pub n_output_layers: u32,
    /// Number of recurrent loop iterations (`dory.num_loops`, `1..=4`, default `2`).
    pub n_loops: u32,
    /// Embedding dimension (`dory.embedding_length`, default `2560`).
    pub hidden_dim: u32,
    /// `SwiGLU` intermediate dimension (`dory.feed_forward_length`, default `7168`).
    pub ffn_dim: u32,
    /// Number of query attention heads (`dory.attention.head_count`, default `16`).
    pub num_heads: u32,
    /// Number of key/value attention heads (`dory.attention.head_count_kv`, default `4`).
    pub num_kv_heads: u32,
    /// Per-head key/value dimension (`dory.attention.key_length`, default `256`).
    pub head_dim: u32,
    /// Sliding-window attention span (`dory.attention.sliding_window`, default `1024`).
    pub sliding_window: u32,
    /// Full-attention `RoPE` frequency base (`dory.rope.freq_base`, default `10_000_000.0`).
    pub rope_theta_full: f32,
    /// Sliding-window `RoPE` frequency base (`dory.rope.freq_base_2`, default `10_000.0`).
    pub rope_theta_swa: f32,
    /// Weight initialization standard deviation (`dory.init_std`, default `0.0177`).
    pub init_std: f32,
    /// nGPT residual eigen-rate initializer (`dory.alpha_init`, default `0.05`).
    pub alpha_init: f32,
    /// Attention sigmoid output gate scale initializer (`dory.gate_init`, default `sqrt(2560)`).
    pub gate_init: f32,
    /// Active KV cache mode (`per_loop` by default, or `last_loop`).
    pub kv_cache_mode: DoryKvCacheMode,
    /// Disaggregated sub-layer pattern string (`'S'`, `'*'`, `'g'`, `'-'`).
    pub layer_pattern: Cow<'static, str>,
    /// `RoPE` profile identifier parsed from `dory.rope.profile` (default `"dual_theta"`).
    pub rope_profile: Cow<'static, str>,
    /// Model vocabulary size (`dory.vocab_size` or `token_embd.weight` rows, default `131_072`).
    pub vocab_size: usize,
    /// Optional explicit final logit multiplier (`dory.logit_scale`).
    pub logit_scale: Option<f32>,
    /// Aligned `ChatML` (`bos = "<s>"`, `eos = "<|im_end|>"`) and `<think>` boundary metadata.
    pub stop_metadata: DoryStopMetadata,
    /// Optional pre-repacked physical sub-layer weight and scale cache shared across inference steps.
    physical_cache: Option<Arc<DoryPhysicalCache>>,
    /// Optional explicit output-row worker partition override (`None` tracks active Rayon pool).
    worker_partitions: Option<usize>,
}

impl PartialEq for DoryRecipe {
    fn eq(&self, other: &Self) -> bool {
        self.n_input_layers == other.n_input_layers
            && self.n_recurrent_layers == other.n_recurrent_layers
            && self.n_output_layers == other.n_output_layers
            && self.n_loops == other.n_loops
            && self.hidden_dim == other.hidden_dim
            && self.ffn_dim == other.ffn_dim
            && self.num_heads == other.num_heads
            && self.num_kv_heads == other.num_kv_heads
            && self.head_dim == other.head_dim
            && self.sliding_window == other.sliding_window
            && self.rope_theta_full == other.rope_theta_full
            && self.rope_theta_swa == other.rope_theta_swa
            && self.init_std == other.init_std
            && self.alpha_init == other.alpha_init
            && self.gate_init == other.gate_init
            && self.kv_cache_mode == other.kv_cache_mode
            && self.layer_pattern == other.layer_pattern
            && self.rope_profile == other.rope_profile
            && self.vocab_size == other.vocab_size
            && self.logit_scale == other.logit_scale
            && self.stop_metadata == other.stop_metadata
    }
}

impl Default for DoryRecipe {
    fn default() -> Self {
        Self::new()
    }
}

impl DoryRecipe {
    /// Creates a [`DoryRecipe`] configured with canonical `Dory1.0-4B` defaults.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            n_input_layers: 16,
            n_recurrent_layers: 40,
            n_output_layers: 16,
            n_loops: 2,
            hidden_dim: 2560,
            ffn_dim: 7168,
            num_heads: 16,
            num_kv_heads: 4,
            head_dim: 256,
            sliding_window: 1024,
            rope_theta_full: 10_000_000.0,
            rope_theta_swa: 10_000.0,
            init_std: 0.0177,
            alpha_init: 0.05,
            gate_init: 50.596_443,
            kv_cache_mode: DoryKvCacheMode::PerLoop,
            layer_pattern: Cow::Borrowed(CANONICAL_DORY_LAYER_PATTERN),
            rope_profile: Cow::Borrowed("dual_theta"),
            vocab_size: DORY_DEFAULT_VOCAB_SIZE,
            logit_scale: None,
            stop_metadata: DoryStopMetadata::new(),
            physical_cache: None,
            worker_partitions: None,
        }
    }

    /// Returns `true` if `quant` is supported by the `Dory1.0` execution and repack kernels.
    #[must_use]
    pub const fn is_supported_quant(quant: QuantType) -> bool {
        matches!(
            quant,
            QuantType::F32
                | QuantType::F16
                | QuantType::BF16
                | QuantType::Q4_0
                | QuantType::Q5_0
                | QuantType::Q8_0
                | QuantType::Q4_K_M
                | QuantType::Q5_K
                | QuantType::Q6_K
                | QuantType::NVFP4
                | QuantType::MXFP8
        ) || (cfg!(feature = "with-kernels")
            && matches!(
                quant,
                QuantType::Q2_K
                    | QuantType::Q3_K
                    | QuantType::Q4_1
                    | QuantType::Q5_1
                    | QuantType::IQ4_NL
                    | QuantType::IQ2_XXS
                    | QuantType::IQ2_XS
                    | QuantType::IQ2_S
                    | QuantType::IQ1_S
                    | QuantType::IQ1_M
                    | QuantType::IQ3_XXS
                    | QuantType::IQ3_S
                    | QuantType::IQ4_XS
            ))
    }

    /// Builds a load-time [`DoryPhysicalCache`] containing strictly `0..self.physical_layer_count()`
    /// repacked sub-layers and pre-decoded `128-byte`-aligned scale vectors.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error`] if `weights` is empty or any physical tensor fails admission.
    pub fn build_physical_cache(
        &self,
        weights: &dyn ModelWeights,
    ) -> Result<DoryPhysicalCache, K3Error> {
        DoryPhysicalCache::build(self, weights)
    }

    /// Attaches a pre-built physical weight and scale cache to this recipe for zero-repack inference.
    #[must_use]
    pub fn with_physical_cache(mut self, cache: Arc<DoryPhysicalCache>) -> Self {
        self.physical_cache = Some(cache);
        self
    }

    /// Builds and attaches a [`DoryPhysicalCache`] from loaded model `weights`.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error`] if repacking or scale decoding fails.
    pub fn attach_physical_cache(&mut self, weights: &dyn ModelWeights) -> Result<(), K3Error> {
        let cache = DoryPhysicalCache::build(self, weights)?;
        self.physical_cache = Some(Arc::new(cache));
        Ok(())
    }

    /// Borrows the attached load-time [`DoryPhysicalCache`], if present.
    #[must_use]
    pub fn physical_cache(&self) -> Option<&DoryPhysicalCache> {
        self.physical_cache.as_deref()
    }

    /// Detaches any cached physical sub-layer weights from this recipe.
    pub fn clear_physical_cache(&mut self) {
        self.physical_cache = None;
    }

    /// Sets an explicit output-row worker partition count for parallel `M = 1` GEMV (`None`
    /// uses [`rayon::current_num_threads`]).
    #[must_use]
    pub const fn with_worker_partitions(mut self, workers: Option<usize>) -> Self {
        self.worker_partitions = workers;
        self
    }

    /// Returns the configured worker partition override, if any.
    #[must_use]
    pub const fn worker_partitions(&self) -> Option<usize> {
        self.worker_partitions
    }

    /// Returns the `128-byte`-aligned [`jero_core::ScratchWorkspace`] byte capacity required for a
    /// zero-allocation [`ArchRecipe::decode_step`] pass up to `n_ctx` context tokens.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error`] if hyperparameters are invalid or scratch byte calculation overflows.
    pub fn decode_scratch_bytes(&self, n_ctx: usize) -> Result<usize, K3Error> {
        self.validate_hyperparams()?;
        Ok(dory_decode_scratch_layout(self, n_ctx.max(1))?.total_bytes)
    }

    /// Parses `dory.rope.profile` across string, unsigned/non-negative signed integer (`u32`/`i32`),
    /// returning a canonical profile identifier (`"dual_theta"`, `"neox"`, `"profile_{n}"`, etc.).
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] if `val` is empty or neither a string nor a
    /// non-negative integer.
    /// Parses `dory.rope.profile` from GGUF metadata (`String`, `Uint32`, `Int32`, or integer `Array`),
    /// returning a canonical profile identifier (`"dual_theta"`, `"neox"`, `"profile_{n}"`,
    /// `"profile_array:..."`, etc.).
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] if `val` is empty or neither a string,
    /// non-negative integer, nor non-empty non-negative integer array.
    pub fn parse_rope_profile(val: &GgufValue<'_>) -> Result<Cow<'static, str>, K3Error> {
        if let Some(s) = val.as_str() {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                return Err(K3Error::CapabilityMismatch {
                    architecture: "dory".to_owned(),
                    reason: "dory.rope.profile string must not be empty".to_owned(),
                });
            }
            return Ok(Cow::Owned(trimmed.to_owned()));
        }
        if let Some(u) = val.as_u32() {
            return Ok(Cow::Owned(format!("profile_{u}")));
        }
        if let Some(arr) = val.as_usize_array() {
            if arr.is_empty() {
                return Err(K3Error::CapabilityMismatch {
                    architecture: "dory".to_owned(),
                    reason: "dory.rope.profile integer array must not be empty".to_owned(),
                });
            }
            let joined = arr
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(",");
            return Ok(Cow::Owned(format!("profile_array:{joined}")));
        }
        Err(K3Error::CapabilityMismatch {
            architecture: "dory".to_owned(),
            reason: "dory.rope.profile must be a string, non-negative integer, or integer array"
                .to_owned(),
        })
    }

    /// Returns `true` when physical sub-layer `physical_idx` should use local SWA `RoPE` base
    /// (`rope_theta_swa`) rather than global full-context `RoPE` base (`rope_theta_full`).
    #[must_use]
    pub fn sublayer_uses_swa_rope(&self, physical_idx: u32, kind: DorySubLayerKind) -> bool {
        if let Some(rest) = self.rope_profile.strip_prefix("profile_array:")
            && let Some(raw_code) = rest.split(',').nth(physical_idx as usize)
            && let Ok(code) = raw_code.trim().parse::<u32>()
        {
            return match code {
                1 => false,
                2 => true,
                _ => kind != DorySubLayerKind::FullAttention,
            };
        }
        kind != DorySubLayerKind::FullAttention
    }

    /// Hydrates a [`DoryRecipe`] from parsed [`ModelMetadata`].
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] if the metadata architecture is not `"dory"` or if
    /// hyperparameters / `dory.layer_pattern` are malformed.
    #[expect(
        clippy::too_many_lines,
        reason = "hydrates Dory metadata fields and applies dimension-dependent fallback defaults"
    )]
    pub fn from_metadata(metadata: &ModelMetadata) -> Result<Self, K3Error> {
        if metadata.architecture() != "dory" {
            return Err(K3Error::CapabilityMismatch {
                architecture: metadata.architecture().to_owned(),
                reason: format!(
                    "expected architecture 'dory', got '{}'",
                    metadata.architecture()
                ),
            });
        }

        let mut recipe = Self::new();
        let mut explicit_gate_init: Option<f32> = None;
        if let Some(dory) = metadata.dory() {
            recipe.n_input_layers = dory.input_layer_count();
            recipe.n_recurrent_layers = dory.recurrent_layer_count();
            recipe.n_output_layers = dory.output_layer_count();
            recipe.n_loops = dory.num_loops();
            recipe.kv_cache_mode = DoryKvCacheMode::from_core(dory.recurrent_kv_cache_mode());
            recipe.layer_pattern = Cow::Owned(dory.layer_pattern().to_owned());
            let profile = dory.rope_profile().trim();
            if profile.is_empty() {
                return Err(K3Error::CapabilityMismatch {
                    architecture: "dory".to_owned(),
                    reason: "dory.rope.profile must not be empty".to_owned(),
                });
            }
            recipe.rope_profile = Cow::Owned(profile.to_owned());
            recipe.rope_theta_swa = dory.rope_freq_base_2();
            recipe.init_std = dory.init_std();
            recipe.alpha_init = dory.alpha_init();
            let g_init = dory.gate_init();
            if g_init.is_finite() && g_init > 0.0 {
                explicit_gate_init = Some(g_init);
            }
        }

        if let Ok(dim) = u32::try_from(metadata.embedding_dim())
            && dim > 0
        {
            recipe.hidden_dim = dim;
        }
        recipe.gate_init = explicit_gate_init.unwrap_or_else(|| {
            #[expect(clippy::cast_precision_loss, reason = "hidden_dim fits cleanly in f32")]
            {
                (recipe.hidden_dim as f32).sqrt().max(1.0)
            }
        });
        if let Some(ffn) = metadata
            .feed_forward_length()
            .and_then(|v| u32::try_from(v).ok())
            && ffn > 0
        {
            recipe.ffn_dim = ffn;
        }
        if let Ok(nh) = u32::try_from(metadata.head_count())
            && nh > 0
        {
            recipe.num_heads = nh;
        }
        if let Ok(nkv) = u32::try_from(metadata.head_count_kv())
            && nkv > 0
        {
            recipe.num_kv_heads = nkv;
        }
        if let Some(kl) = metadata
            .key_length()
            .and_then(|v| u32::try_from(v).ok())
            .filter(|&v| v > 0)
        {
            recipe.head_dim = kl;
        } else if recipe.hidden_dim != 2560 && recipe.num_heads > 0 {
            recipe.head_dim = (recipe.hidden_dim / recipe.num_heads).max(2);
        }
        if let Some(sw) = metadata
            .sliding_window()
            .and_then(|v| u32::try_from(v).ok())
            .filter(|&v| v > 0)
        {
            recipe.sliding_window = sw;
        }
        if let Some(freq) = metadata
            .rope_freq_base()
            .filter(|v| v.is_finite() && *v > 0.0)
        {
            recipe.rope_theta_full = freq;
        }
        if let Some(vs) = metadata.vocab_size().filter(|&v| v > 0) {
            recipe.vocab_size = vs;
        } else if let Some(embd) = metadata.find_tensor("token_embd.weight")
            && embd.shape().len() == 2
        {
            let hidden = recipe.hidden_dim as usize;
            let (d0, d1) = (embd.shape()[0], embd.shape()[1]);
            if d0 == hidden && d1 > 0 {
                recipe.vocab_size = d1;
            } else if d1 == hidden && d0 > 0 {
                recipe.vocab_size = d0;
            }
        }
        if let Some(ls) = metadata.logit_scale().filter(|v| v.is_finite() && *v > 0.0) {
            recipe.logit_scale = Some(ls);
        }

        recipe.validate_hyperparams()?;
        Ok(recipe)
    }

    /// Hydrates a [`DoryRecipe`] directly from a parsed [`GgufFile`], honoring string/integer/default
    /// `dory.rope.profile` encodings, dual-theta SWA/global `RoPE` frequencies, dynamic
    /// `dory.layer_pattern`, and `n_loops` / `kv_sharing` overrides.
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] if metadata keys or hyperparameters are invalid.
    pub fn from_gguf(gguf: &GgufFile<'_>) -> Result<Self, K3Error> {
        let mut recipe = Self::from_metadata(gguf.metadata())?;

        if let Some(val) = gguf.metadata_value("dory.rope.profile") {
            recipe.rope_profile = Self::parse_rope_profile(val)?;
        }
        if let Some(val) = gguf.metadata_value("dory.rope.freq_base_2") {
            let f = val.as_f32().ok_or_else(|| K3Error::CapabilityMismatch {
                architecture: "dory".to_owned(),
                reason: "dory.rope.freq_base_2 must be a float".to_owned(),
            })?;
            recipe.rope_theta_swa = f;
        }
        if let Some(val) = gguf.metadata_value("dory.rope.freq_base") {
            let f = val.as_f32().ok_or_else(|| K3Error::CapabilityMismatch {
                architecture: "dory".to_owned(),
                reason: "dory.rope.freq_base must be a float".to_owned(),
            })?;
            recipe.rope_theta_full = f;
        }
        if let Some(val) = gguf.metadata_value("dory.attention.sliding_window")
            && let Some(sw) = val.as_u32()
        {
            recipe.sliding_window = sw;
        }
        if let Some(val) = gguf.metadata_value("dory.n_loops") {
            let loops = val.as_u32().ok_or_else(|| K3Error::CapabilityMismatch {
                architecture: "dory".to_owned(),
                reason: "dory.n_loops must be an integer in 1..=4".to_owned(),
            })?;
            recipe = recipe.with_loops(loops)?;
        }
        if let Some(val) = gguf
            .metadata_value("dory.kv_sharing")
            .or_else(|| gguf.metadata_value("dory.recurrent_kv_cache_mode"))
        {
            let mode_str = val.as_str().ok_or_else(|| K3Error::CapabilityMismatch {
                architecture: "dory".to_owned(),
                reason: "dory KV cache sharing mode must be a string".to_owned(),
            })?;
            recipe.kv_cache_mode = DoryKvCacheMode::parse_gguf(mode_str)?;
        }
        if let Some(val) = gguf.metadata_value("dory.logit_scale") {
            let ls = val.as_f32().ok_or_else(|| K3Error::CapabilityMismatch {
                architecture: "dory".to_owned(),
                reason: "dory.logit_scale must be a float".to_owned(),
            })?;
            recipe.logit_scale = Some(ls);
        }

        recipe.stop_metadata = DoryStopMetadata::from_gguf(gguf)?;
        recipe.validate_hyperparams()?;
        Ok(recipe)
    }

    /// Returns a copy of this recipe with an overridden recurrent loop count (`1..=4`).
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] if `n_loops == 0` or `n_loops > 4`.
    pub fn with_loops(mut self, n_loops: u32) -> Result<Self, K3Error> {
        if n_loops == 0 || n_loops > 4 {
            return Err(K3Error::CapabilityMismatch {
                architecture: "dory".to_owned(),
                reason: format!("dory.num_loops must be in 1..=4, got {n_loops}"),
            });
        }
        self.n_loops = n_loops;
        Ok(self)
    }

    /// Returns a copy of this recipe with an explicit [`DoryKvCacheMode`] override.
    #[must_use]
    pub const fn with_kv_cache_mode(mut self, mode: DoryKvCacheMode) -> Self {
        self.kv_cache_mode = mode;
        self
    }

    /// Returns a copy of this recipe with a static sub-layer pattern string.
    #[must_use]
    pub fn with_layer_pattern(mut self, pattern: &'static str) -> Self {
        self.layer_pattern = Cow::Borrowed(pattern);
        self
    }

    /// Returns a copy of this recipe with a borrowed or heap-owned dynamic sub-layer pattern string.
    #[must_use]
    pub fn with_layer_pattern_owned(mut self, pattern: impl Into<Cow<'static, str>>) -> Self {
        self.layer_pattern = pattern.into();
        self
    }

    /// Returns a copy of this recipe with an explicit `RoPE` profile identifier.
    #[must_use]
    pub fn with_rope_profile(mut self, profile: impl Into<Cow<'static, str>>) -> Self {
        self.rope_profile = profile.into();
        self
    }

    /// Validates recipe hyperparameters and `layer_pattern` consistency.
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] if any dimension, loop count, `RoPE` parameter, or
    /// pattern entry is invalid.
    pub fn validate_hyperparams(&self) -> Result<(), K3Error> {
        if self.n_loops == 0 || self.n_loops > 4 {
            return Err(K3Error::CapabilityMismatch {
                architecture: "dory".to_owned(),
                reason: format!("dory.num_loops must be in 1..=4, got {}", self.n_loops),
            });
        }
        if self.hidden_dim < 2
            || self.ffn_dim == 0
            || self.num_heads == 0
            || self.num_kv_heads == 0
            || self.num_heads % self.num_kv_heads != 0
            || self.head_dim < 2
            || self.sliding_window == 0
        {
            return Err(K3Error::CapabilityMismatch {
                architecture: "dory".to_owned(),
                reason: "Dory architecture dimensions must be valid positive multiples".to_owned(),
            });
        }
        if !self.rope_theta_full.is_finite()
            || self.rope_theta_full <= 0.0
            || !self.rope_theta_swa.is_finite()
            || self.rope_theta_swa <= 0.0
            || !self.init_std.is_finite()
            || self.init_std <= 0.0
            || !self.alpha_init.is_finite()
            || !self.gate_init.is_finite()
        {
            return Err(K3Error::CapabilityMismatch {
                architecture: "dory".to_owned(),
                reason: "Dory RoPE/initializer constants must be positive finite values".to_owned(),
            });
        }
        if let Some(ls) = self.logit_scale
            && (!ls.is_finite() || ls <= 0.0)
        {
            return Err(K3Error::CapabilityMismatch {
                architecture: "dory".to_owned(),
                reason: format!("dory.logit_scale must be positive and finite, got {ls}"),
            });
        }
        self.validate_layer_pattern()
    }

    /// Validates that `layer_pattern` covers every physical sub-layer `0..physical_layer_count()`
    /// using only valid tokens (`'S'`, `'*'`, `'g'`, `'-'`).
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] if `physical_layer_count() == 0`, `layer_pattern`
    /// is shorter than `physical_layer_count()`, or any character is unrecognized.
    pub fn validate_layer_pattern(&self) -> Result<(), K3Error> {
        let physical = self.physical_layer_count() as usize;
        if physical == 0 {
            return Err(K3Error::CapabilityMismatch {
                architecture: "dory".to_owned(),
                reason: "dory physical layer count must be non-zero".to_owned(),
            });
        }
        let count = self.layer_pattern.chars().count();
        if count < physical {
            return Err(K3Error::CapabilityMismatch {
                architecture: "dory".to_owned(),
                reason: format!(
                    "dory.layer_pattern length ({count}) is shorter than physical layer count ({physical})"
                ),
            });
        }
        for (p, ch) in self.layer_pattern.chars().take(physical).enumerate() {
            DorySubLayerKind::from_pattern_char(ch).map_err(|_| K3Error::CapabilityMismatch {
                architecture: "dory".to_owned(),
                reason: format!(
                    "invalid character '{ch}' at physical sub-layer {p} in dory.layer_pattern"
                ),
            })?;
        }
        Ok(())
    }

    /// Total number of physical sub-layers stored in weight tensors (`n_input + n_recurrent + n_output`).
    #[must_use]
    pub const fn physical_layer_count(&self) -> u32 {
        self.n_input_layers
            .saturating_add(self.n_recurrent_layers)
            .saturating_add(self.n_output_layers)
    }

    /// Total number of virtual sub-layers executed per forward pass (`n_input + n_recurrent * n_loops + n_output`).
    #[must_use]
    pub const fn virtual_layer_count(&self) -> u32 {
        self.n_input_layers
            .saturating_add(self.n_recurrent_layers.saturating_mul(self.n_loops))
            .saturating_add(self.n_output_layers)
    }

    /// Counts how many physical attention sub-layers (`'S'`, `'*'`, `'g'`) appear within `[start..end)`.
    fn count_attention_in_physical_range(&self, start: u32, end: u32) -> Result<usize, K3Error> {
        let mut count = 0_usize;
        for p in start..end {
            if self.sublayer_kind(p)?.has_kv_cache() {
                count += 1;
            }
        }
        Ok(count)
    }

    /// Returns the compact count of KV cache slots allocated strictly for attention sub-layers
    /// (`'S'`, `'*'`, `'g'`) across the configured loops and [`DoryKvCacheMode`], excluding all
    /// `'-'` MLP sub-layers (and sharing recurrent attention slots in [`DoryKvCacheMode::LastLoop`]).
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] if `layer_pattern` is malformed or truncated.
    pub fn attention_kv_layer_count(&self) -> Result<usize, K3Error> {
        let rec_start = self.n_input_layers;
        let out_start = rec_start.saturating_add(self.n_recurrent_layers);
        let n_physical = self.physical_layer_count();

        let in_attn = self.count_attention_in_physical_range(0, rec_start)?;
        let rec_attn = self.count_attention_in_physical_range(rec_start, out_start)?;
        let out_attn = self.count_attention_in_physical_range(out_start, n_physical)?;

        let rec_slots = match self.kv_cache_mode {
            DoryKvCacheMode::PerLoop => rec_attn.saturating_mul(self.n_loops as usize),
            DoryKvCacheMode::LastLoop => rec_attn,
        };
        Ok(in_attn.saturating_add(rec_slots).saturating_add(out_attn))
    }

    /// Maps a virtual execution sub-layer index (`0..virtual_layer_count()`) to its compact
    /// attention-only KV cache slot index (`0..attention_kv_layer_count()`), or `None` if the
    /// underlying sub-layer is an MLP (`'-'`) with no KV state.
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] if `virtual_idx >= self.virtual_layer_count()` or
    /// `layer_pattern` is invalid.
    pub fn virtual_to_attention_kv_slot(&self, virtual_idx: u32) -> Result<Option<usize>, K3Error> {
        let physical = self.virtual_to_physical_layer(virtual_idx)?;
        if !self.sublayer_kind(physical)?.has_kv_cache() {
            return Ok(None);
        }

        let rec_start = self.n_input_layers;
        let out_phys_start = rec_start.saturating_add(self.n_recurrent_layers);
        let in_attn = self.count_attention_in_physical_range(0, rec_start)?;
        let rec_attn = self.count_attention_in_physical_range(rec_start, out_phys_start)?;

        if virtual_idx < self.n_input_layers {
            let offset = self.count_attention_in_physical_range(0, physical)?;
            return Ok(Some(offset));
        }

        let recurrent_span = self.n_recurrent_layers.saturating_mul(self.n_loops);
        let rec_virt_end = self.n_input_layers.saturating_add(recurrent_span);
        if virtual_idx < rec_virt_end {
            let rec_offset = self.count_attention_in_physical_range(rec_start, physical)?;
            let slot = match self.kv_cache_mode {
                DoryKvCacheMode::PerLoop => {
                    let loop_idx =
                        ((virtual_idx - self.n_input_layers) / self.n_recurrent_layers) as usize;
                    in_attn
                        .saturating_add(loop_idx.saturating_mul(rec_attn))
                        .saturating_add(rec_offset)
                }
                DoryKvCacheMode::LastLoop => in_attn.saturating_add(rec_offset),
            };
            return Ok(Some(slot));
        }

        let rec_slots = match self.kv_cache_mode {
            DoryKvCacheMode::PerLoop => rec_attn.saturating_mul(self.n_loops as usize),
            DoryKvCacheMode::LastLoop => rec_attn,
        };
        let out_offset = self.count_attention_in_physical_range(out_phys_start, physical)?;
        Ok(Some(
            in_attn.saturating_add(rec_slots).saturating_add(out_offset),
        ))
    }

    /// Builds the compact attention-only [`KvGeometry`] for a sequence capacity of `seq_capacity`.
    ///
    /// # Errors
    /// Returns [`K3Error`] if `attention_kv_layer_count() == 0`, dimensions are invalid, or buffer
    /// sizing overflows `usize`.
    pub fn kv_geometry(&self, seq_capacity: usize) -> Result<KvGeometry, K3Error> {
        let num_layers = self.attention_kv_layer_count()?;
        let sliding = (self.sliding_window > 0).then_some(self.sliding_window as usize);
        KvGeometry::new(
            num_layers,
            self.num_kv_heads as usize,
            self.head_dim as usize,
            seq_capacity,
            sliding,
        )
    }

    /// Maps a virtual execution sub-layer index `virtual_idx` (`0..virtual_layer_count()`)
    /// to its backing physical weight sub-layer index (`0..physical_layer_count()`).
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] if `virtual_idx >= self.virtual_layer_count()`.
    pub fn virtual_to_physical_layer(&self, virtual_idx: u32) -> Result<u32, K3Error> {
        let total_virtual = self.virtual_layer_count();
        if virtual_idx >= total_virtual {
            return Err(K3Error::CapabilityMismatch {
                architecture: "dory".to_owned(),
                reason: format!(
                    "virtual sub-layer index {virtual_idx} out of bounds (total virtual layers: {total_virtual})"
                ),
            });
        }

        if virtual_idx < self.n_input_layers {
            Ok(virtual_idx)
        } else {
            let recurrent_span = self.n_recurrent_layers.saturating_mul(self.n_loops);
            let rec_end = self.n_input_layers.saturating_add(recurrent_span);
            if virtual_idx < rec_end {
                let offset = (virtual_idx - self.n_input_layers) % self.n_recurrent_layers;
                Ok(self.n_input_layers + offset)
            } else {
                let out_offset = virtual_idx - rec_end;
                Ok(self.n_input_layers + self.n_recurrent_layers + out_offset)
            }
        }
    }

    /// Maps a virtual execution sub-layer index `virtual_idx` to its KV cache layer slot index
    /// according to [`Self::kv_cache_mode`] (`last_loop` collapses recurrent loops to physical index `p`).
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] if `virtual_idx >= self.virtual_layer_count()`.
    pub fn virtual_to_cache_layer(&self, virtual_idx: u32) -> Result<u32, K3Error> {
        let physical = self.virtual_to_physical_layer(virtual_idx)?;
        let is_recurrent = physical >= self.n_input_layers
            && physical < self.n_input_layers.saturating_add(self.n_recurrent_layers);
        if is_recurrent && self.kv_cache_mode == DoryKvCacheMode::LastLoop {
            Ok(physical)
        } else {
            Ok(virtual_idx)
        }
    }

    /// Resolves the [`DorySubLayerKind`] for physical sub-layer `physical_idx`.
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] if `physical_idx` is out of bounds or the pattern character is invalid.
    pub fn sublayer_kind(&self, physical_idx: u32) -> Result<DorySubLayerKind, K3Error> {
        let n_physical = self.physical_layer_count();
        if physical_idx >= n_physical {
            return Err(K3Error::CapabilityMismatch {
                architecture: "dory".to_owned(),
                reason: format!(
                    "physical sub-layer index {physical_idx} out of bounds (physical_layer_count={n_physical})"
                ),
            });
        }
        let ch = self
            .layer_pattern
            .chars()
            .nth(physical_idx as usize)
            .ok_or_else(|| K3Error::CapabilityMismatch {
                architecture: "dory".to_owned(),
                reason: format!(
                    "dory.layer_pattern has no entry at physical sub-layer {physical_idx}"
                ),
            })?;
        DorySubLayerKind::from_pattern_char(ch)
    }

    /// Executes the 3-segment looped virtual execution schedule for a single token at `pos`:
    /// 1. Input Block (`0 .. n_input`),
    /// 2. Latching `input_h = cur` at `il == n_input`,
    /// 3. Executing `n_loops` iterations of the Shared Recurrent Block (`n_input .. n_input + n_recurrent`)
    ///    with loop-entry input re-injection `cur = L2Norm(cur + input_h)` and loop-exit `cur = L2Norm(cur)`,
    /// 4. Output Block (`n_input + n_recurrent .. n_physical`).
    ///
    /// Uses `self.physical_cache()` if pre-attached, or builds a load-time [`DoryPhysicalCache`]
    /// once for the schedule so zero per-step scale decoding occurs inside recurrent loops.
    ///
    /// # Errors
    /// Returns [`K3Error`] if tensor bounds, KV cache capacity, or sub-layer dimensions are invalid.
    pub fn execute_dory_virtual_schedule(
        &self,
        token_id: u32,
        pos: usize,
        kv_cache: &mut [f32],
        weights: &dyn ModelWeights,
    ) -> Result<Vec<f32>, K3Error> {
        self.execute_dory_virtual_schedule_inner(token_id, pos, kv_cache, None, weights)
    }

    /// Executes the 3-segment looped virtual schedule against an explicit pre-built
    /// [`DoryPhysicalCache`], reusing pre-repacked `RepackedWeight` matrices and `128-byte`-aligned
    /// scale vectors with zero repeated decoding.
    ///
    /// # Errors
    /// Returns [`K3Error`] if tensor bounds, KV cache capacity, or sub-layer dimensions are invalid.
    pub fn execute_dory_virtual_schedule_with_cache(
        &self,
        token_id: u32,
        pos: usize,
        kv_cache: &mut [f32],
        cache: &DoryPhysicalCache,
        weights: &dyn ModelWeights,
    ) -> Result<Vec<f32>, K3Error> {
        self.execute_dory_virtual_schedule_inner(token_id, pos, kv_cache, Some(cache), weights)
    }

    /// Executes prompt prefill using an explicit pre-built [`DoryPhysicalCache`], eliminating
    /// all weight repacking and scale decoding across the prefill sequence and recurrent loops.
    ///
    /// # Errors
    /// Returns [`K3Error`] on context overflow, invalid cache state, or bounds mismatch.
    pub fn prefill_step_with_cache(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
        cache: &DoryPhysicalCache,
    ) -> Result<(), K3Error> {
        self.prefill_step_inner(ctx, weights, Some(cache))
    }

    /// Executes single-token autoregressive decode using an explicit pre-built [`DoryPhysicalCache`].
    ///
    /// # Errors
    /// Returns [`K3Error`] on missing decode token, context overflow, or bounds mismatch.
    pub fn decode_step_with_cache(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
        cache: &DoryPhysicalCache,
    ) -> Result<(), K3Error> {
        self.decode_step_inner(ctx, weights, Some(cache))
    }

    fn execute_dory_virtual_schedule_inner(
        &self,
        token_id: u32,
        pos: usize,
        kv_cache: &mut [f32],
        explicit_cache: Option<&DoryPhysicalCache>,
        weights: &dyn ModelWeights,
    ) -> Result<Vec<f32>, K3Error> {
        let num_kv_slots = self.attention_kv_layer_count()?;
        let mut kv_view = if num_kv_slots > 0 {
            let kv_dim = (self.num_kv_heads as usize)
                .max(1)
                .saturating_mul((self.head_dim as usize).max(2));
            let slot_elems = num_kv_slots.saturating_mul(2).saturating_mul(kv_dim);
            let seq_capacity = kv_cache.len().checked_div(slot_elems).unwrap_or(0);
            if seq_capacity <= pos {
                if weights.tensor_count() > 0 {
                    return if seq_capacity == 0 {
                        Err(K3Error::TensorBoundsError {
                            tensor_name: "kv_cache".to_owned(),
                            offset: 0,
                            byte_len: slot_elems
                                .saturating_mul(pos + 1)
                                .saturating_mul(size_of::<f32>()),
                            buffer_len: size_of_val(kv_cache),
                            reason: format!(
                                "kv_cache buffer length {} cannot hold compact Dory attention slot count {num_kv_slots} at pos {pos}",
                                kv_cache.len()
                            ),
                        })
                    } else {
                        Err(K3Error::ContextLengthExceeded {
                            requested_tokens: pos + 1,
                            max_context_tokens: seq_capacity,
                        })
                    };
                }
                None
            } else {
                let geom = self.kv_geometry(seq_capacity)?;
                Some(KvCacheView::new(kv_cache, geom)?)
            }
        } else {
            None
        };

        let resolved = self.resolve_execution_cache(explicit_cache, weights)?;
        let req = self.decode_scratch_bytes(pos + 1)?;
        let mut ws = ScratchWorkspace::new(req)?;
        let mut out = vec![0.0_f32; (self.hidden_dim as usize).max(2)];
        let workers = quant::effective_worker_count(self.worker_partitions);
        self.run_decode_schedule_into(
            token_id,
            pos,
            kv_view.as_mut(),
            resolved.as_ref().map(ResolvedCache::as_ref),
            weights,
            &mut ws,
            workers,
            &mut out,
        )?;
        Ok(out)
    }

    fn resolve_execution_cache<'a>(
        &'a self,
        explicit_cache: Option<&'a DoryPhysicalCache>,
        weights: &dyn ModelWeights,
    ) -> Result<Option<ResolvedCache<'a>>, K3Error> {
        if let Some(cache) = explicit_cache {
            return Ok(Some(ResolvedCache::Borrowed(cache)));
        }
        if let Some(cache) = self.physical_cache.as_deref() {
            return Ok(Some(ResolvedCache::Borrowed(cache)));
        }
        if weights.tensor_count() == 0 {
            return Ok(None);
        }
        let shared = get_or_build_global_dory_cache(self, weights)?;
        Ok(Some(ResolvedCache::Shared(shared)))
    }

    fn prefill_step_inner(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
        explicit_cache: Option<&DoryPhysicalCache>,
    ) -> Result<(), K3Error> {
        let tokens: Vec<u32> = ctx.prompt_tokens().to_vec();
        if tokens.is_empty() {
            return Err(K3Error::CapabilityMismatch {
                architecture: "dory".to_owned(),
                reason: "Dory prefill_step requires at least one prompt token".to_owned(),
            });
        }

        let n_ctx = ctx.n_ctx();
        let start_pos = ctx.position();
        let end_pos =
            start_pos
                .checked_add(tokens.len())
                .ok_or(K3Error::ContextLengthExceeded {
                    requested_tokens: usize::MAX,
                    max_context_tokens: n_ctx,
                })?;
        if end_pos > n_ctx {
            return Err(K3Error::ContextLengthExceeded {
                requested_tokens: end_pos,
                max_context_tokens: n_ctx,
            });
        }

        let resolved = self.resolve_execution_cache(explicit_cache, weights)?;
        let cache_ref = resolved.as_ref().map(ResolvedCache::as_ref);

        let num_kv_slots = self.attention_kv_layer_count()?;
        let compute_logits = ctx.compute_logits();
        let (logits_buf, kv_buf) = ctx.buffers_mut();
        let mut kv_view = if num_kv_slots > 0 {
            let geom = self.kv_geometry(n_ctx)?;
            if weights.tensor_count() > 0 {
                Some(KvCacheView::new(kv_buf, geom)?)
            } else {
                KvCacheView::new(kv_buf, geom).ok()
            }
        } else {
            None
        };

        let last_hidden = self.execute_dory_batched_prefill_with_cache(
            &tokens,
            start_pos,
            kv_view.as_mut(),
            cache_ref,
            weights,
        )?;

        if compute_logits {
            populate_dory_logits(self, &last_hidden, logits_buf, weights, cache_ref)?;
        }
        ctx.advance_position(tokens.len())?;
        Ok(())
    }

    fn decode_step_inner(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
        explicit_cache: Option<&DoryPhysicalCache>,
    ) -> Result<(), K3Error> {
        let token_id = ctx
            .decode_token()
            .ok_or_else(|| K3Error::CapabilityMismatch {
                architecture: "dory".to_owned(),
                reason: "Dory decode_step requires a staged decode_token".to_owned(),
            })?;
        let n_ctx = ctx.n_ctx();
        let pos = ctx.position();
        if pos >= n_ctx {
            return Err(K3Error::ContextLengthExceeded {
                requested_tokens: pos + 1,
                max_context_tokens: n_ctx,
            });
        }

        let resolved = self.resolve_execution_cache(explicit_cache, weights)?;
        let cache_ref = resolved.as_ref().map(ResolvedCache::as_ref);
        let geom = (self.attention_kv_layer_count()? > 0)
            .then(|| self.kv_geometry(n_ctx))
            .transpose()?;
        let required_scratch = self.decode_scratch_bytes(pos + 1)?;
        let (logits_buf, kv_buf, scratch_opt) = ctx.buffers_and_scratch_mut();
        let mut owned_scratch = None;
        let active_scratch =
            resolve_decode_scratch(required_scratch, scratch_opt, &mut owned_scratch)?;
        let mut kv_view = resolve_decode_kv_view(geom, kv_buf, weights)?;

        let hidden_dim = (self.hidden_dim as usize).max(2);
        let head_dim = (self.head_dim as usize).max(2);
        let half_head_dim = (head_dim / 2).max(1);
        let workers = quant::effective_worker_count(self.worker_partitions);

        with_dory_decode_state(hidden_dim, half_head_dim, active_scratch, |state, arena| {
            self.execute_dory_schedule_with_cache(
                token_id,
                pos,
                kv_view.as_mut(),
                cache_ref,
                weights,
                state,
                arena,
                workers,
            )?;
            arena.run_scoped(|scope| {
                let m1_bytes = quant::m1_act_scratch_bytes(hidden_dim);
                let act_scratch = if m1_bytes > 0 {
                    scope.alloc_u8(m1_bytes)?
                } else {
                    &mut []
                };
                populate_dory_logits_with_scratch(
                    self,
                    state.cur,
                    logits_buf,
                    weights,
                    cache_ref,
                    act_scratch,
                    workers,
                )
            })
        })?;
        ctx.advance_position(1)?;
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "standalone final hidden runner copies final state into caller buffer"
    )]
    fn run_decode_schedule_into(
        &self,
        token_id: u32,
        pos: usize,
        kv_view: Option<&mut KvCacheView<'_>>,
        cache: Option<&DoryPhysicalCache>,
        weights: &dyn ModelWeights,
        ws: &mut ScratchWorkspace,
        workers: usize,
        out: &mut [f32],
    ) -> Result<(), K3Error> {
        let hidden_dim = (self.hidden_dim as usize).max(2);
        let head_dim = (self.head_dim as usize).max(2);
        let half_head_dim = (head_dim / 2).max(1);
        with_dory_decode_state(hidden_dim, half_head_dim, ws, |state, arena| {
            self.execute_dory_schedule_with_cache(
                token_id, pos, kv_view, cache, weights, state, arena, workers,
            )?;
            out.copy_from_slice(state.cur);
            Ok(())
        })
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "full single-token decode schedule passes KV cache, physical cache, persistent state, scratch arena, and worker count"
    )]
    fn execute_dory_schedule_with_cache(
        &self,
        token_id: u32,
        pos: usize,
        mut kv_view: Option<&mut KvCacheView<'_>>,
        cache: Option<&DoryPhysicalCache>,
        weights: &dyn ModelWeights,
        state: &mut DoryDecodeState<'_>,
        arena: &mut ScratchArena<'_, '_>,
        workers: usize,
    ) -> Result<(), K3Error> {
        match weights.tensor("token_embd.weight") {
            Ok(embd) => {
                let global_scale = if embd.quant() == QuantType::NVFP4 {
                    if let Some(c) = cache {
                        c.token_embd_nvfp4_scale()
                    } else {
                        quant::resolve_nvfp4_global_scale(weights, embd.name())?
                    }
                } else {
                    1.0_f32
                };
                extract_token_embedding_into(&embd, token_id, state.cur, global_scale)?;
            }
            Err(err) => {
                if weights.tensor_count() == 0 {
                    synthetic_unit_embedding_into(token_id, state.cur);
                } else {
                    return Err(err);
                }
            }
        }
        l2_normalize_in_place(state.cur, DORY_L2_EPS);

        let Some(physical_cache) = cache else {
            return Ok(());
        };

        let head_dim = (self.head_dim as usize).max(2);
        init_rope_cos_sin_from_inv_freq(
            self,
            pos,
            head_dim,
            Some(physical_cache.rope_inv_freq_full()),
            state.cos_full,
            state.sin_full,
            self.rope_theta_full,
        )?;
        init_rope_cos_sin_from_inv_freq(
            self,
            pos,
            head_dim,
            Some(physical_cache.rope_inv_freq_swa()),
            state.cos_swa,
            state.sin_swa,
            self.rope_theta_swa,
        )?;

        let mut virtual_idx = 0_u32;

        // 1. Input Block (0 .. n_input_layers)
        self.execute_physical_range_cached(
            0..self.n_input_layers,
            &mut virtual_idx,
            pos,
            kv_view.as_deref_mut(),
            physical_cache,
            state,
            arena,
            workers,
        )?;

        // 2. Latch input_h = cur at il == n_input_layers
        state.input_h.copy_from_slice(state.cur);

        // 3. Shared Recurrent Block (n_loops iterations of n_input_layers .. n_input_layers + n_recurrent_layers)
        let rec_end = self.n_input_layers + self.n_recurrent_layers;
        for _loop_idx in 0..self.n_loops {
            // Loop-entry input feature re-injection: cur = L2Norm(cur + input_h)
            for (c, &inp) in state.cur.iter_mut().zip(state.input_h.iter()) {
                *c += inp;
            }
            l2_normalize_in_place(state.cur, DORY_L2_EPS);

            self.execute_physical_range_cached(
                self.n_input_layers..rec_end,
                &mut virtual_idx,
                pos,
                kv_view.as_deref_mut(),
                physical_cache,
                state,
                arena,
                workers,
            )?;

            // Loop-exit normalization: cur = L2Norm(cur)
            l2_normalize_in_place(state.cur, DORY_L2_EPS);
        }

        // 4. Output Block (n_input_layers + n_recurrent_layers .. n_physical)
        let n_physical = self.physical_layer_count();
        self.execute_physical_range_cached(
            rec_end..n_physical,
            &mut virtual_idx,
            pos,
            kv_view,
            physical_cache,
            state,
            arena,
            workers,
        )?;

        Ok(())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "coordinates batched Dory prefill across physical sublayers and KV cache"
    )]
    fn execute_dory_batched_prefill_with_cache(
        &self,
        tokens: &[u32],
        start_pos: usize,
        mut kv_view: Option<&mut KvCacheView<'_>>,
        cache: Option<&DoryPhysicalCache>,
        weights: &dyn ModelWeights,
    ) -> Result<Vec<f32>, K3Error> {
        let m = tokens.len();
        let hidden_dim = (self.hidden_dim as usize).max(2);
        let mut cur = vec![0.0_f32; m * hidden_dim];

        match weights.tensor("token_embd.weight") {
            Ok(embd) => {
                let global_scale = if embd.quant() == QuantType::NVFP4 {
                    if let Some(c) = cache {
                        c.token_embd_nvfp4_scale()
                    } else {
                        quant::resolve_nvfp4_global_scale(weights, embd.name())?
                    }
                } else {
                    1.0_f32
                };
                for (row_idx, &token_id) in tokens.iter().enumerate() {
                    let row_dst = &mut cur[row_idx * hidden_dim..(row_idx + 1) * hidden_dim];
                    quant::dequantize_row_to_f32_scaled(
                        &embd,
                        token_id as usize,
                        hidden_dim,
                        row_dst,
                        global_scale,
                    )?;
                    l2_normalize_in_place(row_dst, DORY_L2_EPS);
                }
            }
            Err(err) => {
                if weights.tensor_count() == 0 {
                    for (row_idx, &token_id) in tokens.iter().enumerate() {
                        let row_dst = &mut cur[row_idx * hidden_dim..(row_idx + 1) * hidden_dim];
                        row_dst.copy_from_slice(&synthetic_unit_embedding(token_id, hidden_dim));
                        l2_normalize_in_place(row_dst, DORY_L2_EPS);
                    }
                } else {
                    return Err(err);
                }
            }
        }

        let Some(physical_cache) = cache else {
            return Ok(cur[(m - 1) * hidden_dim..].to_vec());
        };

        let mut scratch = DoryPrefillScratch::new(m, hidden_dim);
        let head_dim = (self.head_dim as usize).max(2);
        let half_hd = (head_dim / 2).max(1);
        scratch.cos_full.resize(m * half_hd, 0.0_f32);
        scratch.sin_full.resize(m * half_hd, 0.0_f32);
        scratch.cos_swa.resize(m * half_hd, 0.0_f32);
        scratch.sin_swa.resize(m * half_hd, 0.0_f32);
        for t in 0..m {
            let off = t * half_hd;
            init_rope_cos_sin_from_inv_freq(
                self,
                start_pos + t,
                head_dim,
                Some(physical_cache.rope_inv_freq_full()),
                &mut scratch.cos_full[off..off + half_hd],
                &mut scratch.sin_full[off..off + half_hd],
                self.rope_theta_full,
            )?;
            init_rope_cos_sin_from_inv_freq(
                self,
                start_pos + t,
                head_dim,
                Some(physical_cache.rope_inv_freq_swa()),
                &mut scratch.cos_swa[off..off + half_hd],
                &mut scratch.sin_swa[off..off + half_hd],
                self.rope_theta_swa,
            )?;
        }
        let mut virtual_idx = 0_u32;

        // 1. Input Block (0 .. n_input_layers) across all M tokens
        self.execute_physical_range_batched_cached(
            &mut cur,
            m,
            0..self.n_input_layers,
            &mut virtual_idx,
            start_pos,
            kv_view.as_deref_mut(),
            physical_cache,
            &mut scratch,
        )?;

        // 2. Latch [M, hidden_dim] anchor at il == n_input_layers
        let input_h = cur.clone();

        // 3. Shared Recurrent Block (n_loops iterations of n_input_layers .. rec_end)
        let rec_end = self.n_input_layers + self.n_recurrent_layers;
        for _loop_idx in 0..self.n_loops {
            // Loop-entry batched re-injection: cur[t] = L2Norm(cur[t] + input_h[t])
            for (c, &inp) in cur.iter_mut().zip(input_h.iter()) {
                *c += inp;
            }
            l2_normalize_rows_in_place(&mut cur, hidden_dim, DORY_L2_EPS);

            self.execute_physical_range_batched_cached(
                &mut cur,
                m,
                self.n_input_layers..rec_end,
                &mut virtual_idx,
                start_pos,
                kv_view.as_deref_mut(),
                physical_cache,
                &mut scratch,
            )?;

            // Loop-exit batched normalization: cur[t] = L2Norm(cur[t])
            l2_normalize_rows_in_place(&mut cur, hidden_dim, DORY_L2_EPS);
        }

        // 4. Output Block (rec_end .. n_physical) across all M tokens
        let n_physical = self.physical_layer_count();
        self.execute_physical_range_batched_cached(
            &mut cur,
            m,
            rec_end..n_physical,
            &mut virtual_idx,
            start_pos,
            kv_view,
            physical_cache,
            &mut scratch,
        )?;

        Ok(cur[(m - 1) * hidden_dim..].to_vec())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "physical segment range passes sublayer range, KV cache, physical cache, persistent state, scratch arena, and worker count"
    )]
    fn execute_physical_range_cached(
        &self,
        phys_range: std::ops::Range<u32>,
        virtual_idx: &mut u32,
        pos: usize,
        mut kv_view: Option<&mut KvCacheView<'_>>,
        cache: &DoryPhysicalCache,
        state: &mut DoryDecodeState<'_>,
        arena: &mut ScratchArena<'_, '_>,
        workers: usize,
    ) -> Result<(), K3Error> {
        for p in phys_range {
            self.execute_physical_sublayer_cached(
                p,
                *virtual_idx,
                pos,
                kv_view.as_deref_mut(),
                cache,
                state,
                arena,
                workers,
            )?;
            *virtual_idx += 1;
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "segment execution passes batched hidden tensor, sequence offset, cache, and shared scratch"
    )]
    fn execute_physical_range_batched_cached(
        &self,
        cur: &mut [f32],
        m: usize,
        phys_range: std::ops::Range<u32>,
        virtual_idx: &mut u32,
        start_pos: usize,
        mut kv_view: Option<&mut KvCacheView<'_>>,
        cache: &DoryPhysicalCache,
        scratch: &mut DoryPrefillScratch,
    ) -> Result<(), K3Error> {
        for p in phys_range {
            let sublayer = cache.get(p)?;
            let alpha_scale = sublayer.residual_alpha_scale();
            match sublayer {
                DoryPhysicalSubLayer::Attention { attn_alpha, .. } => {
                    let (kv_slot, kv) =
                        resolve_kv_slot_and_view(self, p, *virtual_idx, kv_view.as_deref_mut())?;
                    run_dory_attention_batched_cached(
                        self, cur, m, start_pos, kv_slot, kv, sublayer, scratch,
                    )?;
                    apply_ngpt_residual_update_batch(
                        cur,
                        &scratch.sub_out,
                        attn_alpha.as_slice(),
                        alpha_scale,
                        &mut scratch.residual_row,
                        m,
                    )?;
                }
                DoryPhysicalSubLayer::Mlp { mlp_alpha, .. } => {
                    run_dory_mlp_batched_cached(self, cur, m, sublayer, scratch)?;
                    apply_ngpt_residual_update_batch(
                        cur,
                        &scratch.sub_out,
                        mlp_alpha.as_slice(),
                        alpha_scale,
                        &mut scratch.residual_row,
                        m,
                    )?;
                }
            }
            *virtual_idx += 1;
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "sublayer dispatch passes physical/virtual index, position, KV view, physical cache, persistent state, scratch arena, and worker count"
    )]
    fn execute_physical_sublayer_cached(
        &self,
        physical_idx: u32,
        virtual_idx: u32,
        pos: usize,
        kv_view: Option<&mut KvCacheView<'_>>,
        cache: &DoryPhysicalCache,
        state: &mut DoryDecodeState<'_>,
        arena: &mut ScratchArena<'_, '_>,
        workers: usize,
    ) -> Result<(), K3Error> {
        let sublayer = cache.get(physical_idx)?;
        let alpha_scale = sublayer.residual_alpha_scale();
        let run_in_scope = |scope: &ScratchScope<'_>| -> Result<(), K3Error> {
            let hidden_dim = state.cur.len();
            match sublayer {
                DoryPhysicalSubLayer::Attention { attn_alpha, .. } => {
                    let (kv_slot, kv) =
                        resolve_kv_slot_and_view(self, physical_idx, virtual_idx, kv_view)?;
                    let sub_out = scope.alloc_f32(hidden_dim)?;
                    let residual_scratch = scope.alloc_f32(hidden_dim)?;
                    run_dory_attention_in_scope(
                        self, pos, kv_slot, kv, sublayer, state, scope, sub_out, workers,
                    )?;
                    apply_ngpt_residual_update_with_scratch_scaled(
                        state.cur,
                        sub_out,
                        attn_alpha.as_slice(),
                        alpha_scale,
                        residual_scratch,
                    )
                }
                DoryPhysicalSubLayer::Mlp { mlp_alpha, .. } => {
                    let sub_out = scope.alloc_f32(hidden_dim)?;
                    let residual_scratch = scope.alloc_f32(hidden_dim)?;
                    run_dory_mlp_in_scope(self, sublayer, state.cur, scope, sub_out, workers)?;
                    apply_ngpt_residual_update_with_scratch_scaled(
                        state.cur,
                        sub_out,
                        mlp_alpha.as_slice(),
                        alpha_scale,
                        residual_scratch,
                    )
                }
            }
        };

        arena.run_scoped(run_in_scope)
    }
}

const STACK_CUR_HIDDEN_MAX: usize = 4096;
const STACK_ROPE_HALF_MAX: usize = 512;

enum ScratchArena<'a, 'b> {
    Workspace(&'a mut ScratchWorkspace),
    Scope(&'a ScratchScope<'b>),
}

impl ScratchArena<'_, '_> {
    fn run_scoped<F, R>(&mut self, op: F) -> Result<R, K3Error>
    where
        F: FnOnce(&ScratchScope<'_>) -> Result<R, K3Error>,
    {
        match self {
            Self::Workspace(ws) => {
                // Rewind per-layer scratch at every virtual layer so peak capacity stays O(1) in n_loops.
                let mut cp = ws.checkpoint();
                let scope = cp.workspace().scope();
                op(&scope)
            }
            Self::Scope(scope) => op(scope),
        }
    }
}

fn resolve_decode_scratch<'a>(
    required_bytes: usize,
    scratch_opt: Option<&'a mut ScratchWorkspace>,
    owned_scratch: &'a mut Option<ScratchWorkspace>,
) -> Result<&'a mut ScratchWorkspace, K3Error> {
    let active = if let Some(ws) = scratch_opt {
        ws
    } else {
        owned_scratch.insert(ScratchWorkspace::new(required_bytes)?)
    };
    if active.remaining_bytes() < required_bytes {
        return Err(K3Error::TensorBoundsError {
            tensor_name: "dory_decode_scratch".to_owned(),
            offset: active.used_bytes(),
            byte_len: required_bytes,
            buffer_len: active.remaining_bytes(),
            reason: format!(
                "ScratchWorkspace remaining {} bytes < required {required_bytes}",
                active.remaining_bytes()
            ),
        });
    }
    Ok(active)
}

fn resolve_decode_kv_view<'a>(
    geom: Option<KvGeometry>,
    kv_buf: &'a mut [f32],
    weights: &dyn ModelWeights,
) -> Result<Option<KvCacheView<'a>>, K3Error> {
    match geom {
        Some(g) if weights.tensor_count() > 0 => Ok(Some(KvCacheView::new(kv_buf, g)?)),
        Some(g) => Ok(KvCacheView::new(kv_buf, g).ok()),
        None => Ok(None),
    }
}

fn with_dory_decode_state<F>(
    hidden_dim: usize,
    half_head_dim: usize,
    ws: &mut ScratchWorkspace,
    op: F,
) -> Result<(), K3Error>
where
    F: FnOnce(&mut DoryDecodeState<'_>, &mut ScratchArena<'_, '_>) -> Result<(), K3Error>,
{
    if hidden_dim <= STACK_CUR_HIDDEN_MAX && half_head_dim <= STACK_ROPE_HALF_MAX {
        let mut cur_buf = [0.0_f32; STACK_CUR_HIDDEN_MAX];
        let mut input_h_buf = [0.0_f32; STACK_CUR_HIDDEN_MAX];
        let mut cos_full_buf = [0.0_f32; STACK_ROPE_HALF_MAX];
        let mut sin_full_buf = [0.0_f32; STACK_ROPE_HALF_MAX];
        let mut cos_swa_buf = [0.0_f32; STACK_ROPE_HALF_MAX];
        let mut sin_swa_buf = [0.0_f32; STACK_ROPE_HALF_MAX];
        let mut state = DoryDecodeState {
            cur: &mut cur_buf[..hidden_dim],
            input_h: &mut input_h_buf[..hidden_dim],
            cos_full: &mut cos_full_buf[..half_head_dim],
            sin_full: &mut sin_full_buf[..half_head_dim],
            cos_swa: &mut cos_swa_buf[..half_head_dim],
            sin_swa: &mut sin_swa_buf[..half_head_dim],
        };
        let mut arena = ScratchArena::Workspace(ws);
        op(&mut state, &mut arena)
    } else {
        let scope = ws.scope();
        let mut state = DoryDecodeState {
            cur: scope.alloc_f32(hidden_dim)?,
            input_h: scope.alloc_f32(hidden_dim)?,
            cos_full: scope.alloc_f32(half_head_dim)?,
            sin_full: scope.alloc_f32(half_head_dim)?,
            cos_swa: scope.alloc_f32(half_head_dim)?,
            sin_swa: scope.alloc_f32(half_head_dim)?,
        };
        let mut arena = ScratchArena::Scope(&scope);
        op(&mut state, &mut arena)
    }
}

struct DoryDecodeState<'a> {
    cur: &'a mut [f32],
    input_h: &'a mut [f32],
    cos_full: &'a mut [f32],
    sin_full: &'a mut [f32],
    cos_swa: &'a mut [f32],
    sin_swa: &'a mut [f32],
}

#[derive(Debug, Clone, Copy)]
struct DoryScratchLayout {
    total_bytes: usize,
}

fn align_scratch_slot_bytes(bytes: usize) -> Result<usize, K3Error> {
    if bytes == 0 {
        return Ok(0);
    }
    let rem = bytes % 128;
    if rem == 0 {
        Ok(bytes)
    } else {
        bytes
            .checked_add(128 - rem)
            .ok_or_else(|| K3Error::TensorBoundsError {
                tensor_name: "dory_decode_scratch".to_owned(),
                offset: 0,
                byte_len: bytes,
                buffer_len: usize::MAX,
                reason: "scratch slot alignment overflow".to_owned(),
            })
    }
}

fn scratch_f32_bytes(elems: usize) -> Result<usize, K3Error> {
    let raw = elems
        .checked_mul(size_of::<f32>())
        .ok_or_else(|| K3Error::TensorBoundsError {
            tensor_name: "dory_decode_scratch".to_owned(),
            offset: 0,
            byte_len: usize::MAX,
            buffer_len: 0,
            reason: "decode scratch byte size overflow".to_owned(),
        })?;
    align_scratch_slot_bytes(raw)
}

#[cfg_attr(
    not(feature = "with-kernels"),
    expect(
        clippy::unnecessary_wraps,
        reason = "with-kernels feature branch computes checked Q8 view scratch alignment"
    )
)]
fn scratch_act_view_bytes(cols: usize) -> Result<usize, K3Error> {
    #[cfg(feature = "with-kernels")]
    {
        align_scratch_slot_bytes(QuantizedActQ8View::scratch_bytes_for_row(cols))
    }
    #[cfg(not(feature = "with-kernels"))]
    {
        let _ = cols;
        Ok(0)
    }
}

fn dory_decode_scratch_overflow(reason: &str) -> K3Error {
    K3Error::TensorBoundsError {
        tensor_name: "dory_decode_scratch".to_owned(),
        offset: 0,
        byte_len: usize::MAX,
        buffer_len: 0,
        reason: reason.to_owned(),
    }
}

fn sum_scratch_terms(terms: &[usize], overflow_reason: &str) -> Result<usize, K3Error> {
    terms
        .iter()
        .try_fold(0_usize, |acc, &x| acc.checked_add(x))
        .ok_or_else(|| dory_decode_scratch_overflow(overflow_reason))
}

fn dory_decode_scratch_layout(
    recipe: &DoryRecipe,
    scores_len: usize,
) -> Result<DoryScratchLayout, K3Error> {
    let hidden_dim = (recipe.hidden_dim as usize).max(2);
    let num_heads = (recipe.num_heads as usize).max(1);
    let num_kv_heads = (recipe.num_kv_heads as usize).max(1).min(num_heads);
    let head_dim = (recipe.head_dim as usize).max(2);
    let q_dim = num_heads
        .checked_mul(head_dim)
        .ok_or_else(|| K3Error::CapabilityMismatch {
            architecture: "dory".to_owned(),
            reason: "q_dim overflow in scratch calculation".to_owned(),
        })?;
    let kv_dim = num_kv_heads
        .checked_mul(head_dim)
        .ok_or_else(|| K3Error::CapabilityMismatch {
            architecture: "dory".to_owned(),
            reason: "kv_dim overflow in scratch calculation".to_owned(),
        })?;
    let ffn_dim = (recipe.ffn_dim as usize).max(1);
    let half_head_dim = (head_dim / 2).max(1);
    let scores_len = scores_len.max(1);

    let attn_layer_bytes = sum_scratch_terms(
        &[
            scratch_f32_bytes(q_dim)?,
            scratch_f32_bytes(kv_dim)?,
            scratch_f32_bytes(kv_dim)?,
            scratch_f32_bytes(q_dim)?,
            scratch_f32_bytes(q_dim)?,
            scratch_f32_bytes(hidden_dim)?,
            scratch_f32_bytes(hidden_dim)?,
            scratch_f32_bytes(scores_len)?,
            scratch_act_view_bytes(hidden_dim)?,
            scratch_act_view_bytes(q_dim)?,
            align_scratch_slot_bytes(quant::m1_act_scratch_bytes(hidden_dim))?,
            align_scratch_slot_bytes(quant::m1_act_scratch_bytes(q_dim))?,
            scratch_f32_bytes(2 * q_dim + 2 * kv_dim)?,
        ],
        "attention decode scratch byte overflow",
    )?;
    let mlp_layer_bytes = sum_scratch_terms(
        &[
            scratch_f32_bytes(ffn_dim)?,
            scratch_f32_bytes(ffn_dim)?,
            scratch_f32_bytes(ffn_dim)?,
            scratch_f32_bytes(hidden_dim)?,
            scratch_f32_bytes(hidden_dim)?,
            scratch_act_view_bytes(hidden_dim)?,
            scratch_act_view_bytes(ffn_dim)?,
            align_scratch_slot_bytes(quant::m1_act_scratch_bytes(hidden_dim))?,
            align_scratch_slot_bytes(quant::m1_act_scratch_bytes(ffn_dim))?,
            scratch_f32_bytes(2 * ffn_dim)?,
        ],
        "mlp decode scratch byte overflow",
    )?;
    let lm_bytes = align_scratch_slot_bytes(quant::m1_act_scratch_bytes(hidden_dim))?;
    let per_layer_max = attn_layer_bytes.max(mlp_layer_bytes);

    let total_bytes = if hidden_dim <= STACK_CUR_HIDDEN_MAX && half_head_dim <= STACK_ROPE_HALF_MAX
    {
        per_layer_max.max(lm_bytes)
    } else {
        let persistent_bytes = scratch_f32_bytes(hidden_dim)?
            .checked_mul(2)
            .and_then(|v| v.checked_add(scratch_f32_bytes(half_head_dim).ok()?.checked_mul(4)?))
            .ok_or_else(|| dory_decode_scratch_overflow("persistent decode scratch overflow"))?;
        let n_virtual = (recipe.virtual_layer_count() as usize).max(1);
        let layered = per_layer_max
            .checked_mul(n_virtual)
            .ok_or_else(|| dory_decode_scratch_overflow("unbounded scope scratch overflow"))?;
        sum_scratch_terms(
            &[persistent_bytes, layered, lm_bytes],
            "decode scratch total capacity overflow",
        )?
    };

    Ok(DoryScratchLayout { total_bytes })
}

fn init_rope_cos_sin_from_inv_freq(
    recipe: &DoryRecipe,
    pos: usize,
    head_dim: usize,
    inv_freq: Option<&[f32]>,
    cos_out: &mut [f32],
    sin_out: &mut [f32],
    theta: f32,
) -> Result<(), K3Error> {
    let _ = recipe;
    let half = head_dim / 2;
    if half == 0
        || cos_out.len() != half
        || sin_out.len() != half
        || inv_freq.is_some_and(|t| t.len() != half)
    {
        return Err(K3Error::TensorBoundsError {
            tensor_name: "dory_rope_cos_sin".to_owned(),
            offset: 0,
            byte_len: cos_out.len(),
            buffer_len: half,
            reason: format!(
                "invalid Dory RoPE scratch table lengths: half={half}, inv_freq={:?}, cos={}, sin={}",
                inv_freq.map(<[f32]>::len),
                cos_out.len(),
                sin_out.len()
            ),
        });
    }
    #[cfg(feature = "with-kernels")]
    {
        compute_rope_cos_sin(pos, theta, 1.0, inv_freq, cos_out, sin_out)
    }
    #[cfg(not(feature = "with-kernels"))]
    {
        #[expect(
            clippy::cast_precision_loss,
            reason = "context position and dimension indices fit f32 cleanly"
        )]
        let pos_f = pos as f32;
        if let Some(freqs) = inv_freq {
            for (idx, &freq) in freqs.iter().enumerate() {
                let angle = pos_f * freq;
                let (s, c) = angle.sin_cos();
                sin_out[idx] = s;
                cos_out[idx] = c;
            }
        } else {
            #[expect(clippy::cast_precision_loss, reason = "head_dim fits f32")]
            let denom = head_dim as f32;
            for idx in 0..half {
                #[expect(clippy::cast_precision_loss, reason = "pair index fits f32")]
                let exp = (2 * idx) as f32 / denom;
                let angle = pos_f / theta.powf(exp);
                let (s, c) = angle.sin_cos();
                sin_out[idx] = s;
                cos_out[idx] = c;
            }
        }
        Ok(())
    }
}

fn apply_neox_rope_with_cos_sin(
    vec: &mut [f32],
    num_heads: usize,
    head_dim: usize,
    cos: &[f32],
    sin: &[f32],
) -> Result<(), K3Error> {
    let half = head_dim / 2;
    if half == 0 {
        return Ok(());
    }
    #[cfg(feature = "with-kernels")]
    {
        apply_rope_with_cos_sin(vec, num_heads, head_dim, head_dim, RopeType::NeoX, cos, sin)
    }
    #[cfg(not(feature = "with-kernels"))]
    {
        if cos.len() != half || sin.len() != half || vec.len() < num_heads * head_dim {
            return Err(K3Error::TensorBoundsError {
                tensor_name: "dory_rope".to_owned(),
                offset: 0,
                byte_len: vec.len(),
                buffer_len: num_heads * head_dim,
                reason: "Dory scalar RoPE cos/sin length mismatch".to_owned(),
            });
        }
        for h in 0..num_heads {
            let head = &mut vec[h * head_dim..(h + 1) * head_dim];
            for i in 0..half {
                let x0 = head[i];
                let x1 = head[i + half];
                let cos_a = cos[i];
                let sin_a = sin[i];
                head[i] = x0 * cos_a - x1 * sin_a;
                head[i + half] = x0 * sin_a + x1 * cos_a;
            }
        }
        Ok(())
    }
}

fn resolve_kv_slot_and_view<'a, 'b>(
    recipe: &DoryRecipe,
    physical_idx: u32,
    virtual_idx: u32,
    kv_view: Option<&'a mut KvCacheView<'b>>,
) -> Result<(usize, &'a mut KvCacheView<'b>), K3Error> {
    let kv_slot = recipe
        .virtual_to_attention_kv_slot(virtual_idx)?
        .ok_or_else(|| K3Error::CapabilityMismatch {
            architecture: "dory".to_owned(),
            reason: format!(
                "attention sub-layer virtual={virtual_idx} physical={physical_idx} has no KV slot"
            ),
        })?;
    let kv = kv_view.ok_or_else(|| K3Error::TensorBoundsError {
        tensor_name: "kv_cache".to_owned(),
        offset: 0,
        byte_len: 0,
        buffer_len: 0,
        reason: format!(
            "missing KvCacheView for attention sub-layer virtual={virtual_idx} slot={kv_slot}"
        ),
    })?;
    Ok((kv_slot, kv))
}

struct DoryPrefillScratch {
    act_batch: DoryBatchAct,
    #[cfg(feature = "with-kernels")]
    prequant: PreQuantizedInput,
    residual_row: Vec<f32>,
    sub_out: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    gate: Vec<f32>,
    attn_heads_out: Vec<f32>,
    scores_scratch: Vec<f32>,
    mlp_gate: Vec<f32>,
    mlp_up: Vec<f32>,
    hidden_ffn: Vec<f32>,
    cos_full: Vec<f32>,
    sin_full: Vec<f32>,
    cos_swa: Vec<f32>,
    sin_swa: Vec<f32>,
}

impl DoryPrefillScratch {
    fn new(m: usize, hidden_dim: usize) -> Self {
        Self {
            act_batch: DoryBatchAct::new(),
            #[cfg(feature = "with-kernels")]
            prequant: PreQuantizedInput::new(),
            residual_row: vec![0.0_f32; hidden_dim],
            sub_out: vec![0.0_f32; m * hidden_dim],
            q: Vec::new(),
            k: Vec::new(),
            v: Vec::new(),
            gate: Vec::new(),
            attn_heads_out: Vec::new(),
            scores_scratch: Vec::new(),
            mlp_gate: Vec::new(),
            mlp_up: Vec::new(),
            hidden_ffn: Vec::new(),
            cos_full: Vec::new(),
            sin_full: Vec::new(),
            cos_swa: Vec::new(),
            sin_swa: Vec::new(),
        }
    }

    fn ensure_attention(&mut self, m: usize, q_dim: usize, kv_dim: usize, end_pos: usize) {
        let mq = m * q_dim;
        let mkv = m * kv_dim;
        if self.q.len() != mq {
            self.q.resize(mq, 0.0);
        }
        if self.gate.len() != mq {
            self.gate.resize(mq, 0.0);
        }
        if self.attn_heads_out.len() == mq {
            self.attn_heads_out.fill(0.0);
        } else {
            self.attn_heads_out.resize(mq, 0.0);
        }
        if self.k.len() != mkv {
            self.k.resize(mkv, 0.0);
        }
        if self.v.len() != mkv {
            self.v.resize(mkv, 0.0);
        }
        if self.scores_scratch.len() < end_pos {
            self.scores_scratch.resize(end_pos, 0.0);
        }
    }

    fn ensure_mlp(&mut self, m: usize, ffn_dim: usize) {
        let mf = m * ffn_dim;
        if self.mlp_gate.len() != mf {
            self.mlp_gate.resize(mf, 0.0);
        }
        if self.mlp_up.len() != mf {
            self.mlp_up.resize(mf, 0.0);
        }
        if self.hidden_ffn.len() != mf {
            self.hidden_ffn.resize(mf, 0.0);
        }
    }
}

fn l2_normalize_rows_in_place(matrix: &mut [f32], row_width: usize, eps: f32) {
    if row_width == 0 {
        return;
    }
    #[cfg(all(not(miri), not(all(target_os = "macos", target_arch = "aarch64"))))]
    if matrix.len() >= row_width.saturating_mul(8) && rayon::current_num_threads() > 1 {
        matrix
            .par_chunks_exact_mut(row_width)
            .for_each(|row| l2_normalize_in_place(row, eps));
        return;
    }
    #[cfg(all(
        feature = "with-kernels",
        target_os = "macos",
        target_arch = "aarch64",
        not(miri)
    ))]
    if matrix.len() >= 32_768 && matrix.len() >= row_width.saturating_mul(8) {
        let m = matrix.len() / row_width;
        let ptr = matrix.as_mut_ptr() as usize;
        if jero_kernels_rvv::try_parallel_for_m5(m, |r| {
            // SAFETY: Each `r` owns a disjoint `[r * row_width..(r + 1) * row_width]` slice.
            let row = unsafe {
                core::slice::from_raw_parts_mut((ptr as *mut f32).add(r * row_width), row_width)
            };
            l2_normalize_in_place(row, eps);
        }) {
            return;
        }
    }
    for row in matrix.chunks_exact_mut(row_width) {
        l2_normalize_in_place(row, eps);
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct DoryWeightAnchor {
    tensor_count: usize,
    total_weight_bytes: usize,
    lead_ptr: usize,
    lead_byte_len: usize,
    lead_quant: Option<QuantType>,
    lead_fingerprint: u64,
}

impl DoryWeightAnchor {
    fn from_weights(weights: &dyn ModelWeights) -> Self {
        let mut anchor = Self {
            tensor_count: weights.tensor_count(),
            total_weight_bytes: weights.total_weight_bytes(),
            lead_ptr: 0,
            lead_byte_len: 0,
            lead_quant: None,
            lead_fingerprint: 0,
        };
        for name in [
            "token_embd.weight",
            "blk.0.attn_q.weight",
            "output_norm.weight",
        ] {
            if let Ok(v) = weights.tensor(name) {
                let raw = v.as_bytes();
                let mut h = 0xcbf2_9ce4_8422_2325_u64;
                let mix = |h: &mut u64, slice: &[u8]| {
                    for &b in slice {
                        *h ^= u64::from(b);
                        *h = h.wrapping_mul(0x0100_0000_01b3);
                    }
                };
                let head = raw.len().min(64);
                mix(&mut h, &raw[..head]);
                if raw.len() > 128 {
                    let mid = raw.len() / 2;
                    mix(&mut h, &raw[mid - 32..mid + 32]);
                }
                if raw.len() > 64 {
                    mix(&mut h, &raw[raw.len() - 64..]);
                }
                anchor.lead_ptr = raw.as_ptr().addr();
                anchor.lead_byte_len = raw.len();
                anchor.lead_quant = Some(v.quant());
                anchor.lead_fingerprint = h;
                break;
            }
        }
        anchor
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct DoryRecipeCacheKey {
    hidden_dim: u32,
    ffn_dim: u32,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    n_input_layers: u32,
    n_recurrent_layers: u32,
    n_output_layers: u32,
    n_loops: u32,
    layer_pattern: String,
    rope_profile: String,
    rope_theta_full_bits: u32,
    rope_theta_swa_bits: u32,
    init_std_bits: u32,
    alpha_init_bits: u32,
    gate_init_bits: u32,
    vocab_size: usize,
}

impl DoryRecipeCacheKey {
    fn from_recipe(r: &DoryRecipe) -> Self {
        Self {
            hidden_dim: r.hidden_dim,
            ffn_dim: r.ffn_dim,
            num_heads: r.num_heads,
            num_kv_heads: r.num_kv_heads,
            head_dim: r.head_dim,
            n_input_layers: r.n_input_layers,
            n_recurrent_layers: r.n_recurrent_layers,
            n_output_layers: r.n_output_layers,
            n_loops: r.n_loops,
            layer_pattern: r.layer_pattern.as_ref().to_owned(),
            rope_profile: r.rope_profile.as_ref().to_owned(),
            rope_theta_full_bits: r.rope_theta_full.to_bits(),
            rope_theta_swa_bits: r.rope_theta_swa.to_bits(),
            init_std_bits: r.init_std.to_bits(),
            alpha_init_bits: r.alpha_init.to_bits(),
            gate_init_bits: r.gate_init.to_bits(),
            vocab_size: r.vocab_size,
        }
    }
}

struct GlobalDoryCacheEntry {
    anchor: DoryWeightAnchor,
    recipe_key: DoryRecipeCacheKey,
    cache: Arc<DoryPhysicalCache>,
}

static GLOBAL_DORY_CACHE: Mutex<Option<GlobalDoryCacheEntry>> = Mutex::new(None);

fn get_or_build_global_dory_cache(
    recipe: &DoryRecipe,
    weights: &dyn ModelWeights,
) -> Result<Arc<DoryPhysicalCache>, K3Error> {
    let anchor = DoryWeightAnchor::from_weights(weights);
    let recipe_key = DoryRecipeCacheKey::from_recipe(recipe);
    {
        let guard = GLOBAL_DORY_CACHE
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(entry) = guard.as_ref()
            && entry.anchor == anchor
            && entry.recipe_key == recipe_key
        {
            return Ok(Arc::clone(&entry.cache));
        }
    }
    let built = Arc::new(DoryPhysicalCache::build(recipe, weights)?);
    let mut guard = GLOBAL_DORY_CACHE
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    *guard = Some(GlobalDoryCacheEntry {
        anchor,
        recipe_key,
        cache: Arc::clone(&built),
    });
    Ok(built)
}

enum ResolvedCache<'a> {
    Borrowed(&'a DoryPhysicalCache),
    Shared(Arc<DoryPhysicalCache>),
}

impl ResolvedCache<'_> {
    fn as_ref(&self) -> &DoryPhysicalCache {
        match self {
            Self::Borrowed(cache) => cache,
            Self::Shared(cache) => cache.as_ref(),
        }
    }
}

/// Applies parameter-free hyperspherical L2 normalization (`x / sqrt(sum(x_i^2) + eps)`) in place.
pub fn l2_normalize_in_place(values: &mut [f32], eps: f32) {
    #[cfg(feature = "with-kernels")]
    if !values.is_empty() && eps >= 0.0 {
        l2_norm_f32_in_place(values, eps);
        return;
    }
    let sum_sq: f32 = values.iter().map(|&v| v * v).sum();
    let denom = (sum_sq + eps).sqrt();
    if denom > 0.0 {
        let inv_norm = 1.0_f32 / denom;
        for v in values.iter_mut() {
            *v *= inv_norm;
        }
    }
}

/// Applies the hyperspherical nGPT eigen-rate residual update `cur = L2Norm(cur + |alpha| * (sub_out - cur))`.
///
/// # Errors
/// Returns [`K3Error::TensorBoundsError`] if slice lengths do not match.
pub fn apply_ngpt_residual_update(
    cur: &mut [f32],
    sub_out: &[f32],
    alpha: &[f32],
) -> Result<(), K3Error> {
    let mut residual_scratch = vec![0.0_f32; cur.len()];
    apply_ngpt_residual_update_with_scratch_scaled(
        cur,
        sub_out,
        alpha,
        1.0_f32,
        &mut residual_scratch,
    )
}

fn apply_ngpt_residual_update_with_scratch_scaled(
    cur: &mut [f32],
    sub_out: &[f32],
    alpha: &[f32],
    alpha_scale: f32,
    residual_scratch: &mut [f32],
) -> Result<(), K3Error> {
    if cur.len() != sub_out.len() || cur.len() != alpha.len() || cur.len() != residual_scratch.len()
    {
        return Err(K3Error::TensorBoundsError {
            tensor_name: "ngpt_residual".to_owned(),
            offset: 0,
            byte_len: cur.len(),
            buffer_len: sub_out.len(),
            reason: "mismatched slice lengths in apply_ngpt_residual_update".to_owned(),
        });
    }
    #[cfg(feature = "with-kernels")]
    {
        residual_scratch.copy_from_slice(cur);
        cur.copy_from_slice(sub_out);
        ngpt_residual_lerp_in_place(residual_scratch, cur, alpha, alpha_scale, DORY_L2_EPS)
    }
    #[cfg(not(feature = "with-kernels"))]
    {
        residual_scratch.copy_from_slice(cur);
        cur.copy_from_slice(sub_out);
        l2_normalize_in_place(residual_scratch, DORY_L2_EPS);
        l2_normalize_in_place(cur, DORY_L2_EPS);
        for ((a, &r), &al) in cur
            .iter_mut()
            .zip(residual_scratch.iter())
            .zip(alpha.iter())
        {
            let eff_alpha = (al * alpha_scale).abs().clamp(0.0, 1.0);
            *a = r + eff_alpha * (*a - r);
        }
        l2_normalize_in_place(cur, DORY_L2_EPS);
        Ok(())
    }
}

fn apply_ngpt_residual_update_batch(
    cur: &mut [f32],
    sub_out: &[f32],
    alpha: &[f32],
    alpha_scale: f32,
    residual_scratch: &mut [f32],
    m: usize,
) -> Result<(), K3Error> {
    let width = alpha.len();
    let expected = m.saturating_mul(width);
    if width == 0
        || cur.len() != expected
        || sub_out.len() != expected
        || residual_scratch.len() != width
    {
        return Err(K3Error::TensorBoundsError {
            tensor_name: "ngpt_residual_batch".to_owned(),
            offset: 0,
            byte_len: cur.len(),
            buffer_len: sub_out.len(),
            reason: format!(
                "batched nGPT residual dimension mismatch (m={m}, width={width}, cur={}, sub_out={})",
                cur.len(),
                sub_out.len()
            ),
        });
    }
    let run_row =
        |cur_row: &mut [f32], sub_row: &[f32], scratch: &mut [f32]| -> Result<(), K3Error> {
            apply_ngpt_residual_update_with_scratch_scaled(
                cur_row,
                sub_row,
                alpha,
                alpha_scale,
                scratch,
            )
        };
    #[cfg(all(
        feature = "with-kernels",
        target_os = "macos",
        target_arch = "aarch64",
        not(miri)
    ))]
    if m >= 16 && expected >= 32_768 {
        let cur_addr = cur.as_mut_ptr() as usize;
        let has_err = core::sync::atomic::AtomicBool::new(false);
        let par_ok = jero_kernels_rvv::try_parallel_for_m5(m, |row_m| {
            if has_err.load(core::sync::atomic::Ordering::Relaxed) {
                return;
            }
            let base = row_m * width;
            // SAFETY: Disjoint `[base..base + width]` per row.
            let cur_row =
                unsafe { core::slice::from_raw_parts_mut((cur_addr as *mut f32).add(base), width) };
            let sub_row = &sub_out[base..base + width];
            let res = if width <= 4096 {
                let mut stack_buf = [0.0_f32; 4096];
                run_row(cur_row, sub_row, &mut stack_buf[..width])
            } else {
                let mut heap_buf = vec![0.0_f32; width];
                run_row(cur_row, sub_row, &mut heap_buf)
            };
            if res.is_err() {
                has_err.store(true, core::sync::atomic::Ordering::Relaxed);
            }
        });
        if par_ok && !has_err.load(core::sync::atomic::Ordering::Relaxed) {
            return Ok(());
        }
        if par_ok {
            return Err(K3Error::TensorBoundsError {
                tensor_name: "ngpt_residual_batch".to_owned(),
                offset: 0,
                byte_len: cur.len(),
                buffer_len: sub_out.len(),
                reason: "parallel nGPT residual update failed".to_owned(),
            });
        }
    }
    for (cur_row, sub_row) in cur.chunks_exact_mut(width).zip(sub_out.chunks_exact(width)) {
        run_row(cur_row, sub_row, residual_scratch)?;
    }
    Ok(())
}

/// Executes a disaggregated Dory nGPT attention sub-layer (`'S'` sliding-window or `'*'`/`'g'` full-context):
/// - Q/K/V + `attn_gate` linear projections,
/// - Dual-theta `NeoX` `RoPE` (`theta_1 = 10M` for `'*'`/`'g'`, `theta_2 = 10K` for `'S'`),
/// - Per-head L2 normalization of Q and K with `sqk = (attn_qk_scale * sqrt(head_dim) / init_std)^2`,
/// - Compact `KvCacheView` causal GQA attention (with `sliding_window` on `'S'`),
/// - Sigmoid attention gating `sigmoid(gate * (attn_gate_scale * sqrt(gate_init) / init_std)^2)`,
/// - L2 normalization and `attn_output` projection.
///
/// # Errors
/// Returns [`K3Error`] if tensor shapes, KV cache bounds, or quantization formats are invalid.
#[expect(
    clippy::too_many_arguments,
    reason = "complete nGPT attention sub-layer operator with dual-theta NeoX RoPE, sqk, SWA, and sigmoid gate"
)]
pub fn run_dory_attention_sublayer(
    recipe: &DoryRecipe,
    cur: &[f32],
    pos: usize,
    kind: DorySubLayerKind,
    physical_idx: u32,
    cache_layer: usize,
    kv_cache: &mut [f32],
    weights: &dyn ModelWeights,
) -> Result<Vec<f32>, K3Error> {
    let num_kv_slots = recipe.attention_kv_layer_count()?;
    if num_kv_slots == 0 || cache_layer >= num_kv_slots {
        return Err(K3Error::TensorBoundsError {
            tensor_name: format!("kv_cache.layer.{cache_layer}"),
            offset: 0,
            byte_len: 0,
            buffer_len: size_of_val(kv_cache),
            reason: format!(
                "attention KV slot {cache_layer} out of bounds for compact attention slot count {num_kv_slots}"
            ),
        });
    }
    let num_kv_heads = (recipe.num_kv_heads as usize).max(1);
    let head_dim = (recipe.head_dim as usize).max(2);
    let kv_dim = num_kv_heads.saturating_mul(head_dim);
    let slot_elems = num_kv_slots.saturating_mul(2).saturating_mul(kv_dim);
    let seq_capacity = kv_cache.len().checked_div(slot_elems).unwrap_or(0);
    if seq_capacity == 0 {
        return Err(K3Error::TensorBoundsError {
            tensor_name: "kv_cache".to_owned(),
            offset: 0,
            byte_len: slot_elems
                .saturating_mul(pos + 1)
                .saturating_mul(size_of::<f32>()),
            buffer_len: size_of_val(kv_cache),
            reason: format!(
                "kv_cache length {} smaller than single-token compact attention requirement {slot_elems}",
                kv_cache.len()
            ),
        });
    }
    let geom = recipe.kv_geometry(seq_capacity)?;
    let mut kv_view = KvCacheView::new(kv_cache, geom)?;
    let sublayer =
        DoryPhysicalSubLayer::extract_attention_with_kind(recipe, physical_idx, kind, weights)?;
    run_dory_attention_cached_with_kv_view(recipe, cur, pos, cache_layer, &mut kv_view, &sublayer)
}

fn run_dory_attention_cached_with_kv_view(
    recipe: &DoryRecipe,
    cur: &[f32],
    pos: usize,
    kv_slot: usize,
    kv_view: &mut KvCacheView<'_>,
    sublayer: &DoryPhysicalSubLayer,
) -> Result<Vec<f32>, K3Error> {
    let hidden_dim = (recipe.hidden_dim as usize).max(2);
    if cur.len() != hidden_dim {
        return Err(K3Error::TensorBoundsError {
            tensor_name: "cur".to_owned(),
            offset: 0,
            byte_len: size_of_val(cur),
            buffer_len: hidden_dim,
            reason: format!(
                "Dory attention input len {} does not match hidden_dim {hidden_dim}",
                cur.len()
            ),
        });
    }
    let req = recipe.decode_scratch_bytes(pos + 1)?;
    let mut ws = ScratchWorkspace::new(req)?;
    let scope = ws.scope();
    let head_dim = (recipe.head_dim as usize).max(2);
    let half = (head_dim / 2).max(1);
    let mut cos_full = vec![0.0_f32; half];
    let mut sin_full = vec![0.0_f32; half];
    let mut cos_swa = vec![0.0_f32; half];
    let mut sin_swa = vec![0.0_f32; half];
    init_rope_cos_sin_from_inv_freq(
        recipe,
        pos,
        head_dim,
        None,
        &mut cos_full,
        &mut sin_full,
        recipe.rope_theta_full,
    )?;
    init_rope_cos_sin_from_inv_freq(
        recipe,
        pos,
        head_dim,
        None,
        &mut cos_swa,
        &mut sin_swa,
        recipe.rope_theta_swa,
    )?;
    let mut cur_copy = cur.to_vec();
    let mut dummy_inp = [];
    let state = DoryDecodeState {
        cur: &mut cur_copy,
        input_h: &mut dummy_inp,
        cos_full: &mut cos_full,
        sin_full: &mut sin_full,
        cos_swa: &mut cos_swa,
        sin_swa: &mut sin_swa,
    };
    let sub_out = scope.alloc_f32(hidden_dim)?;
    let workers = quant::effective_worker_count(recipe.worker_partitions);
    run_dory_attention_in_scope(
        recipe, pos, kv_slot, kv_view, sublayer, &state, &scope, sub_out, workers,
    )?;
    Ok(sub_out.to_vec())
}

#[cfg(feature = "with-kernels")]
fn project_siblings_m1(
    input: &[f32],
    targets: &mut [(&mut [f32], &DoryCachedWeight)],
    scope: &ScratchScope<'_>,
    workers: usize,
) -> Result<(), K3Error> {
    let has_repacked = targets.iter().any(|(_, w)| !w.is_raw_iq());
    let needs_q8_0 = targets
        .iter()
        .any(|(_, w)| w.is_raw_iq() && quant::uses_q8_0_activation(w.quant()));
    let needs_q8_k = targets
        .iter()
        .any(|(_, w)| w.is_raw_iq() && quant::uses_q8_k_activation(w.quant()));
    let act_view = if has_repacked {
        Some(QuantizedActQ8View::quantize_row_in_scope(input, scope)?)
    } else {
        None
    };
    let act_q8_0 = if needs_q8_0 {
        let act_raw = scope.alloc_u8(quant::m1_act_scratch_bytes(input.len()))?;
        Some(quant::prepare_m1_activation(
            input,
            QuantType::Q8_0,
            act_raw,
        )?)
    } else {
        None
    };
    let act_q8_k = if needs_q8_k {
        let act_raw = scope.alloc_u8(quant::m1_act_scratch_bytes(input.len()))?;
        Some(quant::prepare_m1_activation(
            input,
            QuantType::IQ4_XS,
            act_raw,
        )?)
    } else {
        None
    };
    for (dst, w) in targets.iter_mut() {
        if !w.is_raw_iq()
            && let Some(ref view) = act_view
        {
            w.project_m1_repacked(dst, view, workers)?;
        } else if quant::uses_q8_0_activation(w.quant())
            && let Some(ref act) = act_q8_0
        {
            w.project_m1_raw_with_input(dst, act, workers)?;
        } else if quant::uses_q8_k_activation(w.quant())
            && let Some(ref act) = act_q8_k
        {
            w.project_m1_raw_with_input(dst, act, workers)?;
        } else {
            project_cached_m1_row(w, dst, input, None, scope, workers)?;
        }
    }
    Ok(())
}

#[cfg(feature = "with-kernels")]
fn project_cached_m1_row(
    weight: &DoryCachedWeight,
    output: &mut [f32],
    input: &[f32],
    act_view: Option<&QuantizedActQ8View<'_>>,
    scope: &ScratchScope<'_>,
    workers: usize,
) -> Result<(), K3Error> {
    if !weight.is_raw_iq()
        && let Some(view) = act_view
    {
        return weight.project_m1_repacked(output, view, workers);
    }
    let act_bytes = quant::m1_act_scratch_bytes(input.len());
    let act_raw = if act_bytes > 0 {
        scope.alloc_u8(act_bytes)?
    } else {
        &mut []
    };
    let act = quant::prepare_m1_activation(input, weight.quant(), act_raw)?;
    weight.project_m1_raw_with_input(output, &act, workers)
}

struct DoryProjectedQkv<'a> {
    q: &'a mut [f32],
    k: &'a mut [f32],
    v: &'a mut [f32],
    gate: &'a mut [f32],
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "zero-alloc attention QKV projection, dual-theta RoPE, and QK L2 norm helper"
)]
fn project_and_norm_attention_qkv(
    recipe: &DoryRecipe,
    sublayer: &DoryPhysicalSubLayer,
    state: &DoryDecodeState<'_>,
    scope: &ScratchScope<'_>,
    projected: &mut DoryProjectedQkv<'_>,
    sqrt_head_dim: f32,
    init_std: f32,
    workers: usize,
) -> Result<(), K3Error> {
    let DoryPhysicalSubLayer::Attention {
        physical_idx,
        kind,
        wq,
        wk,
        wv,
        wgate,
        #[cfg(feature = "with-kernels")]
        fused_qkvg,
        #[cfg(feature = "with-kernels")]
        fused_qkg,
        sqk,
        attn_gate,
        ..
    } = sublayer
    else {
        return Err(K3Error::CapabilityMismatch {
            architecture: "dory".to_owned(),
            reason: format!(
                "expected Attention physical sublayer at {}, found Mlp",
                sublayer.physical_idx()
            ),
        });
    };

    let num_heads = (recipe.num_heads as usize).max(1);
    let num_kv_heads = (recipe.num_kv_heads as usize).max(1).min(num_heads);
    let head_dim = (recipe.head_dim as usize).max(2);
    let q_dim = num_heads * head_dim;
    #[cfg(feature = "with-kernels")]
    let kv_dim = num_kv_heads * head_dim;
    validate_attention_scales(*physical_idx, sqk.len(), attn_gate.len(), q_dim)?;

    // Quantize `cur` once per required activation format across Wq, Wk, Wv, and Wgate.
    #[cfg(feature = "with-kernels")]
    {
        if let Some(fused) = fused_qkvg {
            let total_rows = 2 * q_dim + 2 * kv_dim;
            let buf = scope.alloc_f32(total_rows)?;
            project_cached_m1_row(fused, buf, state.cur, None, scope, workers)?;
            projected.q.copy_from_slice(&buf[..q_dim]);
            projected.k.copy_from_slice(&buf[q_dim..q_dim + kv_dim]);
            projected
                .v
                .copy_from_slice(&buf[q_dim + kv_dim..q_dim + 2 * kv_dim]);
            projected
                .gate
                .copy_from_slice(&buf[q_dim + 2 * kv_dim..total_rows]);
        } else if let Some(fused) = fused_qkg {
            #[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
            let (grouped_ok, v_done) = {
                let raw_mat = fused.as_raw_matrix();
                let quant = raw_mat.quant;
                let blk_elems = quant.block_elements();
                let blk_bytes = quant.block_bytes();
                let hidden = state.cur.len();
                if matches!(quant, QuantType::Q4_K_M | QuantType::Q5_K | QuantType::Q6_K)
                    && blk_elems > 0
                    && hidden % blk_elems == 0
                {
                    let row_bytes = (hidden / blk_elems) * blk_bytes;
                    let raw = raw_mat.raw;
                    let q_bytes = &raw[..q_dim * row_bytes];
                    let k_off = q_dim * row_bytes;
                    let k_bytes = &raw[k_off..k_off + kv_dim * row_bytes];
                    let g_off = k_off + kv_dim * row_bytes;
                    let g_bytes = &raw[g_off..g_off + q_dim * row_bytes];
                    let q8_k = jero_kernels_rvv::quantize_row_q8_k_in_scope(state.cur, scope)?;
                    let wv_raw_opt = if wv.is_raw_iq() {
                        let wvm = wv.as_raw_matrix();
                        if matches!(
                            wvm.quant,
                            QuantType::Q4_K_M | QuantType::Q5_K | QuantType::Q6_K
                        ) && wvm.quant.block_elements() > 0
                            && hidden % wvm.quant.block_elements() == 0
                        {
                            Some((wvm.raw, wvm.quant))
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    if let Some((v_bytes, v_quant)) = wv_raw_opt {
                        let mut specs = [
                            (&mut *projected.q, q_bytes, q_dim, quant),
                            (&mut *projected.k, k_bytes, kv_dim, quant),
                            (&mut *projected.gate, g_bytes, q_dim, quant),
                            (&mut *projected.v, v_bytes, kv_dim, v_quant),
                        ];
                        jero_kernels_rvv::gemv_prequant_group_q8k(&mut specs, q8_k)?;
                        (true, true)
                    } else {
                        let mut specs = [
                            (&mut *projected.q, q_bytes, q_dim, quant),
                            (&mut *projected.k, k_bytes, kv_dim, quant),
                            (&mut *projected.gate, g_bytes, q_dim, quant),
                        ];
                        jero_kernels_rvv::gemv_prequant_group_q8k(&mut specs, q8_k)?;
                        (true, false)
                    }
                } else {
                    (false, false)
                }
            };
            #[cfg(not(all(target_os = "macos", target_arch = "aarch64", not(miri))))]
            let (grouped_ok, v_done) = (false, false);
            if !grouped_ok {
                let total_rows = 2 * q_dim + kv_dim;
                let buf = scope.alloc_f32(total_rows)?;
                project_cached_m1_row(fused, buf, state.cur, None, scope, workers)?;
                projected.q.copy_from_slice(&buf[..q_dim]);
                projected.k.copy_from_slice(&buf[q_dim..q_dim + kv_dim]);
                projected
                    .gate
                    .copy_from_slice(&buf[q_dim + kv_dim..total_rows]);
            }
            if !v_done {
                project_cached_m1_row(wv, projected.v, state.cur, None, scope, workers)?;
            }
        } else {
            project_siblings_m1(
                state.cur,
                &mut [
                    (&mut *projected.q, wq),
                    (&mut *projected.k, wk),
                    (&mut *projected.v, wv),
                    (&mut *projected.gate, wgate),
                ],
                scope,
                workers,
            )?;
        }
    }
    #[cfg(not(feature = "with-kernels"))]
    {
        let _ = scope;
        let act = quant::M1Activation::f32_only(state.cur);
        wq.project_m1_prequantized(projected.q, &act, workers)?;
        wk.project_m1_prequantized(projected.k, &act, workers)?;
        wv.project_m1_prequantized(projected.v, &act, workers)?;
        wgate.project_m1_prequantized(projected.gate, &act, workers)?;
    }

    // Dual-theta NeoX RoPE from precomputed token cos/sin tables (`FullAttention` -> global, `SWA` -> local, or `dory.rope.profile`)
    let (cos, sin) = if recipe.sublayer_uses_swa_rope(*physical_idx, *kind) {
        (&*state.cos_swa, &*state.sin_swa)
    } else {
        (&*state.cos_full, &*state.sin_full)
    };
    apply_neox_rope_with_cos_sin(projected.q, num_heads, head_dim, cos, sin)?;
    apply_neox_rope_with_cos_sin(projected.k, num_kv_heads, head_dim, cos, sin)?;

    apply_qk_head_norm_and_sqk(
        projected.q,
        projected.k,
        sqk.as_slice(),
        num_heads,
        num_kv_heads,
        head_dim,
        sqrt_head_dim,
        init_std,
    );
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "writes K/V into KV view and computes causal SWA/Full GQA window using scratch"
)]
fn attend_kv_window_in_scope(
    recipe: &DoryRecipe,
    pos: usize,
    kv_slot: usize,
    kind: DorySubLayerKind,
    kv_view: &mut KvCacheView<'_>,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    attn_heads_out: &mut [f32],
    scores_scratch: &mut [f32],
    attn_scale: f32,
) -> Result<(), K3Error> {
    let num_heads = (recipe.num_heads as usize).max(1);
    let num_kv_heads = (recipe.num_kv_heads as usize).max(1).min(num_heads);
    let head_dim = (recipe.head_dim as usize).max(2);
    let kv_dim = num_kv_heads * head_dim;

    {
        let (key_dst, val_dst) = kv_view.write_pos_range(kv_slot, pos)?;
        key_dst.copy_from_slice(k);
        val_dst.copy_from_slice(v);
    }

    let (k_plane, v_plane) = kv_view.layer_kv(kv_slot)?;
    let valid_end = pos + 1;
    let sliding_window = (kind == DorySubLayerKind::SlidingAttention)
        .then(|| (recipe.sliding_window as usize).max(1));
    let window_start = sliding_window.map_or(0, |swa| valid_end.saturating_sub(swa));
    let win_len = valid_end - window_start;

    #[cfg(feature = "with-kernels")]
    {
        gqa_causal_attention_with_scratch_f32(
            attn_heads_out,
            q,
            &k_plane[window_start * kv_dim..valid_end * kv_dim],
            &v_plane[window_start * kv_dim..valid_end * kv_dim],
            num_heads,
            num_kv_heads,
            head_dim,
            win_len,
            attn_scale,
            &mut scores_scratch[..win_len],
        )?;
    }
    #[cfg(not(feature = "with-kernels"))]
    {
        let kv_group_size = (num_heads / num_kv_heads).max(1);
        let _ = win_len;
        accumulate_causal_gqa_row(
            attn_heads_out,
            q,
            k_plane,
            v_plane,
            pos,
            num_heads,
            kv_group_size,
            head_dim,
            kv_dim,
            sliding_window,
            attn_scale,
            scores_scratch,
        );
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "zero-alloc attention passes scope arena and persistent RoPE tables"
)]
fn run_dory_attention_in_scope(
    recipe: &DoryRecipe,
    pos: usize,
    kv_slot: usize,
    kv_view: &mut KvCacheView<'_>,
    sublayer: &DoryPhysicalSubLayer,
    state: &DoryDecodeState<'_>,
    scope: &ScratchScope<'_>,
    sub_out: &mut [f32],
    workers: usize,
) -> Result<(), K3Error> {
    let DoryPhysicalSubLayer::Attention {
        kind,
        wo,
        attn_gate,
        ..
    } = sublayer
    else {
        return Err(K3Error::CapabilityMismatch {
            architecture: "dory".to_owned(),
            reason: format!(
                "expected Attention physical sublayer at {}, found Mlp",
                sublayer.physical_idx()
            ),
        });
    };

    let num_heads = (recipe.num_heads as usize).max(1);
    let num_kv_heads = (recipe.num_kv_heads as usize).max(1).min(num_heads);
    let head_dim = (recipe.head_dim as usize).max(2);
    let q_dim = num_heads * head_dim;
    let kv_dim = num_kv_heads * head_dim;
    #[expect(clippy::cast_precision_loss, reason = "head_dim fits cleanly in f32")]
    let sqrt_head_dim = (head_dim as f32).sqrt();
    let init_std = recipe.init_std.max(1e-6);

    let mut projected = DoryProjectedQkv {
        q: scope.alloc_f32(q_dim)?,
        k: scope.alloc_f32(kv_dim)?,
        v: scope.alloc_f32(kv_dim)?,
        gate: scope.alloc_f32(q_dim)?,
    };
    let attn_heads_out = scope.alloc_f32(q_dim)?;
    let scores_scratch = scope.alloc_f32((pos + 1).max(1))?;

    project_and_norm_attention_qkv(
        recipe,
        sublayer,
        state,
        scope,
        &mut projected,
        sqrt_head_dim,
        init_std,
        workers,
    )?;

    attend_kv_window_in_scope(
        recipe,
        pos,
        kv_slot,
        *kind,
        kv_view,
        projected.q,
        projected.k,
        projected.v,
        attn_heads_out,
        scores_scratch,
        1.0_f32 / sqrt_head_dim,
    )?;

    apply_attention_sigmoid_gate_and_norm(
        attn_heads_out,
        projected.gate,
        attn_gate.as_slice(),
        1,
        q_dim,
        recipe.gate_init,
        init_std,
    );

    #[cfg(feature = "with-kernels")]
    {
        if wo.is_raw_iq() {
            project_cached_m1_row(wo, sub_out, attn_heads_out, None, scope, workers)?;
        } else {
            let act_wo = QuantizedActQ8View::quantize_row_in_scope(attn_heads_out, scope)?;
            wo.project_m1_repacked(sub_out, &act_wo, workers)?;
        }
    }
    #[cfg(not(feature = "with-kernels"))]
    {
        let act_wo = quant::M1Activation::f32_only(attn_heads_out);
        wo.project_m1_prequantized(sub_out, &act_wo, workers)?;
    }
    l2_normalize_in_place(sub_out, DORY_L2_EPS);
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "complete batched nGPT attention sub-layer over RepackedWeight, QuantizedActQ8, and gqa_causal_attention_prefill_f32"
)]
#[expect(
    clippy::cast_precision_loss,
    reason = "head dimensions fit cleanly in f32"
)]
fn run_dory_attention_batched_cached(
    recipe: &DoryRecipe,
    cur: &[f32],
    m: usize,
    start_pos: usize,
    kv_slot: usize,
    kv_view: &mut KvCacheView<'_>,
    sublayer: &DoryPhysicalSubLayer,
    scratch: &mut DoryPrefillScratch,
) -> Result<(), K3Error> {
    let DoryPhysicalSubLayer::Attention {
        physical_idx,
        kind,
        wq,
        wk,
        wv,
        wgate,
        #[cfg(feature = "with-kernels")]
        fused_qkvg,
        #[cfg(feature = "with-kernels")]
        fused_qkg,
        wo,
        sqk,
        attn_gate,
        ..
    } = sublayer
    else {
        return Err(K3Error::CapabilityMismatch {
            architecture: "dory".to_owned(),
            reason: format!(
                "expected Attention physical sublayer at {}, found Mlp",
                sublayer.physical_idx()
            ),
        });
    };

    let hidden_dim = (recipe.hidden_dim as usize).max(2);
    let num_heads = (recipe.num_heads as usize).max(1);
    let num_kv_heads = (recipe.num_kv_heads as usize).max(1).min(num_heads);
    let head_dim = (recipe.head_dim as usize).max(2);
    let q_dim = num_heads * head_dim;
    let kv_dim = num_kv_heads * head_dim;
    let end_pos = start_pos + m;

    validate_batched_input_len(cur, m, hidden_dim, *physical_idx, "attn_input")?;
    validate_attention_scales(*physical_idx, sqk.len(), attn_gate.len(), q_dim)?;

    scratch.ensure_attention(m, q_dim, kv_dim, end_pos);

    // Copy [M, hidden_dim] activations and pack 8x16 Q8 tiles only if any projection uses repacked storage.
    #[cfg(feature = "with-kernels")]
    let needs_attn_tiles =
        !wq.is_raw_iq() || !wk.is_raw_iq() || !wv.is_raw_iq() || !wgate.is_raw_iq();
    #[cfg(feature = "with-kernels")]
    if needs_attn_tiles {
        scratch
            .act_batch
            .prepare_into_with_quant(cur, m, hidden_dim, true)?;
    }
    #[cfg(not(feature = "with-kernels"))]
    scratch
        .act_batch
        .prepare_into_with_quant(cur, m, hidden_dim, false)?;
    #[cfg(feature = "with-kernels")]
    {
        scratch.prequant.begin_batch(m, hidden_dim);
        let run_proj = |mat: &DoryCachedWeight,
                        out: &mut [f32],
                        act_batch: &DoryBatchAct,
                        pq: &mut PreQuantizedInput| {
            if needs_attn_tiles {
                mat.project_batch_with_prequant(out, act_batch, pq)
            } else {
                mat.project_batch_raw_slice(out, cur, m, pq)
            }
        };
        if let Some(fused) = fused_qkvg {
            let total_cols = 2 * q_dim + 2 * kv_dim;
            let total_elems = m * total_cols;
            thread_local! {
                static TL_DORY_QKVG_BATCH: std::cell::RefCell<Vec<f32>> =
                    const { std::cell::RefCell::new(Vec::new()) };
            }
            let copy_split = |buf: &[f32], scratch: &mut DoryPrefillScratch| {
                #[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
                if m >= 16 && total_elems >= 65_536 {
                    let qa = scratch.q.as_mut_ptr() as usize;
                    let ka = scratch.k.as_mut_ptr() as usize;
                    let va = scratch.v.as_mut_ptr() as usize;
                    let ga = scratch.gate.as_mut_ptr() as usize;
                    if jero_kernels_rvv::try_parallel_for_m5(m, |tok| {
                        let row = &buf[tok * total_cols..(tok + 1) * total_cols];
                        // SAFETY: Disjoint token slices across `tok` workers.
                        unsafe {
                            core::ptr::copy_nonoverlapping(
                                row.as_ptr(),
                                (qa as *mut f32).add(tok * q_dim),
                                q_dim,
                            );
                            core::ptr::copy_nonoverlapping(
                                row.as_ptr().add(q_dim),
                                (ka as *mut f32).add(tok * kv_dim),
                                kv_dim,
                            );
                            core::ptr::copy_nonoverlapping(
                                row.as_ptr().add(q_dim + kv_dim),
                                (va as *mut f32).add(tok * kv_dim),
                                kv_dim,
                            );
                            core::ptr::copy_nonoverlapping(
                                row.as_ptr().add(q_dim + 2 * kv_dim),
                                (ga as *mut f32).add(tok * q_dim),
                                q_dim,
                            );
                        }
                    }) {
                        return;
                    }
                }
                for tok in 0..m {
                    let row = &buf[tok * total_cols..(tok + 1) * total_cols];
                    scratch.q[tok * q_dim..(tok + 1) * q_dim].copy_from_slice(&row[..q_dim]);
                    scratch.k[tok * kv_dim..(tok + 1) * kv_dim]
                        .copy_from_slice(&row[q_dim..q_dim + kv_dim]);
                    scratch.v[tok * kv_dim..(tok + 1) * kv_dim]
                        .copy_from_slice(&row[q_dim + kv_dim..q_dim + 2 * kv_dim]);
                    scratch.gate[tok * q_dim..(tok + 1) * q_dim]
                        .copy_from_slice(&row[q_dim + 2 * kv_dim..total_cols]);
                }
            };
            let ran = TL_DORY_QKVG_BATCH.try_with(|cell| {
                let mut buf = cell.borrow_mut();
                if buf.len() < total_elems {
                    buf.resize(total_elems, 0.0_f32);
                }
                run_proj(
                    fused,
                    &mut buf[..total_elems],
                    &scratch.act_batch,
                    &mut scratch.prequant,
                )?;
                copy_split(&buf[..total_elems], scratch);
                Ok::<(), K3Error>(())
            });
            if let Ok(res) = ran {
                res?;
            } else {
                let mut buf = vec![0.0_f32; total_elems];
                run_proj(fused, &mut buf, &scratch.act_batch, &mut scratch.prequant)?;
                copy_split(&buf, scratch);
            }
        } else if let Some(fused) = fused_qkg {
            let total_cols = 2 * q_dim + kv_dim;
            let total_elems = m * total_cols;
            thread_local! {
                static TL_DORY_QKG_BATCH: std::cell::RefCell<Vec<f32>> =
                    const { std::cell::RefCell::new(Vec::new()) };
            }
            let copy_split = |buf: &[f32], scratch: &mut DoryPrefillScratch| {
                #[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
                if m >= 16 && total_elems >= 65_536 {
                    let qa = scratch.q.as_mut_ptr() as usize;
                    let ka = scratch.k.as_mut_ptr() as usize;
                    let ga = scratch.gate.as_mut_ptr() as usize;
                    if jero_kernels_rvv::try_parallel_for_m5(m, |tok| {
                        let row = &buf[tok * total_cols..(tok + 1) * total_cols];
                        // SAFETY: Disjoint token slices across `tok` workers.
                        unsafe {
                            core::ptr::copy_nonoverlapping(
                                row.as_ptr(),
                                (qa as *mut f32).add(tok * q_dim),
                                q_dim,
                            );
                            core::ptr::copy_nonoverlapping(
                                row.as_ptr().add(q_dim),
                                (ka as *mut f32).add(tok * kv_dim),
                                kv_dim,
                            );
                            core::ptr::copy_nonoverlapping(
                                row.as_ptr().add(q_dim + kv_dim),
                                (ga as *mut f32).add(tok * q_dim),
                                q_dim,
                            );
                        }
                    }) {
                        return;
                    }
                }
                for tok in 0..m {
                    let row = &buf[tok * total_cols..(tok + 1) * total_cols];
                    scratch.q[tok * q_dim..(tok + 1) * q_dim].copy_from_slice(&row[..q_dim]);
                    scratch.k[tok * kv_dim..(tok + 1) * kv_dim]
                        .copy_from_slice(&row[q_dim..q_dim + kv_dim]);
                    scratch.gate[tok * q_dim..(tok + 1) * q_dim]
                        .copy_from_slice(&row[q_dim + kv_dim..total_cols]);
                }
            };
            let run_qkg_and_v = |buf: &mut [f32],
                                 scratch: &mut DoryPrefillScratch|
             -> Result<(), K3Error> {
                #[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
                let grouped_mps_ok = if fused.is_raw_iq() && wv.is_raw_iq() {
                    let qkg_raw = fused.as_raw_matrix();
                    let wv_raw = wv.as_raw_matrix();
                    let qkg_shape = [qkg_raw.total_rows, qkg_raw.cols];
                    let wv_shape = [wv_raw.total_rows, wv_raw.cols];
                    if let (Ok(qkg_view), Ok(wv_view)) = (
                        TensorView::from_bytes(
                            qkg_raw.name,
                            qkg_raw.quant,
                            &qkg_shape,
                            0,
                            qkg_raw.raw,
                        ),
                        TensorView::from_bytes(wv_raw.name, wv_raw.quant, &wv_shape, 0, wv_raw.raw),
                    ) {
                        let mut specs = [
                            (&qkg_view, &mut *buf),
                            (&wv_view, &mut scratch.v[..m * kv_dim]),
                        ];
                        jero_kernels_rvv::try_mps_gemm_quant_group_nt(
                            m, hidden_dim, cur, &mut specs,
                        )
                    } else {
                        false
                    }
                } else {
                    false
                };
                #[cfg(not(all(target_os = "macos", target_arch = "aarch64", not(miri))))]
                let grouped_mps_ok = false;
                if !grouped_mps_ok {
                    run_proj(fused, buf, &scratch.act_batch, &mut scratch.prequant)?;
                    run_proj(
                        wv,
                        &mut scratch.v,
                        &scratch.act_batch,
                        &mut scratch.prequant,
                    )?;
                }
                copy_split(buf, scratch);
                Ok(())
            };
            let ran = TL_DORY_QKG_BATCH.try_with(|cell| {
                let mut buf = cell.borrow_mut();
                if buf.len() < total_elems {
                    buf.resize(total_elems, 0.0_f32);
                }
                run_qkg_and_v(&mut buf[..total_elems], scratch)
            });
            if let Ok(res) = ran {
                res?;
            } else {
                let mut buf = vec![0.0_f32; total_elems];
                run_qkg_and_v(&mut buf, scratch)?;
            }
        } else {
            run_proj(
                wq,
                &mut scratch.q,
                &scratch.act_batch,
                &mut scratch.prequant,
            )?;
            run_proj(
                wk,
                &mut scratch.k,
                &scratch.act_batch,
                &mut scratch.prequant,
            )?;
            run_proj(
                wv,
                &mut scratch.v,
                &scratch.act_batch,
                &mut scratch.prequant,
            )?;
            run_proj(
                wgate,
                &mut scratch.gate,
                &scratch.act_batch,
                &mut scratch.prequant,
            )?;
        }
    }
    #[cfg(not(feature = "with-kernels"))]
    {
        wq.project_batch_prepared(&mut scratch.q, &scratch.act_batch)?;
        wk.project_batch_prepared(&mut scratch.k, &scratch.act_batch)?;
        wv.project_batch_prepared(&mut scratch.v, &scratch.act_batch)?;
        wgate.project_batch_prepared(&mut scratch.gate, &scratch.act_batch)?;
    }

    let use_swa = recipe.sublayer_uses_swa_rope(*physical_idx, *kind);
    let theta = if use_swa {
        recipe.rope_theta_swa
    } else {
        recipe.rope_theta_full
    };
    let (cos_tab, sin_tab): (&[f32], &[f32]) = if use_swa {
        (&scratch.cos_swa, &scratch.sin_swa)
    } else {
        (&scratch.cos_full, &scratch.sin_full)
    };
    let init_std = recipe.init_std.max(1e-6);
    let sqrt_head_dim = (head_dim as f32).sqrt();
    apply_batched_rope_and_qk_sqk(
        &mut scratch.q,
        &mut scratch.k,
        sqk.as_slice(),
        m,
        start_pos,
        num_heads,
        num_kv_heads,
        head_dim,
        theta,
        sqrt_head_dim,
        init_std,
        cos_tab,
        sin_tab,
    );

    write_batched_kv_slice(
        kv_view, kv_slot, start_pos, m, kv_dim, &scratch.k, &scratch.v,
    )?;

    execute_batched_gqa_causal_attention(
        recipe,
        *kind,
        kv_view,
        kv_slot,
        start_pos,
        m,
        num_heads,
        num_kv_heads,
        head_dim,
        1.0_f32 / sqrt_head_dim,
        scratch,
    )?;

    apply_attention_sigmoid_gate_and_norm(
        &mut scratch.attn_heads_out,
        &scratch.gate,
        attn_gate.as_slice(),
        m,
        q_dim,
        recipe.gate_init,
        init_std,
    );

    #[cfg(all(
        feature = "with-kernels",
        target_os = "macos",
        target_arch = "aarch64",
        not(miri)
    ))]
    if m >= 16 && wo.is_raw_iq() {
        let wo_raw = wo.as_raw_matrix();
        if jero_kernels_rvv::try_mps_dory_wo_l2norm_nt(
            m,
            hidden_dim,
            q_dim,
            &scratch.attn_heads_out,
            wo_raw.quant,
            wo_raw.raw,
            wo_raw.name,
            DORY_L2_EPS,
            &mut scratch.sub_out,
        ) {
            return Ok(());
        }
    }
    #[cfg(feature = "with-kernels")]
    let needs_wo_tiles = !wo.is_raw_iq();
    #[cfg(feature = "with-kernels")]
    {
        scratch.prequant.begin_batch(m, q_dim);
        if needs_wo_tiles {
            scratch
                .act_batch
                .prepare_into_with_quant(&scratch.attn_heads_out, m, q_dim, true)?;
            wo.project_batch_with_prequant(
                &mut scratch.sub_out,
                &scratch.act_batch,
                &mut scratch.prequant,
            )?;
        } else {
            wo.project_batch_raw_slice(
                &mut scratch.sub_out,
                &scratch.attn_heads_out,
                m,
                &mut scratch.prequant,
            )?;
        }
    }
    #[cfg(not(feature = "with-kernels"))]
    {
        scratch
            .act_batch
            .prepare_into_with_quant(&scratch.attn_heads_out, m, q_dim, false)?;
        wo.project_batch_prepared(&mut scratch.sub_out, &scratch.act_batch)?;
    }
    l2_normalize_rows_in_place(&mut scratch.sub_out, hidden_dim, DORY_L2_EPS);
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "batched per-row NeoX RoPE, L2-normalization, and sqk scaling over [M, *]"
)]
fn apply_batched_rope_and_qk_sqk(
    q: &mut [f32],
    k: &mut [f32],
    qk_scale: &[f32],
    m: usize,
    start_pos: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    theta: f32,
    sqrt_head_dim: f32,
    init_std: f32,
    cos_tab: &[f32],
    sin_tab: &[f32],
) {
    let q_dim = num_heads * head_dim;
    let kv_dim = num_kv_heads * head_dim;
    let half_hd = head_dim / 2;
    let use_tab = cos_tab.len() >= m.saturating_mul(half_hd)
        && sin_tab.len() >= m.saturating_mul(half_hd)
        && half_hd > 0;
    let run_row = |q_row: &mut [f32], k_row: &mut [f32], row_m: usize| {
        if use_tab {
            let off = row_m * half_hd;
            let _ = apply_neox_rope_with_cos_sin(
                q_row,
                num_heads,
                head_dim,
                &cos_tab[off..off + half_hd],
                &sin_tab[off..off + half_hd],
            );
            let _ = apply_neox_rope_with_cos_sin(
                k_row,
                num_kv_heads,
                head_dim,
                &cos_tab[off..off + half_hd],
                &sin_tab[off..off + half_hd],
            );
        } else {
            let pos = start_pos + row_m;
            apply_neox_rope(q_row, num_heads, head_dim, pos, theta);
            apply_neox_rope(k_row, num_kv_heads, head_dim, pos, theta);
        }
        apply_qk_head_norm_and_sqk(
            q_row,
            k_row,
            qk_scale,
            num_heads,
            num_kv_heads,
            head_dim,
            sqrt_head_dim,
            init_std,
        );
    };
    #[cfg(all(
        feature = "with-kernels",
        target_os = "macos",
        target_arch = "aarch64",
        not(miri)
    ))]
    if m >= 16 {
        let qa = q.as_mut_ptr() as usize;
        let ka = k.as_mut_ptr() as usize;
        if jero_kernels_rvv::try_parallel_for_m5(m, |row_m| {
            // SAFETY: Each `row_m` accesses disjoint `[row_m * dim..(row_m + 1) * dim]` rows.
            let q_row = unsafe {
                core::slice::from_raw_parts_mut((qa as *mut f32).add(row_m * q_dim), q_dim)
            };
            let k_row =
                // SAFETY: Each `row_m` accesses disjoint `[row_m * kv_dim..(row_m + 1) * kv_dim]`.
                unsafe { core::slice::from_raw_parts_mut((ka as *mut f32).add(row_m * kv_dim), kv_dim) };
            run_row(q_row, k_row, row_m);
        }) {
            return;
        }
    }
    #[cfg(all(not(miri), not(all(target_os = "macos", target_arch = "aarch64"))))]
    if m >= 8 && rayon::current_num_threads() > 1 {
        q.par_chunks_exact_mut(q_dim)
            .zip(k.par_chunks_exact_mut(kv_dim))
            .enumerate()
            .for_each(|(row_m, (q_row, k_row))| {
                run_row(q_row, k_row, row_m);
            });
        return;
    }
    for row_m in 0..m {
        let q_row = &mut q[row_m * q_dim..(row_m + 1) * q_dim];
        let k_row = &mut k[row_m * kv_dim..(row_m + 1) * kv_dim];
        run_row(q_row, k_row, row_m);
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "dispatches batched causal GQA attention across kernel and portable paths"
)]
fn execute_batched_gqa_causal_attention(
    recipe: &DoryRecipe,
    kind: DorySubLayerKind,
    kv_view: &KvCacheView<'_>,
    kv_slot: usize,
    start_pos: usize,
    m: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    attn_scale: f32,
    scratch: &mut DoryPrefillScratch,
) -> Result<(), K3Error> {
    let kv_dim = num_kv_heads * head_dim;
    let (k_plane, v_plane) = kv_view.layer_kv(kv_slot)?;
    let sliding_window = (kind == DorySubLayerKind::SlidingAttention)
        .then(|| (recipe.sliding_window as usize).max(1));
    #[cfg(feature = "with-kernels")]
    {
        let end_pos = start_pos + m;
        let prefix_len = end_pos * kv_dim;
        let mask_cfg =
            AttentionMaskConfig::causal(start_pos, attn_scale).with_sliding_window(sliding_window);
        gqa_causal_attention_prefill_f32(
            &mut scratch.attn_heads_out,
            &scratch.q,
            &k_plane[..prefix_len],
            &v_plane[..prefix_len],
            m,
            num_heads,
            num_kv_heads,
            head_dim,
            end_pos,
            mask_cfg,
            &mut scratch.scores_scratch,
        )?;
    }
    #[cfg(not(feature = "with-kernels"))]
    {
        let q_dim = num_heads * head_dim;
        let kv_group_size = (num_heads / num_kv_heads).max(1);
        for row_m in 0..m {
            let q_row = &scratch.q[row_m * q_dim..(row_m + 1) * q_dim];
            let out_row = &mut scratch.attn_heads_out[row_m * q_dim..(row_m + 1) * q_dim];
            accumulate_causal_gqa_row(
                out_row,
                q_row,
                k_plane,
                v_plane,
                start_pos + row_m,
                num_heads,
                kv_group_size,
                head_dim,
                kv_dim,
                sliding_window,
                attn_scale,
                &mut scratch.scores_scratch,
            );
        }
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "per-token nGPT head L2-normalization and sqk scaling on Q"
)]
fn apply_qk_head_norm_and_sqk(
    q_row: &mut [f32],
    k_row: &mut [f32],
    qk_scale: &[f32],
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    sqrt_head_dim: f32,
    init_std: f32,
) {
    for h in 0..num_heads {
        let slice = &mut q_row[h * head_dim..(h + 1) * head_dim];
        l2_normalize_in_place(slice, DORY_L2_EPS);
        for (i, val) in slice.iter_mut().enumerate() {
            let s = qk_scale[h * head_dim + i] * sqrt_head_dim / init_std;
            *val *= s * s;
        }
    }
    for kh in 0..num_kv_heads {
        let slice = &mut k_row[kh * head_dim..(kh + 1) * head_dim];
        l2_normalize_in_place(slice, DORY_L2_EPS);
    }
}

fn write_batched_kv_slice(
    kv_view: &mut KvCacheView<'_>,
    kv_slot: usize,
    start_pos: usize,
    m: usize,
    kv_dim: usize,
    k_batch: &[f32],
    v_batch: &[f32],
) -> Result<(), K3Error> {
    let total_elems = m
        .checked_mul(kv_dim)
        .ok_or_else(|| K3Error::TensorBoundsError {
            tensor_name: "kv_cache".to_owned(),
            offset: start_pos,
            byte_len: usize::MAX,
            buffer_len: 0,
            reason: "batched KV element count overflow".to_owned(),
        })?;
    let (k_plane_mut, v_plane_mut) = kv_view.layer_kv_mut(kv_slot)?;
    let write_start = start_pos
        .checked_mul(kv_dim)
        .ok_or_else(|| K3Error::TensorBoundsError {
            tensor_name: "kv_cache".to_owned(),
            offset: usize::MAX,
            byte_len: total_elems.saturating_mul(size_of::<f32>()),
            buffer_len: k_plane_mut.len(),
            reason: "batched KV write offset overflow".to_owned(),
        })?;
    let write_end =
        write_start
            .checked_add(total_elems)
            .ok_or_else(|| K3Error::TensorBoundsError {
                tensor_name: "kv_cache".to_owned(),
                offset: write_start,
                byte_len: total_elems.saturating_mul(size_of::<f32>()),
                buffer_len: k_plane_mut.len(),
                reason: "batched KV write end overflow".to_owned(),
            })?;
    if write_end > k_plane_mut.len() || write_end > v_plane_mut.len() {
        return Err(K3Error::TensorBoundsError {
            tensor_name: "kv_cache".to_owned(),
            offset: write_start,
            byte_len: total_elems.saturating_mul(size_of::<f32>()),
            buffer_len: k_plane_mut.len().min(v_plane_mut.len()),
            reason: format!(
                "batched KV write range [{write_start}..{write_end}) exceeds plane length {}",
                k_plane_mut.len()
            ),
        });
    }
    k_plane_mut[write_start..write_end].copy_from_slice(&k_batch[..total_elems]);
    v_plane_mut[write_start..write_end].copy_from_slice(&v_batch[..total_elems]);
    Ok(())
}

#[cfg_attr(feature = "with-kernels", allow(dead_code))]
#[expect(
    clippy::too_many_arguments,
    reason = "shared causal GQA single-row accumulation across KV plane"
)]
fn accumulate_causal_gqa_row(
    out_row: &mut [f32],
    q_row: &[f32],
    k_plane: &[f32],
    v_plane: &[f32],
    query_pos: usize,
    num_heads: usize,
    kv_group_size: usize,
    head_dim: usize,
    kv_dim: usize,
    sliding_window: Option<usize>,
    attn_scale: f32,
    scores_scratch: &mut [f32],
) {
    let valid_end = query_pos + 1;
    let window_start = sliding_window.map_or(0, |swa| valid_end.saturating_sub(swa));
    let scores = &mut scores_scratch[..valid_end - window_start];

    for h in 0..num_heads {
        let kh = h / kv_group_size;
        let q_head = &q_row[h * head_dim..(h + 1) * head_dim];
        let mut max_score = f32::NEG_INFINITY;

        for (slot, t) in scores.iter_mut().zip(window_start..valid_end) {
            let t_k_off = t * kv_dim + kh * head_dim;
            let k_head = &k_plane[t_k_off..t_k_off + head_dim];
            let sc = quant::dot_product_f32(q_head, k_head) * attn_scale;
            if sc > max_score {
                max_score = sc;
            }
            *slot = sc;
        }

        let mut sum_exp = 0.0_f32;
        for sc in scores.iter_mut() {
            *sc = (*sc - max_score).exp();
            sum_exp += *sc;
        }
        let inv_sum = if sum_exp > 0.0 && sum_exp.is_finite() {
            1.0 / sum_exp
        } else {
            0.0
        };

        let out_head = &mut out_row[h * head_dim..(h + 1) * head_dim];
        out_head.fill(0.0_f32);
        for (&exp_score, t) in scores.iter().zip(window_start..valid_end) {
            let prob = exp_score * inv_sum;
            let t_v_off = t * kv_dim + kh * head_dim;
            let v_head = &v_plane[t_v_off..t_v_off + head_dim];
            for (o, &vv) in out_head.iter_mut().zip(v_head.iter()) {
                *o += prob * vv;
            }
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
#[inline]
unsafe fn exp_neg_neon_dory(
    vx: core::arch::aarch64::float32x4_t,
) -> core::arch::aarch64::float32x4_t {
    use core::arch::aarch64::{
        vaddq_s32, vbslq_f32, vcgtq_f32, vcltq_f32, vcvtaq_s32_f32, vcvtq_f32_s32, vdupq_n_f32,
        vdupq_n_s32, vfmaq_f32, vfmsq_f32, vmaxq_f32, vminq_f32, vmulq_f32, vnegq_f32,
        vreinterpretq_f32_s32, vshlq_n_s32,
    };
    // SAFETY: Pure NEON polynomial matching `exp(-x)` with underflow/overflow clamps at +-88.
    unsafe {
        let raw = vnegq_f32(vx);
        let v_min_x = vdupq_n_f32(-88.0_f32);
        let v_max_x = vdupq_n_f32(88.0_f32);
        let clamped = vminq_f32(vmaxq_f32(raw, v_min_x), v_max_x);
        let v_one = vdupq_n_f32(1.0_f32);
        let k_i = vcvtaq_s32_f32(vmulq_f32(clamped, vdupq_n_f32(core::f32::consts::LOG2_E)));
        let k_f = vcvtq_f32_s32(k_i);
        let rem = vfmsq_f32(
            vfmsq_f32(clamped, k_f, vdupq_n_f32(0.693_145_75_f32)),
            k_f,
            vdupq_n_f32(1.428_606_8e-6_f32),
        );
        let mut poly = vfmaq_f32(
            vdupq_n_f32(1.0_f32 / 120.0_f32),
            vdupq_n_f32(1.0_f32 / 720.0_f32),
            rem,
        );
        poly = vfmaq_f32(vdupq_n_f32(1.0_f32 / 24.0_f32), poly, rem);
        poly = vfmaq_f32(vdupq_n_f32(1.0_f32 / 6.0_f32), poly, rem);
        poly = vfmaq_f32(vdupq_n_f32(0.5_f32), poly, rem);
        poly = vfmaq_f32(v_one, poly, rem);
        poly = vfmaq_f32(v_one, poly, rem);
        let pow2 = vreinterpretq_f32_s32(vshlq_n_s32::<23>(vaddq_s32(k_i, vdupq_n_s32(127))));
        let finite = vbslq_f32(
            vcltq_f32(raw, v_min_x),
            vdupq_n_f32(0.0),
            vmulq_f32(poly, pow2),
        );
        vbslq_f32(vcgtq_f32(raw, v_max_x), vdupq_n_f32(f32::INFINITY), finite)
    }
}

fn apply_attention_sigmoid_gate_and_norm(
    attn_heads_out: &mut [f32],
    gate: &[f32],
    gate_scale: &[f32],
    m: usize,
    q_dim: usize,
    gate_init: f32,
    init_std: f32,
) {
    let sqrt_gate_init = if gate_init > 0.0 {
        gate_init.sqrt()
    } else {
        1.0
    };
    let coeff = sqrt_gate_init / init_std;
    let run_row = |attn_row: &mut [f32], gate_row: &[f32]| {
        #[allow(unused_mut)]
        let mut i = 0_usize;
        #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
        {
            use core::arch::aarch64::{
                vaddq_f32, vdivq_f32, vdupq_n_f32, vld1q_f32, vmulq_f32, vst1q_f32,
            };
            // SAFETY: NEON is mandatory on aarch64; all loads/stores stay `< q_dim`.
            unsafe {
                let v_one = vdupq_n_f32(1.0_f32);
                let v_c = vdupq_n_f32(coeff);
                let pa = attn_row.as_mut_ptr();
                let pg = gate_row.as_ptr();
                let ps = gate_scale.as_ptr();
                while i + 4 <= q_dim {
                    let gs = vmulq_f32(vld1q_f32(ps.add(i)), v_c);
                    let sg = vmulq_f32(vld1q_f32(pg.add(i)), vmulq_f32(gs, gs));
                    let sig = vdivq_f32(v_one, vaddq_f32(v_one, exp_neg_neon_dory(sg)));
                    vst1q_f32(pa.add(i), vmulq_f32(vld1q_f32(pa.add(i)), sig));
                    i += 4;
                }
            }
        }
        for j in i..q_dim {
            let gs = gate_scale[j] * coeff;
            let scaled_gate = gate_row[j] * (gs * gs);
            let sig = 1.0_f32 / (1.0_f32 + (-scaled_gate).exp());
            attn_row[j] *= sig;
        }
        l2_normalize_in_place(attn_row, DORY_L2_EPS);
    };
    #[cfg(all(
        feature = "with-kernels",
        target_os = "macos",
        target_arch = "aarch64",
        not(miri)
    ))]
    if m >= 16 && m.saturating_mul(q_dim) >= 131_072 {
        let aa = attn_heads_out.as_mut_ptr() as usize;
        if jero_kernels_rvv::try_parallel_for_m5(m, |row_m| {
            let off = row_m * q_dim;
            // SAFETY: Disjoint `[off..off + q_dim]` per row.
            let attn_row =
                unsafe { core::slice::from_raw_parts_mut((aa as *mut f32).add(off), q_dim) };
            run_row(attn_row, &gate[off..off + q_dim]);
        }) {
            return;
        }
    }
    for row_m in 0..m {
        let off = row_m * q_dim;
        run_row(
            &mut attn_heads_out[off..off + q_dim],
            &gate[off..off + q_dim],
        );
    }
}

/// Executes a disaggregated Dory nGPT `SwiGLU` MLP sub-layer (`'-'`):
/// - Projects `ffn_gate` ($g$) and `ffn_up` ($u$),
/// - Scales $g$ by `ffn_gate_scale * sqrt(n_embd)` and $u$ by `ffn_up_scale * sqrt(n_embd)`,
/// - Computes $\operatorname{L2Norm}(\operatorname{SiLU}(g) \odot u)$,
/// - Projects through `ffn_down` and normalizes onto the unit hypersphere.
///
/// # Errors
/// Returns [`K3Error`] if tensor shapes or quantization formats are invalid.
pub fn run_dory_mlp_sublayer(
    recipe: &DoryRecipe,
    cur: &[f32],
    physical_idx: u32,
    weights: &dyn ModelWeights,
) -> Result<Vec<f32>, K3Error> {
    let sublayer = DoryPhysicalSubLayer::extract_mlp_with_kind(recipe, physical_idx, weights)?;
    run_dory_mlp_cached(recipe, cur, &sublayer)
}

fn run_dory_mlp_cached(
    recipe: &DoryRecipe,
    cur: &[f32],
    sublayer: &DoryPhysicalSubLayer,
) -> Result<Vec<f32>, K3Error> {
    let hidden_dim = (recipe.hidden_dim as usize).max(2);
    if cur.len() != hidden_dim {
        return Err(K3Error::TensorBoundsError {
            tensor_name: "cur".to_owned(),
            offset: 0,
            byte_len: size_of_val(cur),
            buffer_len: hidden_dim,
            reason: format!(
                "Dory MLP input len {} does not match hidden_dim {hidden_dim}",
                cur.len()
            ),
        });
    }
    let req = recipe.decode_scratch_bytes(1)?;
    let mut ws = ScratchWorkspace::new(req)?;
    let scope = ws.scope();
    let sub_out = scope.alloc_f32(hidden_dim)?;
    let workers = quant::effective_worker_count(recipe.worker_partitions);
    run_dory_mlp_in_scope(recipe, sublayer, cur, &scope, sub_out, workers)?;
    Ok(sub_out.to_vec())
}

#[expect(
    clippy::too_many_lines,
    reason = "executes cached and uncached Dory SwiGLU MLP sublayer in caller scratch scope"
)]
fn run_dory_mlp_in_scope(
    recipe: &DoryRecipe,
    sublayer: &DoryPhysicalSubLayer,
    cur: &[f32],
    scope: &ScratchScope<'_>,
    sub_out: &mut [f32],
    workers: usize,
) -> Result<(), K3Error> {
    let DoryPhysicalSubLayer::Mlp {
        physical_idx,
        wup,
        wgate,
        #[cfg(feature = "with-kernels")]
        fused_gate_up,
        wdown,
        suv,
        mlp_gate,
        ..
    } = sublayer
    else {
        return Err(K3Error::CapabilityMismatch {
            architecture: "dory".to_owned(),
            reason: format!(
                "expected Mlp physical sublayer at {}, found Attention",
                sublayer.physical_idx()
            ),
        });
    };

    let hidden_dim = cur.len();
    let ffn_dim = (recipe.ffn_dim as usize).max(1);
    validate_mlp_scales(*physical_idx, suv.len(), mlp_gate.len(), ffn_dim)?;

    let gate = scope.alloc_f32(ffn_dim)?;
    let up = scope.alloc_f32(ffn_dim)?;
    let hidden_ffn = scope.alloc_f32(ffn_dim)?;

    // Quantize `cur` once per required activation format across Wgate and Wup.
    #[cfg(feature = "with-kernels")]
    {
        if let Some(fused) = fused_gate_up {
            #[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
            let grouped_ok = {
                let raw_mat = fused.as_raw_matrix();
                let quant = raw_mat.quant;
                let blk_elems = quant.block_elements();
                let blk_bytes = quant.block_bytes();
                if matches!(quant, QuantType::Q4_K_M | QuantType::Q5_K | QuantType::Q6_K)
                    && blk_elems > 0
                    && hidden_dim % blk_elems == 0
                {
                    let row_bytes = (hidden_dim / blk_elems) * blk_bytes;
                    let raw = raw_mat.raw;
                    let g_bytes = &raw[..ffn_dim * row_bytes];
                    let u_bytes = &raw[ffn_dim * row_bytes..2 * ffn_dim * row_bytes];
                    let q8_k = jero_kernels_rvv::quantize_row_q8_k_in_scope(cur, scope)?;
                    let mut specs = [
                        (&mut *gate, g_bytes, ffn_dim, quant),
                        (&mut *up, u_bytes, ffn_dim, quant),
                    ];
                    jero_kernels_rvv::gemv_prequant_group_q8k(&mut specs, q8_k)?;
                    true
                } else {
                    false
                }
            };
            #[cfg(not(all(target_os = "macos", target_arch = "aarch64", not(miri))))]
            let grouped_ok = false;
            if !grouped_ok {
                let total_rows = 2 * ffn_dim;
                let buf = scope.alloc_f32(total_rows)?;
                project_cached_m1_row(fused, buf, cur, None, scope, workers)?;
                gate.copy_from_slice(&buf[..ffn_dim]);
                up.copy_from_slice(&buf[ffn_dim..total_rows]);
            }
        } else {
            project_siblings_m1(
                cur,
                &mut [(&mut *gate, wgate), (&mut *up, wup)],
                scope,
                workers,
            )?;
        }
    }
    #[cfg(not(feature = "with-kernels"))]
    {
        let act = quant::M1Activation::f32_only(cur);
        wgate.project_m1_prequantized(gate, &act, workers)?;
        wup.project_m1_prequantized(up, &act, workers)?;
    }

    apply_mlp_swiglu_and_norm(
        hidden_ffn,
        gate,
        up,
        mlp_gate.as_slice(),
        suv.as_slice(),
        1,
        ffn_dim,
        hidden_dim,
    );

    #[cfg(feature = "with-kernels")]
    {
        if wdown.is_raw_iq() {
            project_cached_m1_row(wdown, sub_out, hidden_ffn, None, scope, workers)?;
        } else {
            let act_down = QuantizedActQ8View::quantize_row_in_scope(hidden_ffn, scope)?;
            wdown.project_m1_repacked(sub_out, &act_down, workers)?;
        }
    }
    #[cfg(not(feature = "with-kernels"))]
    {
        let act_down = quant::M1Activation::f32_only(hidden_ffn);
        wdown.project_m1_prequantized(sub_out, &act_down, workers)?;
    }
    l2_normalize_in_place(sub_out, DORY_L2_EPS);
    Ok(())
}

fn validate_batched_input_len(
    cur: &[f32],
    m: usize,
    hidden_dim: usize,
    physical_idx: u32,
    suffix: &str,
) -> Result<(), K3Error> {
    if cur.len() != m * hidden_dim {
        return Err(K3Error::TensorBoundsError {
            tensor_name: format!("blk.{physical_idx}.{suffix}"),
            offset: 0,
            byte_len: size_of_val(cur),
            buffer_len: m
                .saturating_mul(hidden_dim)
                .saturating_mul(size_of::<f32>()),
            reason: format!(
                "batched input len {} != m ({m}) * hidden_dim ({hidden_dim})",
                cur.len()
            ),
        });
    }
    Ok(())
}

fn validate_attention_scales(
    physical_idx: u32,
    sqk_len: usize,
    attn_gate_len: usize,
    q_dim: usize,
) -> Result<(), K3Error> {
    if sqk_len != q_dim || attn_gate_len != q_dim {
        return Err(K3Error::TensorBoundsError {
            tensor_name: format!("blk.{physical_idx}.attn_qk_scale.weight"),
            offset: 0,
            byte_len: sqk_len,
            buffer_len: q_dim,
            reason: format!(
                "cached attention scale lengths (sqk={sqk_len}, attn_gate={attn_gate_len}) != q_dim {q_dim}",
            ),
        });
    }
    Ok(())
}

fn validate_mlp_scales(
    physical_idx: u32,
    suv_len: usize,
    mlp_gate_len: usize,
    ffn_dim: usize,
) -> Result<(), K3Error> {
    if suv_len != ffn_dim || mlp_gate_len != ffn_dim {
        return Err(K3Error::TensorBoundsError {
            tensor_name: format!("blk.{physical_idx}.ffn_up_scale.weight"),
            offset: 0,
            byte_len: suv_len,
            buffer_len: ffn_dim,
            reason: format!(
                "cached MLP scale lengths (suv={suv_len}, mlp_gate={mlp_gate_len}) != ffn_dim {ffn_dim}",
            ),
        });
    }
    Ok(())
}

#[expect(
    clippy::too_many_lines,
    reason = "executes batched cached Dory MLP sublayer with MPS and CPU fallback"
)]
fn run_dory_mlp_batched_cached(
    recipe: &DoryRecipe,
    cur: &[f32],
    m: usize,
    sublayer: &DoryPhysicalSubLayer,
    scratch: &mut DoryPrefillScratch,
) -> Result<(), K3Error> {
    let DoryPhysicalSubLayer::Mlp {
        physical_idx,
        wup,
        wgate,
        #[cfg(feature = "with-kernels")]
        fused_gate_up,
        wdown,
        suv,
        mlp_gate,
        ..
    } = sublayer
    else {
        return Err(K3Error::CapabilityMismatch {
            architecture: "dory".to_owned(),
            reason: format!(
                "expected Mlp physical sublayer at {}, found Attention",
                sublayer.physical_idx()
            ),
        });
    };

    let hidden_dim = (recipe.hidden_dim as usize).max(2);
    let ffn_dim = (recipe.ffn_dim as usize).max(1);
    validate_batched_input_len(cur, m, hidden_dim, *physical_idx, "ffn_input")?;
    validate_mlp_scales(*physical_idx, suv.len(), mlp_gate.len(), ffn_dim)?;

    scratch.ensure_mlp(m, ffn_dim);

    // Copy [M, hidden_dim] activations and pack 8x16 Q8 tiles only if any projection uses repacked storage.
    #[cfg(all(
        feature = "with-kernels",
        target_os = "macos",
        target_arch = "aarch64",
        not(miri)
    ))]
    if m >= 16
        && let Some(fused) = fused_gate_up
        && fused.is_raw_iq()
        && wdown.is_raw_iq()
    {
        let gu_raw = fused.as_raw_matrix();
        let wd_raw = wdown.as_raw_matrix();
        if jero_kernels_rvv::try_mps_dory_mlp_sublayer_nt(
            m,
            hidden_dim,
            ffn_dim,
            cur,
            gu_raw.quant,
            gu_raw.raw,
            gu_raw.name,
            mlp_gate.as_slice(),
            suv.as_slice(),
            wd_raw.quant,
            wd_raw.raw,
            wd_raw.name,
            DORY_L2_EPS,
            &mut scratch.sub_out,
        ) {
            return Ok(());
        }
    }
    #[cfg(feature = "with-kernels")]
    let needs_mlp_tiles = !wgate.is_raw_iq() || !wup.is_raw_iq();
    #[cfg(feature = "with-kernels")]
    if needs_mlp_tiles {
        scratch
            .act_batch
            .prepare_into_with_quant(cur, m, hidden_dim, true)?;
    }
    #[cfg(not(feature = "with-kernels"))]
    scratch
        .act_batch
        .prepare_into_with_quant(cur, m, hidden_dim, false)?;
    #[cfg(feature = "with-kernels")]
    let mlp_swiglu_done = {
        scratch.prequant.begin_batch(m, hidden_dim);
        let run_mlp = |mat: &DoryCachedWeight,
                       out: &mut [f32],
                       act_batch: &DoryBatchAct,
                       pq: &mut PreQuantizedInput| {
            if needs_mlp_tiles {
                mat.project_batch_with_prequant(out, act_batch, pq)
            } else {
                mat.project_batch_raw_slice(out, cur, m, pq)
            }
        };
        if let Some(fused) = fused_gate_up {
            let total_cols = 2 * ffn_dim;
            let total_elems = m * total_cols;
            thread_local! {
                static TL_DORY_GU_BATCH: std::cell::RefCell<Vec<f32>> =
                    const { std::cell::RefCell::new(Vec::new()) };
            }
            let ran = TL_DORY_GU_BATCH.try_with(|cell| {
                let mut buf = cell.borrow_mut();
                if buf.len() < total_elems {
                    buf.resize(total_elems, 0.0_f32);
                }
                run_mlp(
                    fused,
                    &mut buf[..total_elems],
                    &scratch.act_batch,
                    &mut scratch.prequant,
                )?;
                apply_mlp_swiglu_interleaved_and_norm(
                    &mut scratch.hidden_ffn,
                    &buf[..total_elems],
                    mlp_gate.as_slice(),
                    suv.as_slice(),
                    m,
                    ffn_dim,
                    hidden_dim,
                );
                Ok::<(), K3Error>(())
            });
            if let Ok(res) = ran {
                res?;
            } else {
                let mut buf = vec![0.0_f32; total_elems];
                run_mlp(fused, &mut buf, &scratch.act_batch, &mut scratch.prequant)?;
                apply_mlp_swiglu_interleaved_and_norm(
                    &mut scratch.hidden_ffn,
                    &buf,
                    mlp_gate.as_slice(),
                    suv.as_slice(),
                    m,
                    ffn_dim,
                    hidden_dim,
                );
            }
            true
        } else {
            run_mlp(
                wgate,
                &mut scratch.mlp_gate,
                &scratch.act_batch,
                &mut scratch.prequant,
            )?;
            run_mlp(
                wup,
                &mut scratch.mlp_up,
                &scratch.act_batch,
                &mut scratch.prequant,
            )?;
            false
        }
    };
    #[cfg(not(feature = "with-kernels"))]
    let mlp_swiglu_done = {
        wgate.project_batch_prepared(&mut scratch.mlp_gate, &scratch.act_batch)?;
        wup.project_batch_prepared(&mut scratch.mlp_up, &scratch.act_batch)?;
        false
    };

    if !mlp_swiglu_done {
        apply_mlp_swiglu_and_norm(
            &mut scratch.hidden_ffn,
            &scratch.mlp_gate,
            &scratch.mlp_up,
            mlp_gate.as_slice(),
            suv.as_slice(),
            m,
            ffn_dim,
            hidden_dim,
        );
    }

    #[cfg(feature = "with-kernels")]
    let needs_wdown_tiles = !wdown.is_raw_iq();
    #[cfg(feature = "with-kernels")]
    {
        scratch.prequant.begin_batch(m, ffn_dim);
        if needs_wdown_tiles {
            scratch
                .act_batch
                .prepare_into_with_quant(&scratch.hidden_ffn, m, ffn_dim, true)?;
            wdown.project_batch_with_prequant(
                &mut scratch.sub_out,
                &scratch.act_batch,
                &mut scratch.prequant,
            )?;
        } else {
            wdown.project_batch_raw_slice(
                &mut scratch.sub_out,
                &scratch.hidden_ffn,
                m,
                &mut scratch.prequant,
            )?;
        }
    }
    #[cfg(not(feature = "with-kernels"))]
    {
        scratch
            .act_batch
            .prepare_into_with_quant(&scratch.hidden_ffn, m, ffn_dim, false)?;
        wdown.project_batch_prepared(&mut scratch.sub_out, &scratch.act_batch)?;
    }
    l2_normalize_rows_in_place(&mut scratch.sub_out, hidden_dim, DORY_L2_EPS);
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    clippy::cast_precision_loss,
    reason = "shared batched SwiGLU + hyperspherical L2 normalization across M rows"
)]
fn apply_mlp_swiglu_and_norm(
    hidden_ffn: &mut [f32],
    gate: &[f32],
    up: &[f32],
    gate_scale: &[f32],
    up_scale: &[f32],
    m: usize,
    ffn_dim: usize,
    hidden_dim: usize,
) {
    let sqrt_embd = (hidden_dim as f32).sqrt();
    let run_row = |out_row: &mut [f32], gate_row: &[f32], up_row: &[f32]| {
        #[allow(unused_mut)]
        let mut i = 0_usize;
        #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
        {
            use core::arch::aarch64::{
                vaddq_f32, vdivq_f32, vdupq_n_f32, vld1q_f32, vmulq_f32, vst1q_f32,
            };
            // SAFETY: NEON is mandatory on aarch64; all loads/stores stay `< ffn_dim`.
            unsafe {
                let v_one = vdupq_n_f32(1.0_f32);
                let v_se = vdupq_n_f32(sqrt_embd);
                let po = out_row.as_mut_ptr();
                let pg = gate_row.as_ptr();
                let pu = up_row.as_ptr();
                let pgs = gate_scale.as_ptr();
                let pus = up_scale.as_ptr();
                while i + 4 <= ffn_dim {
                    let g = vmulq_f32(vld1q_f32(pg.add(i)), vmulq_f32(vld1q_f32(pgs.add(i)), v_se));
                    let u = vmulq_f32(vld1q_f32(pu.add(i)), vmulq_f32(vld1q_f32(pus.add(i)), v_se));
                    let silu_g = vdivq_f32(g, vaddq_f32(v_one, exp_neg_neon_dory(g)));
                    vst1q_f32(po.add(i), vmulq_f32(silu_g, u));
                    i += 4;
                }
            }
        }
        for j in i..ffn_dim {
            let g = gate_row[j] * (gate_scale[j] * sqrt_embd);
            let u = up_row[j] * (up_scale[j] * sqrt_embd);
            let silu_g = g / (1.0_f32 + (-g).exp());
            out_row[j] = silu_g * u;
        }
        l2_normalize_in_place(out_row, DORY_L2_EPS);
    };
    #[cfg(all(
        feature = "with-kernels",
        target_os = "macos",
        target_arch = "aarch64",
        not(miri)
    ))]
    if m >= 16 && m.saturating_mul(ffn_dim) >= 131_072 {
        let oa = hidden_ffn.as_mut_ptr() as usize;
        if jero_kernels_rvv::try_parallel_for_m5(m, |row_m| {
            let base = row_m * ffn_dim;
            // SAFETY: Disjoint `[base..base + ffn_dim]` per row.
            let out_row =
                unsafe { core::slice::from_raw_parts_mut((oa as *mut f32).add(base), ffn_dim) };
            run_row(
                out_row,
                &gate[base..base + ffn_dim],
                &up[base..base + ffn_dim],
            );
        }) {
            return;
        }
    }
    for row_m in 0..m {
        let base = row_m * ffn_dim;
        run_row(
            &mut hidden_ffn[base..base + ffn_dim],
            &gate[base..base + ffn_dim],
            &up[base..base + ffn_dim],
        );
    }
}

#[cfg(feature = "with-kernels")]
#[expect(
    clippy::cast_precision_loss,
    reason = "fused interleaved [gate|up] SwiGLU + hyperspherical L2 normalization across M rows"
)]
fn apply_mlp_swiglu_interleaved_and_norm(
    hidden_ffn: &mut [f32],
    fused_gu: &[f32],
    gate_scale: &[f32],
    up_scale: &[f32],
    m: usize,
    ffn_dim: usize,
    hidden_dim: usize,
) {
    let sqrt_embd = (hidden_dim as f32).sqrt();
    let stride = 2 * ffn_dim;
    let run_row = |out_row: &mut [f32], gu_row: &[f32]| {
        let gate_row = &gu_row[..ffn_dim];
        let up_row = &gu_row[ffn_dim..stride];
        #[allow(unused_mut)]
        let mut i = 0_usize;
        #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
        {
            use core::arch::aarch64::{
                vaddq_f32, vdivq_f32, vdupq_n_f32, vld1q_f32, vmulq_f32, vst1q_f32,
            };
            // SAFETY: NEON is mandatory on aarch64; all loads/stores stay `< ffn_dim`.
            unsafe {
                let v_one = vdupq_n_f32(1.0_f32);
                let v_se = vdupq_n_f32(sqrt_embd);
                let po = out_row.as_mut_ptr();
                let pg = gate_row.as_ptr();
                let pu = up_row.as_ptr();
                let pgs = gate_scale.as_ptr();
                let pus = up_scale.as_ptr();
                while i + 4 <= ffn_dim {
                    let g = vmulq_f32(vld1q_f32(pg.add(i)), vmulq_f32(vld1q_f32(pgs.add(i)), v_se));
                    let u = vmulq_f32(vld1q_f32(pu.add(i)), vmulq_f32(vld1q_f32(pus.add(i)), v_se));
                    let silu_g = vdivq_f32(g, vaddq_f32(v_one, exp_neg_neon_dory(g)));
                    vst1q_f32(po.add(i), vmulq_f32(silu_g, u));
                    i += 4;
                }
            }
        }
        for j in i..ffn_dim {
            let g = gate_row[j] * (gate_scale[j] * sqrt_embd);
            let u = up_row[j] * (up_scale[j] * sqrt_embd);
            let silu_g = g / (1.0_f32 + (-g).exp());
            out_row[j] = silu_g * u;
        }
        l2_normalize_in_place(out_row, DORY_L2_EPS);
    };
    #[cfg(all(target_os = "macos", target_arch = "aarch64", not(miri)))]
    if m >= 16 && m.saturating_mul(ffn_dim) >= 65_536 {
        let oa = hidden_ffn.as_mut_ptr() as usize;
        if jero_kernels_rvv::try_parallel_for_m5(m, |row_m| {
            let out_base = row_m * ffn_dim;
            let in_base = row_m * stride;
            // SAFETY: Disjoint `[out_base..out_base + ffn_dim]` per row.
            let out_row =
                unsafe { core::slice::from_raw_parts_mut((oa as *mut f32).add(out_base), ffn_dim) };
            run_row(out_row, &fused_gu[in_base..in_base + stride]);
        }) {
            return;
        }
    }
    for row_m in 0..m {
        let out_base = row_m * ffn_dim;
        let in_base = row_m * stride;
        run_row(
            &mut hidden_ffn[out_base..out_base + ffn_dim],
            &fused_gu[in_base..in_base + stride],
        );
    }
}

/// Applies `NeoX` half-split rotary positional embeddings (`(x[i], x[i + d/2])`) in place.
#[expect(
    clippy::cast_precision_loss,
    reason = "head dimensions and positions fit in f32"
)]
pub fn apply_neox_rope(vec: &mut [f32], num_heads: usize, head_dim: usize, pos: usize, theta: f32) {
    let half = head_dim / 2;
    if half == 0 {
        return;
    }
    let pos_f = pos as f32;
    for h in 0..num_heads {
        let head = &mut vec[h * head_dim..(h + 1) * head_dim];
        for i in 0..half {
            let exp = (2 * i) as f32 / (head_dim as f32);
            let freq = 1.0_f32 / theta.powf(exp);
            let angle = pos_f * freq;
            let (sin_a, cos_a) = angle.sin_cos();
            let x0 = head[i];
            let x1 = head[i + half];
            head[i] = x0 * cos_a - x1 * sin_a;
            head[i + half] = x0 * sin_a + x1 * cos_a;
        }
    }
}

fn synthetic_unit_embedding_into(token_id: u32, out: &mut [f32]) {
    #[expect(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        reason = "small index and token seed fit in u32 and f32"
    )]
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = (((token_id.wrapping_add(i as u32) % 19) as f32) + 1.0) * 0.1;
    }
}

fn synthetic_unit_embedding(token_id: u32, hidden_dim: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; hidden_dim];
    synthetic_unit_embedding_into(token_id, &mut out);
    out
}

fn extract_token_embedding_into(
    embd: &TensorView<'_>,
    token_id: u32,
    out: &mut [f32],
    nvfp4_global_scale: f32,
) -> Result<(), K3Error> {
    quant::dequantize_row_to_f32_scaled(embd, token_id as usize, out.len(), out, nvfp4_global_scale)
}

/// Projects `input` through a 2D weight tensor (`F32`, `F16`, `BF16`, `Q4_0`, `Q5_0`, `Q8_0`,
/// `Q4_K_M`, `Q5_K`, `Q6_K`, `NVFP4`, `MXFP8`) without silent synthetic fallbacks.
///
/// # Errors
/// Returns [`K3Error`] if `weight` is quantized with an unsupported format or bounds mismatch.
pub fn project_linear(
    weight: &TensorView<'_>,
    input: &[f32],
    out_dim: usize,
) -> Result<Vec<f32>, K3Error> {
    let mut output = vec![0.0_f32; out_dim];
    quant::project_matvec(&mut output, weight, input)?;
    Ok(output)
}

fn validate_1d_scale_if_present(
    weights: &dyn ModelWeights,
    name: &str,
    expected_len: usize,
) -> Result<(), K3Error> {
    if !weights.contains_tensor(name) {
        return Ok(());
    }
    let view = weights.tensor(name)?;
    validate_1d_scale_view(&view, expected_len).map(|_| ())
}

impl ArchRecipe for DoryRecipe {
    fn architecture_id(&self) -> &'static str {
        "dory"
    }

    fn recipe_version(&self) -> &'static str {
        "1.0.0"
    }

    fn target_layouts(&self) -> &'static [&'static str] {
        &["native", "ime_tile_8x16"]
    }

    fn requires_kv_cache(&self) -> bool {
        self.attention_kv_layer_count().unwrap_or(1) > 0
    }

    fn supports_quant(&self, quant: QuantType) -> bool {
        Self::is_supported_quant(quant)
    }

    fn validate_model(
        &self,
        metadata: &ModelMetadata,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        for desc in metadata.tensors() {
            if !self.supports_quant(desc.quant()) {
                return Err(K3Error::unsupported_tensor_quant(
                    metadata.architecture(),
                    desc.name(),
                    desc.quant(),
                ));
            }
            if weights.tensor_count() > 0
                && let Ok(view) = weights.tensor(desc.name())
                && !self.supports_quant(view.quant())
            {
                return Err(K3Error::unsupported_tensor_quant(
                    metadata.architecture(),
                    view.name(),
                    view.quant(),
                ));
            }
        }

        let effective = if metadata.dory().is_some()
            || (metadata.embedding_dim() > 0 && metadata.layer_count() > 0)
        {
            Cow::Owned(Self::from_metadata(metadata)?)
        } else {
            Cow::Borrowed(self)
        };
        effective.validate_hyperparams()?;

        if weights.tensor_count() == 0 {
            return Ok(());
        }

        let hidden_dim = (effective.hidden_dim as usize).max(2);
        let ffn_dim = (effective.ffn_dim as usize).max(1);
        let num_heads = (effective.num_heads as usize).max(1);
        let num_kv_heads = (effective.num_kv_heads as usize).max(1).min(num_heads);
        let head_dim = (effective.head_dim as usize).max(2);
        let q_dim = num_heads * head_dim;
        let kv_dim = num_kv_heads * head_dim;

        validate_global_weights(&effective, weights, hidden_dim)?;

        let n_physical = effective.physical_layer_count();
        for p in 0..n_physical {
            let kind = effective.sublayer_kind(p)?;
            validate_physical_layer_weights(
                &effective, p, kind, weights, hidden_dim, q_dim, kv_dim, ffn_dim,
            )?;
        }

        if self.physical_cache.is_none() {
            let _ = get_or_build_global_dory_cache(&effective, weights)?;
        }

        Ok(())
    }

    fn prefill_step(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        self.prefill_step_inner(ctx, weights, None)
    }

    fn decode_step(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        self.decode_step_inner(ctx, weights, None)
    }
}

fn validate_vocab_matrix_rows(
    recipe: &DoryRecipe,
    weights: &dyn ModelWeights,
    name: &str,
    hidden_dim: usize,
) -> Result<usize, K3Error> {
    let view = weights.tensor(name)?;
    if !recipe.supports_quant(view.quant()) {
        return Err(K3Error::unsupported_tensor_quant(
            "dory",
            view.name(),
            view.quant(),
        ));
    }
    if view.quant() == QuantType::NVFP4 {
        let _ = quant::resolve_nvfp4_global_scale(weights, view.name())?;
    }
    let (rows, _) = quant::resolve_2d_dims(&view, hidden_dim)?;
    Ok(rows)
}

fn validate_global_weights(
    recipe: &DoryRecipe,
    weights: &dyn ModelWeights,
    hidden_dim: usize,
) -> Result<(), K3Error> {
    let embd_vocab_rows =
        validate_vocab_matrix_rows(recipe, weights, "token_embd.weight", hidden_dim)?;
    let lm_vocab_rows = if weights.contains_tensor("output.weight") {
        validate_vocab_matrix_rows(recipe, weights, "output.weight", hidden_dim)?
    } else {
        embd_vocab_rows
    };
    validate_1d_scale_if_present(weights, "output_scale.weight", lm_vocab_rows)
}

fn validate_layer_matrix(
    recipe: &DoryRecipe,
    weights: &dyn ModelWeights,
    name: &str,
    rows: usize,
    cols: usize,
) -> Result<(), K3Error> {
    let view = weights.tensor(name)?;
    if !recipe.supports_quant(view.quant()) {
        return Err(K3Error::unsupported_tensor_quant(
            "dory",
            name,
            view.quant(),
        ));
    }
    if view.quant() == QuantType::NVFP4 {
        let _ = quant::resolve_nvfp4_global_scale(weights, view.name())?;
    }
    quant::validate_2d_dims(&view, rows, cols)
}

#[expect(
    clippy::too_many_arguments,
    reason = "per-layer dimension bounds check across attention and MLP projections"
)]
fn validate_physical_layer_weights(
    recipe: &DoryRecipe,
    phys_idx: u32,
    kind: DorySubLayerKind,
    weights: &dyn ModelWeights,
    hidden_dim: usize,
    q_dim: usize,
    kv_dim: usize,
    ffn_dim: usize,
) -> Result<(), K3Error> {
    validate_1d_scale_if_present(
        weights,
        &format!("blk.{phys_idx}.residual_alpha.weight"),
        hidden_dim,
    )?;

    match kind {
        DorySubLayerKind::SlidingAttention | DorySubLayerKind::FullAttention => {
            for (suffix, rows, cols) in [
                ("attn_q.weight", q_dim, hidden_dim),
                ("attn_k.weight", kv_dim, hidden_dim),
                ("attn_v.weight", kv_dim, hidden_dim),
                ("attn_gate.weight", q_dim, hidden_dim),
                ("attn_output.weight", hidden_dim, q_dim),
            ] {
                validate_layer_matrix(
                    recipe,
                    weights,
                    &format!("blk.{phys_idx}.{suffix}"),
                    rows,
                    cols,
                )?;
            }
            validate_1d_scale_if_present(
                weights,
                &format!("blk.{phys_idx}.attn_qk_scale.weight"),
                q_dim,
            )?;
            validate_1d_scale_if_present(
                weights,
                &format!("blk.{phys_idx}.attn_gate_scale.weight"),
                q_dim,
            )?;
        }
        DorySubLayerKind::Mlp => {
            for (suffix, rows, cols) in [
                ("ffn_gate.weight", ffn_dim, hidden_dim),
                ("ffn_up.weight", ffn_dim, hidden_dim),
                ("ffn_down.weight", hidden_dim, ffn_dim),
            ] {
                validate_layer_matrix(
                    recipe,
                    weights,
                    &format!("blk.{phys_idx}.{suffix}"),
                    rows,
                    cols,
                )?;
            }
            validate_1d_scale_if_present(
                weights,
                &format!("blk.{phys_idx}.ffn_gate_scale.weight"),
                ffn_dim,
            )?;
            validate_1d_scale_if_present(
                weights,
                &format!("blk.{phys_idx}.ffn_up_scale.weight"),
                ffn_dim,
            )?;
        }
    }
    Ok(())
}

fn populate_dory_logits(
    recipe: &DoryRecipe,
    hidden: &[f32],
    logits: &mut [f32],
    weights: &dyn ModelWeights,
    cache: Option<&DoryPhysicalCache>,
) -> Result<(), K3Error> {
    let m1_bytes = quant::m1_act_scratch_bytes(hidden.len());
    let req = align_scratch_slot_bytes(m1_bytes)?;
    let mut ws = ScratchWorkspace::new(req)?;
    let scope = ws.scope();
    let act_scratch = if m1_bytes > 0 {
        scope.alloc_u8(m1_bytes)?
    } else {
        &mut []
    };
    let workers = quant::effective_worker_count(recipe.worker_partitions);
    populate_dory_logits_with_scratch(recipe, hidden, logits, weights, cache, act_scratch, workers)
}

fn populate_dory_logits_with_scratch(
    recipe: &DoryRecipe,
    hidden: &[f32],
    logits: &mut [f32],
    weights: &dyn ModelWeights,
    cache: Option<&DoryPhysicalCache>,
    act_q8_0: &mut [u8],
    workers: usize,
) -> Result<(), K3Error> {
    if hidden.is_empty() {
        return Err(K3Error::CapabilityMismatch {
            architecture: "dory".to_owned(),
            reason: "Dory final hidden state must not be empty".to_owned(),
        });
    }
    if logits.is_empty() {
        if weights.tensor_count() == 0 {
            return Ok(());
        }
        return Err(K3Error::TensorBoundsError {
            tensor_name: "logits".to_owned(),
            offset: 0,
            byte_len: 0,
            buffer_len: 0,
            reason: "logits output buffer must not be empty".to_owned(),
        });
    }

    let lm_head = match cache.map(DoryPhysicalCache::has_output_weight) {
        Some(true) => Some(weights.tensor("output.weight")?),
        Some(false) => Some(weights.tensor("token_embd.weight")?),
        None if weights.contains_tensor("output.weight") => Some(weights.tensor("output.weight")?),
        None if weights.contains_tensor("token_embd.weight") => {
            // Tied LM head fallback when output.weight is omitted in GGUF.
            Some(weights.tensor("token_embd.weight")?)
        }
        None if weights.tensor_count() == 0 => None,
        None => return Err(weights.tensor("output.weight").unwrap_err()),
    };

    let Some(lm_w) = lm_head else {
        for (i, slot) in logits.iter_mut().enumerate() {
            *slot = hidden[i % hidden.len()];
        }
        return Ok(());
    };

    let (vocab_rows, _) = quant::resolve_2d_dims(&lm_w, hidden.len())?;
    let proj_len = logits.len().min(vocab_rows);
    let nvfp4_scale = if lm_w.quant() == QuantType::NVFP4 {
        if let Some(c) = cache {
            c.lm_head_nvfp4_scale()
        } else {
            quant::resolve_nvfp4_global_scale(weights, lm_w.name())?
        }
    } else {
        1.0_f32
    };
    let matrix = quant::RawWeightMatrix::from_tensor_view_scaled(
        &lm_w,
        vocab_rows,
        hidden.len(),
        nvfp4_scale,
    )?;
    let act = quant::prepare_m1_activation(hidden, lm_w.quant(), act_q8_0)?;
    quant::project_raw_rows_partitioned(&mut logits[..proj_len], matrix, &act, workers)?;
    if proj_len < logits.len() {
        logits[proj_len..].fill(0.0);
    }

    let init_std = recipe.init_std.max(1e-6);
    let output_scale = cache.and_then(DoryPhysicalCache::output_scale);
    if let Some(scale) = output_scale {
        let scale_slice = scale.as_slice();
        if scale_slice.len() != vocab_rows {
            return Err(K3Error::TensorBoundsError {
                tensor_name: "output_scale.weight".to_owned(),
                offset: 0,
                byte_len: scale_slice.len(),
                buffer_len: vocab_rows,
                reason: format!(
                    "pre-decoded output_scale length {} does not match lm_head vocab rows {}",
                    scale_slice.len(),
                    vocab_rows
                ),
            });
        }
        let extra = recipe.logit_scale.unwrap_or(1.0);
        for (slot, &s) in logits[..proj_len]
            .iter_mut()
            .zip(scale_slice[..proj_len].iter())
        {
            *slot *= (s / init_std) * extra;
        }
    } else {
        #[expect(
            clippy::cast_precision_loss,
            reason = "hidden dimension fits cleanly in f32"
        )]
        let scale = recipe
            .logit_scale
            .unwrap_or_else(|| 1.0_f32 / (hidden.len() as f32).sqrt());
        for slot in &mut logits[..proj_len] {
            *slot *= scale;
        }
    }
    Ok(())
}
