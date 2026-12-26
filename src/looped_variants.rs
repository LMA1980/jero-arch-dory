//! Depth-recurrent looped Transformer architecture recipes for `ricursive` and `domynedge`.
//!
//! Both recipes implement [`ArchRecipe`] over a three-segment physical-to-virtual schedule
//! (`n_input + n_recurrent * n_loops + n_output`), supporting:
//! - Configurable recurrent loop depth (`1..=8`, covering `1..=4` and extended budgets) with
//!   `per_loop` and `last_loop` KV cache sharing modes ([`DoryKvCacheMode`]).
//! - GGUF (`ricursive.*` / `domynedge.*`) and `SafeTensors` (`config_json` and flat `__metadata__`)
//!   hydration with strict fail-closed validation.
//! - Direct zero-copy quantized streaming via [`DoryCachedWeight`] across `F32`, `F16`, `BF16`,
//!   `Q4_0`, `Q5_0`, `Q8_0`, `Q4_K_M`, `Q5_K`, `Q6_K`, `NVFP4` (with optional
//!   `<tensor>.weight_scale_2`), `MXFP8`, and feature-gated `Q2_K`/`Q3_K`/`Q4_1`/`Q5_1`/`IQ*`.
//! - `RicursiveRecipe`: input-feature re-injection (`cur += input_mix_scale * input_h`) at each
//!   recurrent loop re-entry (`k > 0`).
//! - `DomynEdgeRecipe`: edge-oriented looped recurrence with optional sliding-window attention
//!   and damped loop residual blending (`state = loop_entry + loop_residual_scale * (cur - loop_entry)`).

use std::collections::BTreeMap;
use std::sync::Arc;

use jero_core::{
    ArchRecipe, ExecutionContext, GgufFile, K3Error, KvCacheView, KvGeometry, ModelMetadata,
    ModelWeights, QuantType, SafeTensorsFile, TensorView,
};

use crate::dory2::{
    JsonValue, json_opt_f32, json_opt_str, json_opt_u32, parse_json_object, rmsnorm_rows, silu_f32,
};
use crate::physical_cache::{AlignedF32Vec, DoryCachedWeight};
use crate::quant;
use crate::recipe::{DoryKvCacheMode, DoryRecipe, apply_neox_rope};

/// Default `RMSNorm` epsilon for `RicursiveRecipe`.
pub const RICURSIVE_DEFAULT_RMS_EPS: f32 = 1.0e-5;
/// Default `RoPE` frequency base for `RicursiveRecipe`.
pub const RICURSIVE_DEFAULT_ROPE_THETA: f32 = 10_000.0;
/// Default vocabulary size for `RicursiveRecipe`.
pub const RICURSIVE_DEFAULT_VOCAB_SIZE: usize = 32_000;
/// Maximum supported recurrent loop count for `RicursiveRecipe` (`1..=8`).
pub const RICURSIVE_MAX_LOOPS: u32 = 8;

/// Default `RMSNorm` epsilon for `DomynEdgeRecipe`.
pub const DOMYNEDGE_DEFAULT_RMS_EPS: f32 = 1.0e-5;
/// Default `RoPE` frequency base for `DomynEdgeRecipe`.
pub const DOMYNEDGE_DEFAULT_ROPE_THETA: f32 = 10_000.0;
/// Default vocabulary size for `DomynEdgeRecipe`.
pub const DOMYNEDGE_DEFAULT_VOCAB_SIZE: usize = 32_000;
/// Default sliding-window span for `DomynEdgeRecipe` attention layers.
pub const DOMYNEDGE_DEFAULT_SLIDING_WINDOW: u32 = 512;
/// Maximum supported recurrent loop count for `DomynEdgeRecipe` (`1..=8`).
pub const DOMYNEDGE_MAX_LOOPS: u32 = 8;

/// Shared opaque load-time physical weight cache for [`RicursiveRecipe`] and [`DomynEdgeRecipe`].
#[derive(Debug, Clone)]
pub struct LoopedVariantCache {
    inner: Arc<VariantModelCache>,
}

impl LoopedVariantCache {
    /// Returns the number of physical transformer blocks stored inside this cache.
    #[must_use]
    pub fn physical_layer_count(&self) -> usize {
        self.inner.layers.len()
    }

    /// Returns the architecture tag this cache was validated against (`"ricursive"` or `"domynedge"`).
    #[must_use]
    pub fn architecture_id(&self) -> &'static str {
        self.inner.arch
    }
}

#[derive(Debug, Clone, Copy)]
struct VariantSpec {
    arch: &'static str,
    n_input_layers: u32,
    n_recurrent_layers: u32,
    n_output_layers: u32,
    n_loops: u32,
    max_loops: u32,
    hidden_dim: u32,
    ffn_dim: u32,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    vocab_size: usize,
    rms_norm_eps: f32,
    rope_theta: f32,
    sliding_window: Option<u32>,
    kv_cache_mode: DoryKvCacheMode,
    input_mix_scale: f32,
    loop_residual_scale: f32,
}

impl VariantSpec {
    const fn physical_layer_count(self) -> u32 {
        self.n_input_layers
            .saturating_add(self.n_recurrent_layers)
            .saturating_add(self.n_output_layers)
    }

    const fn virtual_layer_count(self) -> u32 {
        self.n_input_layers
            .saturating_add(self.n_recurrent_layers.saturating_mul(self.n_loops))
            .saturating_add(self.n_output_layers)
    }

    const fn kv_layer_count(self) -> u32 {
        match self.kv_cache_mode {
            DoryKvCacheMode::PerLoop => self.virtual_layer_count(),
            DoryKvCacheMode::LastLoop => self.physical_layer_count(),
        }
    }

    fn virtual_to_physical_layer(self, virtual_idx: u32) -> Result<u32, K3Error> {
        let total = self.virtual_layer_count();
        if virtual_idx >= total {
            return Err(K3Error::CapabilityMismatch {
                architecture: self.arch.to_owned(),
                reason: format!("virtual layer index {virtual_idx} out of bounds (total={total})"),
            });
        }
        if virtual_idx < self.n_input_layers {
            return Ok(virtual_idx);
        }
        let rec_span = self.n_recurrent_layers.saturating_mul(self.n_loops);
        let rec_end = self.n_input_layers.saturating_add(rec_span);
        if virtual_idx < rec_end {
            let offset = (virtual_idx - self.n_input_layers) % self.n_recurrent_layers;
            Ok(self.n_input_layers + offset)
        } else {
            Ok(self.n_input_layers + self.n_recurrent_layers + (virtual_idx - rec_end))
        }
    }

    fn virtual_to_cache_layer(self, virtual_idx: u32) -> Result<u32, K3Error> {
        let physical = self.virtual_to_physical_layer(virtual_idx)?;
        match self.kv_cache_mode {
            DoryKvCacheMode::PerLoop => Ok(virtual_idx),
            DoryKvCacheMode::LastLoop => Ok(physical),
        }
    }

    fn validate_hyperparams(self) -> Result<(), K3Error> {
        if self.n_recurrent_layers == 0 {
            return Err(K3Error::CapabilityMismatch {
                architecture: self.arch.to_owned(),
                reason: format!("{}.recurrent_layer_count must be > 0", self.arch),
            });
        }
        if self.n_loops == 0 || self.n_loops > self.max_loops {
            return Err(K3Error::CapabilityMismatch {
                architecture: self.arch.to_owned(),
                reason: format!(
                    "{}.num_loops must be in 1..={}, got {}",
                    self.arch, self.max_loops, self.n_loops
                ),
            });
        }
        self.n_input_layers
            .checked_add(self.n_recurrent_layers)
            .and_then(|s| s.checked_add(self.n_output_layers))
            .ok_or_else(|| K3Error::CapabilityMismatch {
                architecture: self.arch.to_owned(),
                reason: "physical layer count overflow".to_owned(),
            })?;
        self.n_recurrent_layers
            .checked_mul(self.n_loops)
            .and_then(|r| r.checked_add(self.n_input_layers))
            .and_then(|s| s.checked_add(self.n_output_layers))
            .ok_or_else(|| K3Error::CapabilityMismatch {
                architecture: self.arch.to_owned(),
                reason: "virtual layer count overflow".to_owned(),
            })?;
        if self.hidden_dim < 2 || self.hidden_dim % 2 != 0 || self.ffn_dim == 0 {
            return Err(K3Error::CapabilityMismatch {
                architecture: self.arch.to_owned(),
                reason: "hidden_dim must be positive and even and ffn_dim must be > 0".to_owned(),
            });
        }
        if self.num_heads == 0
            || self.num_kv_heads == 0
            || self.num_heads % self.num_kv_heads != 0
            || self.head_dim < 2
            || self.head_dim % 2 != 0
        {
            return Err(K3Error::CapabilityMismatch {
                architecture: self.arch.to_owned(),
                reason: "invalid GQA head counts or head_dim".to_owned(),
            });
        }
        if self.vocab_size == 0 {
            return Err(K3Error::CapabilityMismatch {
                architecture: self.arch.to_owned(),
                reason: "vocab_size must be > 0".to_owned(),
            });
        }
        if !self.rms_norm_eps.is_finite()
            || self.rms_norm_eps <= 0.0
            || !self.rope_theta.is_finite()
            || self.rope_theta <= 0.0
        {
            return Err(K3Error::CapabilityMismatch {
                architecture: self.arch.to_owned(),
                reason: "rms_norm_eps and rope_theta must be positive and finite".to_owned(),
            });
        }
        if let Some(sw) = self.sliding_window {
            if sw == 0 {
                return Err(K3Error::CapabilityMismatch {
                    architecture: self.arch.to_owned(),
                    reason: "sliding_window must be >= 1 when enabled".to_owned(),
                });
            }
        }
        if !self.input_mix_scale.is_finite() || self.input_mix_scale < 0.0 {
            return Err(K3Error::CapabilityMismatch {
                architecture: self.arch.to_owned(),
                reason: "input_mix_scale must be finite and non-negative".to_owned(),
            });
        }
        if !self.loop_residual_scale.is_finite() || self.loop_residual_scale <= 0.0 {
            return Err(K3Error::CapabilityMismatch {
                architecture: self.arch.to_owned(),
                reason: "loop_residual_scale must be finite and positive".to_owned(),
            });
        }
        Ok(())
    }

    fn kv_geometry(self, seq_capacity: usize) -> Result<KvGeometry, K3Error> {
        self.validate_hyperparams()?;
        if seq_capacity == 0 {
            return Err(K3Error::CapabilityMismatch {
                architecture: self.arch.to_owned(),
                reason: "KV cache seq_capacity must be > 0".to_owned(),
            });
        }
        let n_kv_layers = self.kv_layer_count() as usize;
        let num_kv_heads = self.num_kv_heads as usize;
        let head_dim = self.head_dim as usize;
        let total = n_kv_layers
            .checked_mul(2)
            .and_then(|v| v.checked_mul(seq_capacity))
            .and_then(|v| v.checked_mul(num_kv_heads))
            .and_then(|v| v.checked_mul(head_dim))
            .ok_or_else(|| K3Error::CapabilityMismatch {
                architecture: self.arch.to_owned(),
                reason: "KV cache element count overflow".to_owned(),
            })?;
        let _ = total;
        KvGeometry::new(
            n_kv_layers,
            num_kv_heads,
            head_dim,
            seq_capacity,
            self.sliding_window.map(|w| w as usize),
        )
    }
}

/// Depth-recurrent looped Transformer recipe for `general.architecture = "ricursive"`.
///
/// Executes prelude layers (`0..n_input_layers`), repeats shared core layers
/// (`n_input_layers..n_input_layers + n_recurrent_layers`) `n_loops` times with prelude feature
/// re-injection (`cur += input_mix_scale * input_h` on re-entry `k > 0`), and finishes with coda
/// layers (`n_output_layers`).
#[derive(Debug, Clone)]
pub struct RicursiveRecipe {
    /// Number of physical input prelude layers (`ricursive.input_layer_count`).
    pub n_input_layers: u32,
    /// Number of shared physical recurrent core layers (`ricursive.recurrent_layer_count`).
    pub n_recurrent_layers: u32,
    /// Number of physical output coda layers (`ricursive.output_layer_count`).
    pub n_output_layers: u32,
    /// Number of recurrent loop passes (`ricursive.num_loops`, `1..=RICURSIVE_MAX_LOOPS`).
    pub n_loops: u32,
    /// Embedding dimension (`ricursive.embedding_length`).
    pub hidden_dim: u32,
    /// `SwiGLU` feed-forward intermediate dimension (`ricursive.feed_forward_length`).
    pub ffn_dim: u32,
    /// Number of query attention heads (`ricursive.attention.head_count`).
    pub num_heads: u32,
    /// Number of key/value attention heads (`ricursive.attention.head_count_kv`).
    pub num_kv_heads: u32,
    /// Per-head key/value dimension (`ricursive.attention.key_length`).
    pub head_dim: u32,
    /// Vocabulary size (`ricursive.vocab_size`).
    pub vocab_size: usize,
    /// `RMSNorm` epsilon (`ricursive.attention.layer_norm_rms_epsilon`).
    pub rms_norm_eps: f32,
    /// `NeoX` `RoPE` base frequency (`ricursive.rope.freq_base`).
    pub rope_theta: f32,
    /// KV cache allocation mode across recurrent loops (`per_loop` or `last_loop`).
    pub kv_cache_mode: DoryKvCacheMode,
    /// Scale factor for input feature re-injection at each recurrent loop re-entry (`k > 0`).
    pub input_mix_scale: f32,
    physical_cache: Option<Arc<VariantModelCache>>,
}

impl PartialEq for RicursiveRecipe {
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
            && self.vocab_size == other.vocab_size
            && self.rms_norm_eps == other.rms_norm_eps
            && self.rope_theta == other.rope_theta
            && self.kv_cache_mode == other.kv_cache_mode
            && self.input_mix_scale == other.input_mix_scale
    }
}

impl Default for RicursiveRecipe {
    fn default() -> Self {
        Self::new()
    }
}

impl RicursiveRecipe {
    /// Creates a [`RicursiveRecipe`] initialized with compact depth-recurrent defaults.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            n_input_layers: 2,
            n_recurrent_layers: 4,
            n_output_layers: 2,
            n_loops: 2,
            hidden_dim: 256,
            ffn_dim: 768,
            num_heads: 8,
            num_kv_heads: 4,
            head_dim: 32,
            vocab_size: RICURSIVE_DEFAULT_VOCAB_SIZE,
            rms_norm_eps: RICURSIVE_DEFAULT_RMS_EPS,
            rope_theta: RICURSIVE_DEFAULT_ROPE_THETA,
            kv_cache_mode: DoryKvCacheMode::PerLoop,
            input_mix_scale: 0.5,
            physical_cache: None,
        }
    }

    const fn as_spec(&self) -> VariantSpec {
        VariantSpec {
            arch: "ricursive",
            n_input_layers: self.n_input_layers,
            n_recurrent_layers: self.n_recurrent_layers,
            n_output_layers: self.n_output_layers,
            n_loops: self.n_loops,
            max_loops: RICURSIVE_MAX_LOOPS,
            hidden_dim: self.hidden_dim,
            ffn_dim: self.ffn_dim,
            num_heads: self.num_heads,
            num_kv_heads: self.num_kv_heads,
            head_dim: self.head_dim,
            vocab_size: self.vocab_size,
            rms_norm_eps: self.rms_norm_eps,
            rope_theta: self.rope_theta,
            sliding_window: None,
            kv_cache_mode: self.kv_cache_mode,
            input_mix_scale: self.input_mix_scale,
            loop_residual_scale: 1.0,
        }
    }

    /// Returns `true` when `quant` is supported by `ricursive` streaming and dense kernels.
    #[must_use]
    pub const fn is_supported_quant(quant: QuantType) -> bool {
        DoryRecipe::is_supported_quant(quant)
    }

    /// Returns a copy with `n_loops` set in `1..=RICURSIVE_MAX_LOOPS`.
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] if `n_loops == 0` or `n_loops > RICURSIVE_MAX_LOOPS`.
    pub fn with_loops(mut self, n_loops: u32) -> Result<Self, K3Error> {
        if n_loops == 0 || n_loops > RICURSIVE_MAX_LOOPS {
            return Err(K3Error::CapabilityMismatch {
                architecture: "ricursive".to_owned(),
                reason: format!(
                    "ricursive.num_loops must be in 1..={RICURSIVE_MAX_LOOPS}, got {n_loops}"
                ),
            });
        }
        self.n_loops = n_loops;
        Ok(self)
    }

    /// Returns a copy with an explicit [`DoryKvCacheMode`].
    #[must_use]
    pub const fn with_kv_cache_mode(mut self, mode: DoryKvCacheMode) -> Self {
        self.kv_cache_mode = mode;
        self
    }

    /// Returns a copy with an explicit loop re-injection `input_mix_scale` (`>= 0.0`, finite).
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] if `scale` is non-finite or negative.
    pub fn with_input_mix_scale(mut self, scale: f32) -> Result<Self, K3Error> {
        if !scale.is_finite() || scale < 0.0 {
            return Err(K3Error::CapabilityMismatch {
                architecture: "ricursive".to_owned(),
                reason: format!("ricursive.input_mix_scale must be finite and >= 0.0, got {scale}"),
            });
        }
        self.input_mix_scale = scale;
        Ok(self)
    }

    /// Builds a reusable load-time [`LoopedVariantCache`] for `weights`.
    ///
    /// # Errors
    /// Returns [`K3Error`] if hyperparameters, tensor dimensions, quant formats, or `NVFP4` scales fail validation.
    pub fn build_physical_cache(
        &self,
        weights: &dyn ModelWeights,
    ) -> Result<LoopedVariantCache, K3Error> {
        let spec = self.as_spec();
        spec.validate_hyperparams()?;
        let built = build_variant_cache(spec, weights)?;
        Ok(LoopedVariantCache {
            inner: Arc::new(built),
        })
    }

    /// Attaches a pre-built [`LoopedVariantCache`] matching `"ricursive"`.
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] if `cache` belongs to another architecture.
    pub fn with_physical_cache(mut self, cache: LoopedVariantCache) -> Result<Self, K3Error> {
        if cache.architecture_id() != "ricursive" {
            return Err(K3Error::CapabilityMismatch {
                architecture: "ricursive".to_owned(),
                reason: format!(
                    "expected 'ricursive' cache, got '{}'",
                    cache.architecture_id()
                ),
            });
        }
        self.physical_cache = Some(cache.inner);
        Ok(self)
    }

    /// Total physical layer count (`n_input + n_recurrent + n_output`).
    #[must_use]
    pub const fn physical_layer_count(&self) -> u32 {
        self.as_spec().physical_layer_count()
    }

    /// Total virtual execution layer count (`n_input + n_recurrent * n_loops + n_output`).
    #[must_use]
    pub const fn virtual_layer_count(&self) -> u32 {
        self.as_spec().virtual_layer_count()
    }

    /// Number of allocated KV cache layers honoring [`DoryKvCacheMode`].
    #[must_use]
    pub const fn kv_layer_count(&self) -> u32 {
        self.as_spec().kv_layer_count()
    }

    /// Maps a virtual execution layer index to its physical layer index.
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] if `virtual_idx >= virtual_layer_count()`.
    pub fn virtual_to_physical_layer(&self, virtual_idx: u32) -> Result<u32, K3Error> {
        self.as_spec().virtual_to_physical_layer(virtual_idx)
    }

    /// Maps a virtual execution layer index to its KV cache layer index.
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] if `virtual_idx >= virtual_layer_count()`.
    pub fn virtual_to_cache_layer(&self, virtual_idx: u32) -> Result<u32, K3Error> {
        self.as_spec().virtual_to_cache_layer(virtual_idx)
    }

    /// Builds the [`KvGeometry`] for `seq_capacity`.
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] on invalid hyperparameters, zero capacity, or overflow.
    pub fn kv_geometry(&self, seq_capacity: usize) -> Result<KvGeometry, K3Error> {
        self.as_spec().kv_geometry(seq_capacity)
    }

    /// Validates all `ricursive` hyperparameters fail-closed.
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] on invalid dimensions, loop counts, or scalars.
    pub fn validate_hyperparams(&self) -> Result<(), K3Error> {
        self.as_spec().validate_hyperparams()
    }

    /// Hydrates a [`RicursiveRecipe`] from generic [`ModelMetadata`].
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] if architecture is not `"ricursive"` or values are invalid.
    pub fn from_metadata(metadata: &ModelMetadata) -> Result<Self, K3Error> {
        let mut recipe = Self::new();
        let mut spec = recipe.as_spec();
        apply_common_metadata(&mut spec, metadata, false)?;
        recipe.apply_spec(spec);
        recipe.validate_hyperparams()?;
        Ok(recipe)
    }

    /// Hydrates a [`RicursiveRecipe`] from a parsed [`GgufFile`] (`ricursive.*` metadata keys).
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] on wrong architecture, malformed key types, or invalid bounds.
    pub fn from_gguf(gguf: &GgufFile<'_>) -> Result<Self, K3Error> {
        let mut recipe = Self::new();
        let mut spec = recipe.as_spec();
        apply_common_gguf(&mut spec, gguf, false)?;
        if let Some(v) = read_arch_f32(gguf, "ricursive", "ricursive.input_mix_scale")? {
            spec.input_mix_scale = v;
        }
        recipe.apply_spec(spec);
        recipe.validate_hyperparams()?;
        Ok(recipe)
    }

    /// Hydrates a [`RicursiveRecipe`] from a Hugging Face `config.json` document.
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] on malformed JSON, wrong `model_type`, or invalid fields.
    pub fn from_safetensors_config_json(json: &str) -> Result<Self, K3Error> {
        let mut recipe = Self::new();
        let mut spec = recipe.as_spec();
        let obj = parse_json_object(json).map_err(|e| retag_err("ricursive", e))?;
        apply_common_json(&mut spec, &obj, false)?;
        if let Some(v) =
            json_opt_f32(&obj, "input_mix_scale").map_err(|e| retag_err("ricursive", e))?
        {
            spec.input_mix_scale = v;
        }
        recipe.apply_spec(spec);
        recipe.validate_hyperparams()?;
        Ok(recipe)
    }

    /// Hydrates a [`RicursiveRecipe`] from a [`SafeTensorsFile`] (`config_json` or flat `__metadata__`).
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] on wrong architecture or invalid metadata fields.
    pub fn from_safetensors(sf: &SafeTensorsFile<'_>) -> Result<Self, K3Error> {
        let arch = sf.architecture();
        if arch != "ricursive" && arch != "unknown" {
            return Err(K3Error::CapabilityMismatch {
                architecture: arch.to_owned(),
                reason: format!(
                    "RicursiveRecipe expects SafeTensors architecture 'ricursive', got '{arch}'"
                ),
            });
        }
        if let Some(cfg_json) = sf.metadata_value("config_json") {
            return Self::from_safetensors_config_json(cfg_json);
        }
        let mut recipe = Self::new();
        let mut spec = recipe.as_spec();
        apply_common_safetensors_meta(&mut spec, sf, false)?;
        if let Some(v) = parse_meta_f32(
            sf.custom_metadata(),
            "ricursive",
            &["ricursive.input_mix_scale", "input_mix_scale"],
        )? {
            spec.input_mix_scale = v;
        }
        recipe.apply_spec(spec);
        recipe.validate_hyperparams()?;
        Ok(recipe)
    }

    fn apply_spec(&mut self, spec: VariantSpec) {
        self.n_input_layers = spec.n_input_layers;
        self.n_recurrent_layers = spec.n_recurrent_layers;
        self.n_output_layers = spec.n_output_layers;
        self.n_loops = spec.n_loops;
        self.hidden_dim = spec.hidden_dim;
        self.ffn_dim = spec.ffn_dim;
        self.num_heads = spec.num_heads;
        self.num_kv_heads = spec.num_kv_heads;
        self.head_dim = spec.head_dim;
        self.vocab_size = spec.vocab_size;
        self.rms_norm_eps = spec.rms_norm_eps;
        self.rope_theta = spec.rope_theta;
        self.kv_cache_mode = spec.kv_cache_mode;
        self.input_mix_scale = spec.input_mix_scale;
    }
}

impl ArchRecipe for RicursiveRecipe {
    fn architecture_id(&self) -> &'static str {
        "ricursive"
    }

    fn recipe_version(&self) -> &'static str {
        "1.0.0"
    }

    fn target_layouts(&self) -> &'static [&'static str] {
        &["native", "ime_tile_8x16"]
    }

    fn requires_kv_cache(&self) -> bool {
        true
    }

    fn supports_quant(&self, quant: QuantType) -> bool {
        Self::is_supported_quant(quant)
    }

    fn validate_model(
        &self,
        metadata: &ModelMetadata,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        validate_variant_model(self.as_spec(), metadata, weights)
    }

    fn prefill_step(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        prefill_variant(self.as_spec(), self.physical_cache.as_deref(), ctx, weights)
    }

    fn decode_step(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        decode_variant(self.as_spec(), self.physical_cache.as_deref(), ctx, weights)
    }
}

/// Depth-recurrent looped edge Transformer recipe for `general.architecture = "domynedge"`.
///
/// Supports optional sliding-window causal attention and damped recurrent residual updates
/// (`cur = loop_entry + loop_residual_scale * (cur - loop_entry)`) across `n_loops` passes.
#[derive(Debug, Clone)]
pub struct DomynEdgeRecipe {
    /// Number of physical input prelude layers (`domynedge.input_layer_count`).
    pub n_input_layers: u32,
    /// Number of shared physical recurrent core layers (`domynedge.recurrent_layer_count`).
    pub n_recurrent_layers: u32,
    /// Number of physical output coda layers (`domynedge.output_layer_count`).
    pub n_output_layers: u32,
    /// Number of recurrent loop passes (`domynedge.num_loops`, `1..=DOMYNEDGE_MAX_LOOPS`).
    pub n_loops: u32,
    /// Embedding dimension (`domynedge.embedding_length`).
    pub hidden_dim: u32,
    /// `SwiGLU` feed-forward intermediate dimension (`domynedge.feed_forward_length`).
    pub ffn_dim: u32,
    /// Number of query attention heads (`domynedge.attention.head_count`).
    pub num_heads: u32,
    /// Number of key/value attention heads (`domynedge.attention.head_count_kv`).
    pub num_kv_heads: u32,
    /// Per-head key/value dimension (`domynedge.attention.key_length`).
    pub head_dim: u32,
    /// Vocabulary size (`domynedge.vocab_size`).
    pub vocab_size: usize,
    /// `RMSNorm` epsilon (`domynedge.attention.layer_norm_rms_epsilon`).
    pub rms_norm_eps: f32,
    /// `NeoX` `RoPE` base frequency (`domynedge.rope.freq_base`).
    pub rope_theta: f32,
    /// Optional sliding-window span (`domynedge.attention.sliding_window`; `None` = full causal).
    pub sliding_window: Option<u32>,
    /// KV cache allocation mode across recurrent loops (`per_loop` or `last_loop`).
    pub kv_cache_mode: DoryKvCacheMode,
    /// Residual blending factor applied after each recurrent core pass (`> 0.0`, finite).
    pub loop_residual_scale: f32,
    physical_cache: Option<Arc<VariantModelCache>>,
}

impl PartialEq for DomynEdgeRecipe {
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
            && self.vocab_size == other.vocab_size
            && self.rms_norm_eps == other.rms_norm_eps
            && self.rope_theta == other.rope_theta
            && self.sliding_window == other.sliding_window
            && self.kv_cache_mode == other.kv_cache_mode
            && self.loop_residual_scale == other.loop_residual_scale
    }
}

impl Default for DomynEdgeRecipe {
    fn default() -> Self {
        Self::new()
    }
}

impl DomynEdgeRecipe {
    /// Creates a [`DomynEdgeRecipe`] initialized with edge-optimized looped defaults.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            n_input_layers: 2,
            n_recurrent_layers: 4,
            n_output_layers: 2,
            n_loops: 2,
            hidden_dim: 256,
            ffn_dim: 768,
            num_heads: 8,
            num_kv_heads: 4,
            head_dim: 32,
            vocab_size: DOMYNEDGE_DEFAULT_VOCAB_SIZE,
            rms_norm_eps: DOMYNEDGE_DEFAULT_RMS_EPS,
            rope_theta: DOMYNEDGE_DEFAULT_ROPE_THETA,
            sliding_window: Some(DOMYNEDGE_DEFAULT_SLIDING_WINDOW),
            kv_cache_mode: DoryKvCacheMode::PerLoop,
            loop_residual_scale: 1.0,
            physical_cache: None,
        }
    }

    const fn as_spec(&self) -> VariantSpec {
        VariantSpec {
            arch: "domynedge",
            n_input_layers: self.n_input_layers,
            n_recurrent_layers: self.n_recurrent_layers,
            n_output_layers: self.n_output_layers,
            n_loops: self.n_loops,
            max_loops: DOMYNEDGE_MAX_LOOPS,
            hidden_dim: self.hidden_dim,
            ffn_dim: self.ffn_dim,
            num_heads: self.num_heads,
            num_kv_heads: self.num_kv_heads,
            head_dim: self.head_dim,
            vocab_size: self.vocab_size,
            rms_norm_eps: self.rms_norm_eps,
            rope_theta: self.rope_theta,
            sliding_window: self.sliding_window,
            kv_cache_mode: self.kv_cache_mode,
            input_mix_scale: 0.0,
            loop_residual_scale: self.loop_residual_scale,
        }
    }

    /// Returns `true` when `quant` is supported by `domynedge` streaming and dense kernels.
    #[must_use]
    pub const fn is_supported_quant(quant: QuantType) -> bool {
        DoryRecipe::is_supported_quant(quant)
    }

    /// Returns a copy with `n_loops` set in `1..=DOMYNEDGE_MAX_LOOPS`.
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] if `n_loops == 0` or `n_loops > DOMYNEDGE_MAX_LOOPS`.
    pub fn with_loops(mut self, n_loops: u32) -> Result<Self, K3Error> {
        if n_loops == 0 || n_loops > DOMYNEDGE_MAX_LOOPS {
            return Err(K3Error::CapabilityMismatch {
                architecture: "domynedge".to_owned(),
                reason: format!(
                    "domynedge.num_loops must be in 1..={DOMYNEDGE_MAX_LOOPS}, got {n_loops}"
                ),
            });
        }
        self.n_loops = n_loops;
        Ok(self)
    }

    /// Returns a copy with an explicit [`DoryKvCacheMode`].
    #[must_use]
    pub const fn with_kv_cache_mode(mut self, mode: DoryKvCacheMode) -> Self {
        self.kv_cache_mode = mode;
        self
    }

    /// Returns a copy with an explicit sliding-window span (`None` disables windowing).
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] if `window == Some(0)`.
    pub fn with_sliding_window(mut self, window: Option<u32>) -> Result<Self, K3Error> {
        if window == Some(0) {
            return Err(K3Error::CapabilityMismatch {
                architecture: "domynedge".to_owned(),
                reason: "domynedge.attention.sliding_window must be >= 1 when set".to_owned(),
            });
        }
        self.sliding_window = window;
        Ok(self)
    }

    /// Returns a copy with an explicit residual damping factor (`> 0.0`, finite).
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] if `scale` is non-finite or `<= 0.0`.
    pub fn with_loop_residual_scale(mut self, scale: f32) -> Result<Self, K3Error> {
        if !scale.is_finite() || scale <= 0.0 {
            return Err(K3Error::CapabilityMismatch {
                architecture: "domynedge".to_owned(),
                reason: format!(
                    "domynedge.loop_residual_scale must be finite and > 0.0, got {scale}"
                ),
            });
        }
        self.loop_residual_scale = scale;
        Ok(self)
    }

    /// Builds a reusable load-time [`LoopedVariantCache`] for `weights`.
    ///
    /// # Errors
    /// Returns [`K3Error`] if hyperparameters, tensor dimensions, quant formats, or `NVFP4` scales fail validation.
    pub fn build_physical_cache(
        &self,
        weights: &dyn ModelWeights,
    ) -> Result<LoopedVariantCache, K3Error> {
        let spec = self.as_spec();
        spec.validate_hyperparams()?;
        let built = build_variant_cache(spec, weights)?;
        Ok(LoopedVariantCache {
            inner: Arc::new(built),
        })
    }

    /// Attaches a pre-built [`LoopedVariantCache`] matching `"domynedge"`.
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] if `cache` belongs to another architecture.
    pub fn with_physical_cache(mut self, cache: LoopedVariantCache) -> Result<Self, K3Error> {
        if cache.architecture_id() != "domynedge" {
            return Err(K3Error::CapabilityMismatch {
                architecture: "domynedge".to_owned(),
                reason: format!(
                    "expected 'domynedge' cache, got '{}'",
                    cache.architecture_id()
                ),
            });
        }
        self.physical_cache = Some(cache.inner);
        Ok(self)
    }

    /// Total physical layer count (`n_input + n_recurrent + n_output`).
    #[must_use]
    pub const fn physical_layer_count(&self) -> u32 {
        self.as_spec().physical_layer_count()
    }

    /// Total virtual execution layer count (`n_input + n_recurrent * n_loops + n_output`).
    #[must_use]
    pub const fn virtual_layer_count(&self) -> u32 {
        self.as_spec().virtual_layer_count()
    }

    /// Number of allocated KV cache layers honoring [`DoryKvCacheMode`].
    #[must_use]
    pub const fn kv_layer_count(&self) -> u32 {
        self.as_spec().kv_layer_count()
    }

    /// Maps a virtual execution layer index to its physical layer index.
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] if `virtual_idx >= virtual_layer_count()`.
    pub fn virtual_to_physical_layer(&self, virtual_idx: u32) -> Result<u32, K3Error> {
        self.as_spec().virtual_to_physical_layer(virtual_idx)
    }

    /// Maps a virtual execution layer index to its KV cache layer index.
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] if `virtual_idx >= virtual_layer_count()`.
    pub fn virtual_to_cache_layer(&self, virtual_idx: u32) -> Result<u32, K3Error> {
        self.as_spec().virtual_to_cache_layer(virtual_idx)
    }

    /// Builds the [`KvGeometry`] for `seq_capacity`.
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] on invalid hyperparameters, zero capacity, or overflow.
    pub fn kv_geometry(&self, seq_capacity: usize) -> Result<KvGeometry, K3Error> {
        self.as_spec().kv_geometry(seq_capacity)
    }

    /// Validates all `domynedge` hyperparameters fail-closed.
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] on invalid dimensions, loop counts, or scalars.
    pub fn validate_hyperparams(&self) -> Result<(), K3Error> {
        self.as_spec().validate_hyperparams()
    }

    /// Hydrates a [`DomynEdgeRecipe`] from generic [`ModelMetadata`].
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] if architecture is not `"domynedge"` or values are invalid.
    pub fn from_metadata(metadata: &ModelMetadata) -> Result<Self, K3Error> {
        let mut recipe = Self::new();
        let mut spec = recipe.as_spec();
        apply_common_metadata(&mut spec, metadata, true)?;
        recipe.apply_spec(spec);
        recipe.validate_hyperparams()?;
        Ok(recipe)
    }

    /// Hydrates a [`DomynEdgeRecipe`] from a parsed [`GgufFile`] (`domynedge.*` metadata keys).
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] on wrong architecture, malformed key types, or invalid bounds.
    pub fn from_gguf(gguf: &GgufFile<'_>) -> Result<Self, K3Error> {
        let mut recipe = Self::new();
        let mut spec = recipe.as_spec();
        apply_common_gguf(&mut spec, gguf, true)?;
        if let Some(v) = read_arch_f32(gguf, "domynedge", "domynedge.loop_residual_scale")? {
            spec.loop_residual_scale = v;
        }
        recipe.apply_spec(spec);
        recipe.validate_hyperparams()?;
        Ok(recipe)
    }

    /// Hydrates a [`DomynEdgeRecipe`] from a Hugging Face `config.json` document.
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] on malformed JSON, wrong `model_type`, or invalid fields.
    pub fn from_safetensors_config_json(json: &str) -> Result<Self, K3Error> {
        let mut recipe = Self::new();
        let mut spec = recipe.as_spec();
        let obj = parse_json_object(json).map_err(|e| retag_err("domynedge", e))?;
        apply_common_json(&mut spec, &obj, true)?;
        if let Some(v) =
            json_opt_f32(&obj, "loop_residual_scale").map_err(|e| retag_err("domynedge", e))?
        {
            spec.loop_residual_scale = v;
        }
        recipe.apply_spec(spec);
        recipe.validate_hyperparams()?;
        Ok(recipe)
    }

    /// Hydrates a [`DomynEdgeRecipe`] from a [`SafeTensorsFile`] (`config_json` or flat `__metadata__`).
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] on wrong architecture or invalid metadata fields.
    pub fn from_safetensors(sf: &SafeTensorsFile<'_>) -> Result<Self, K3Error> {
        let arch = sf.architecture();
        if arch != "domynedge" && arch != "unknown" {
            return Err(K3Error::CapabilityMismatch {
                architecture: arch.to_owned(),
                reason: format!(
                    "DomynEdgeRecipe expects SafeTensors architecture 'domynedge', got '{arch}'"
                ),
            });
        }
        if let Some(cfg_json) = sf.metadata_value("config_json") {
            return Self::from_safetensors_config_json(cfg_json);
        }
        let mut recipe = Self::new();
        let mut spec = recipe.as_spec();
        apply_common_safetensors_meta(&mut spec, sf, true)?;
        if let Some(v) = parse_meta_f32(
            sf.custom_metadata(),
            "domynedge",
            &["domynedge.loop_residual_scale", "loop_residual_scale"],
        )? {
            spec.loop_residual_scale = v;
        }
        recipe.apply_spec(spec);
        recipe.validate_hyperparams()?;
        Ok(recipe)
    }

    fn apply_spec(&mut self, spec: VariantSpec) {
        self.n_input_layers = spec.n_input_layers;
        self.n_recurrent_layers = spec.n_recurrent_layers;
        self.n_output_layers = spec.n_output_layers;
        self.n_loops = spec.n_loops;
        self.hidden_dim = spec.hidden_dim;
        self.ffn_dim = spec.ffn_dim;
        self.num_heads = spec.num_heads;
        self.num_kv_heads = spec.num_kv_heads;
        self.head_dim = spec.head_dim;
        self.vocab_size = spec.vocab_size;
        self.rms_norm_eps = spec.rms_norm_eps;
        self.rope_theta = spec.rope_theta;
        self.sliding_window = spec.sliding_window;
        self.kv_cache_mode = spec.kv_cache_mode;
        self.loop_residual_scale = spec.loop_residual_scale;
    }
}

impl ArchRecipe for DomynEdgeRecipe {
    fn architecture_id(&self) -> &'static str {
        "domynedge"
    }

    fn recipe_version(&self) -> &'static str {
        "1.0.0"
    }

    fn target_layouts(&self) -> &'static [&'static str] {
        &["native", "ime_tile_8x16"]
    }

    fn requires_kv_cache(&self) -> bool {
        true
    }

    fn supports_quant(&self, quant: QuantType) -> bool {
        Self::is_supported_quant(quant)
    }

    fn validate_model(
        &self,
        metadata: &ModelMetadata,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        validate_variant_model(self.as_spec(), metadata, weights)
    }

    fn prefill_step(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        prefill_variant(self.as_spec(), self.physical_cache.as_deref(), ctx, weights)
    }

    fn decode_step(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        decode_variant(self.as_spec(), self.physical_cache.as_deref(), ctx, weights)
    }
}

// ============================================================================
// Internal weight cache and depth-recurrent forward execution
// ============================================================================

#[derive(Debug, Clone)]
struct VariantLayerCache {
    attn_norm: AlignedF32Vec,
    wq: DoryCachedWeight,
    wk: DoryCachedWeight,
    wv: DoryCachedWeight,
    wo: DoryCachedWeight,
    q_norm: Option<AlignedF32Vec>,
    k_norm: Option<AlignedF32Vec>,
    ffn_norm: AlignedF32Vec,
    wgate: DoryCachedWeight,
    wup: DoryCachedWeight,
    wdown: DoryCachedWeight,
}

#[derive(Debug, Clone)]
struct VariantModelCache {
    arch: &'static str,
    token_embd_name: String,
    token_embd_nvfp4_scale: f32,
    output_norm: AlignedF32Vec,
    lm_head: DoryCachedWeight,
    layers: Vec<VariantLayerCache>,
}

fn find_tensor_any<'a>(weights: &'a dyn ModelWeights, names: &[&str]) -> Option<TensorView<'a>> {
    for &name in names {
        if let Ok(view) = weights.tensor(name) {
            return Some(view);
        }
    }
    None
}

fn require_tensor_any<'a>(
    arch: &str,
    weights: &'a dyn ModelWeights,
    names: &[&str],
) -> Result<TensorView<'a>, K3Error> {
    find_tensor_any(weights, names).ok_or_else(|| K3Error::TensorBoundsError {
        tensor_name: names.first().copied().unwrap_or("unknown").to_owned(),
        offset: 0,
        byte_len: 0,
        buffer_len: 0,
        reason: format!("{arch}: missing required tensor (tried {names:?})"),
    })
}

fn load_variant_matrix(
    arch: &str,
    weights: &dyn ModelWeights,
    names: &[&str],
    expected_rows: usize,
    expected_cols: usize,
) -> Result<DoryCachedWeight, K3Error> {
    let view = require_tensor_any(arch, weights, names)?;
    if !DoryRecipe::is_supported_quant(view.quant()) {
        return Err(K3Error::unsupported_tensor_quant(
            arch,
            view.name(),
            view.quant(),
        ));
    }
    let global_scale = if view.quant() == QuantType::NVFP4 {
        quant::resolve_nvfp4_global_scale(weights, view.name()).map_err(|e| retag_err(arch, e))?
    } else {
        1.0_f32
    };
    DoryCachedWeight::from_tensor_view_with_scale(&view, expected_rows, expected_cols, global_scale)
        .map_err(|e| retag_err(arch, e))
}

fn load_variant_1d(
    arch: &str,
    weights: &dyn ModelWeights,
    names: &[&str],
    expected_len: usize,
) -> Result<AlignedF32Vec, K3Error> {
    let view = require_tensor_any(arch, weights, names)?;
    AlignedF32Vec::decode_view_cached(&view, expected_len).map_err(|e| retag_err(arch, e))
}

fn load_variant_1d_opt(
    arch: &str,
    weights: &dyn ModelWeights,
    names: &[&str],
    expected_len: usize,
) -> Result<Option<AlignedF32Vec>, K3Error> {
    let Some(view) = find_tensor_any(weights, names) else {
        return Ok(None);
    };
    AlignedF32Vec::decode_view_cached(&view, expected_len)
        .map(Some)
        .map_err(|e| retag_err(arch, e))
}

#[expect(
    clippy::too_many_lines,
    reason = "hydrates global and per-layer physical weights with GGUF and SafeTensors aliases"
)]
fn build_variant_cache(
    spec: VariantSpec,
    weights: &dyn ModelWeights,
) -> Result<VariantModelCache, K3Error> {
    if weights.tensor_count() == 0 {
        return Err(K3Error::TensorBoundsError {
            tensor_name: "token_embd.weight".to_owned(),
            offset: 0,
            byte_len: 0,
            buffer_len: 0,
            reason: format!(
                "{}: cannot build physical cache from empty weights",
                spec.arch
            ),
        });
    }
    let hidden = spec.hidden_dim as usize;
    let ffn = spec.ffn_dim as usize;
    let n_heads = spec.num_heads as usize;
    let n_kv = spec.num_kv_heads as usize;
    let head_dim = spec.head_dim as usize;
    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv * head_dim;

    let embd_view = require_tensor_any(
        spec.arch,
        weights,
        &["token_embd.weight", "model.embed_tokens.weight"],
    )?;
    if !DoryRecipe::is_supported_quant(embd_view.quant()) {
        return Err(K3Error::unsupported_tensor_quant(
            spec.arch,
            embd_view.name(),
            embd_view.quant(),
        ));
    }
    let (embd_rows, _) =
        quant::resolve_2d_dims(&embd_view, hidden).map_err(|e| retag_err(spec.arch, e))?;
    if embd_rows < spec.vocab_size {
        return Err(K3Error::TensorBoundsError {
            tensor_name: embd_view.name().to_owned(),
            offset: embd_view.offset(),
            byte_len: embd_view.byte_len(),
            buffer_len: embd_rows,
            reason: format!(
                "{}: token_embd rows ({embd_rows}) smaller than vocab_size ({})",
                spec.arch, spec.vocab_size
            ),
        });
    }
    let token_embd_nvfp4_scale = if embd_view.quant() == QuantType::NVFP4 {
        quant::resolve_nvfp4_global_scale(weights, embd_view.name())
            .map_err(|e| retag_err(spec.arch, e))?
    } else {
        1.0_f32
    };
    let output_norm = load_variant_1d(
        spec.arch,
        weights,
        &["output_norm.weight", "model.norm.weight"],
        hidden,
    )?;
    let lm_head_view =
        find_tensor_any(weights, &["output.weight", "lm_head.weight"]).unwrap_or(embd_view);
    if !DoryRecipe::is_supported_quant(lm_head_view.quant()) {
        return Err(K3Error::unsupported_tensor_quant(
            spec.arch,
            lm_head_view.name(),
            lm_head_view.quant(),
        ));
    }
    let lm_head_nvfp4_scale = if lm_head_view.quant() == QuantType::NVFP4 {
        quant::resolve_nvfp4_global_scale(weights, lm_head_view.name())
            .map_err(|e| retag_err(spec.arch, e))?
    } else {
        1.0_f32
    };
    let lm_head = DoryCachedWeight::from_tensor_view_with_scale(
        &lm_head_view,
        spec.vocab_size,
        hidden,
        lm_head_nvfp4_scale,
    )
    .map_err(|e| retag_err(spec.arch, e))?;

    let n_physical = spec.physical_layer_count();
    let mut layers = Vec::with_capacity(n_physical as usize);
    for p in 0..n_physical {
        let attn_norm = load_variant_1d(
            spec.arch,
            weights,
            &[
                &format!("blk.{p}.attn_norm.weight"),
                &format!("model.layers.{p}.input_layernorm.weight"),
            ],
            hidden,
        )?;
        let wq = load_variant_matrix(
            spec.arch,
            weights,
            &[
                &format!("blk.{p}.attn_q.weight"),
                &format!("model.layers.{p}.self_attn.q_proj.weight"),
            ],
            q_dim,
            hidden,
        )?;
        let wk = load_variant_matrix(
            spec.arch,
            weights,
            &[
                &format!("blk.{p}.attn_k.weight"),
                &format!("model.layers.{p}.self_attn.k_proj.weight"),
            ],
            kv_dim,
            hidden,
        )?;
        let wv = load_variant_matrix(
            spec.arch,
            weights,
            &[
                &format!("blk.{p}.attn_v.weight"),
                &format!("model.layers.{p}.self_attn.v_proj.weight"),
            ],
            kv_dim,
            hidden,
        )?;
        let wo = load_variant_matrix(
            spec.arch,
            weights,
            &[
                &format!("blk.{p}.attn_output.weight"),
                &format!("model.layers.{p}.self_attn.o_proj.weight"),
            ],
            hidden,
            q_dim,
        )?;
        let q_norm = load_variant_1d_opt(
            spec.arch,
            weights,
            &[
                &format!("blk.{p}.attn_q_norm.weight"),
                &format!("model.layers.{p}.self_attn.q_norm.weight"),
            ],
            head_dim,
        )?;
        let k_norm = load_variant_1d_opt(
            spec.arch,
            weights,
            &[
                &format!("blk.{p}.attn_k_norm.weight"),
                &format!("model.layers.{p}.self_attn.k_norm.weight"),
            ],
            head_dim,
        )?;
        let ffn_norm = load_variant_1d(
            spec.arch,
            weights,
            &[
                &format!("blk.{p}.ffn_norm.weight"),
                &format!("model.layers.{p}.post_attention_layernorm.weight"),
            ],
            hidden,
        )?;
        let wgate = load_variant_matrix(
            spec.arch,
            weights,
            &[
                &format!("blk.{p}.ffn_gate.weight"),
                &format!("model.layers.{p}.mlp.gate_proj.weight"),
            ],
            ffn,
            hidden,
        )?;
        let wup = load_variant_1d_free_matrix(
            spec.arch,
            weights,
            &[
                &format!("blk.{p}.ffn_up.weight"),
                &format!("model.layers.{p}.mlp.up_proj.weight"),
            ],
            ffn,
            hidden,
        )?;
        let wdown = load_variant_matrix(
            spec.arch,
            weights,
            &[
                &format!("blk.{p}.ffn_down.weight"),
                &format!("model.layers.{p}.mlp.down_proj.weight"),
            ],
            hidden,
            ffn,
        )?;
        layers.push(VariantLayerCache {
            attn_norm,
            wq,
            wk,
            wv,
            wo,
            q_norm,
            k_norm,
            ffn_norm,
            wgate,
            wup,
            wdown,
        });
    }

    Ok(VariantModelCache {
        arch: spec.arch,
        token_embd_name: embd_view.name().to_owned(),
        token_embd_nvfp4_scale,
        output_norm,
        lm_head,
        layers,
    })
}

#[inline]
fn load_variant_1d_free_matrix(
    arch: &str,
    weights: &dyn ModelWeights,
    names: &[&str],
    expected_rows: usize,
    expected_cols: usize,
) -> Result<DoryCachedWeight, K3Error> {
    load_variant_matrix(arch, weights, names, expected_rows, expected_cols)
}

fn validate_variant_model(
    spec: VariantSpec,
    metadata: &ModelMetadata,
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    if metadata.architecture() != spec.arch {
        return Err(K3Error::CapabilityMismatch {
            architecture: metadata.architecture().to_owned(),
            reason: format!(
                "expected architecture '{}', got '{}'",
                spec.arch,
                metadata.architecture()
            ),
        });
    }
    spec.validate_hyperparams()?;
    for desc in metadata.tensors() {
        if !DoryRecipe::is_supported_quant(desc.quant()) {
            return Err(K3Error::unsupported_tensor_quant(
                spec.arch,
                desc.name(),
                desc.quant(),
            ));
        }
        if weights.tensor_count() > 0 {
            if let Ok(view) = weights.tensor(desc.name()) {
                if !DoryRecipe::is_supported_quant(view.quant()) {
                    return Err(K3Error::unsupported_tensor_quant(
                        spec.arch,
                        view.name(),
                        view.quant(),
                    ));
                }
            }
        }
    }
    if weights.tensor_count() == 0 {
        return Ok(());
    }
    let _ = build_variant_cache(spec, weights)?;
    Ok(())
}

fn prefill_variant(
    spec: VariantSpec,
    attached_cache: Option<&VariantModelCache>,
    ctx: &mut ExecutionContext<'_>,
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    let tokens = ctx.prompt_tokens().to_vec();
    if tokens.is_empty() {
        return Err(K3Error::CapabilityMismatch {
            architecture: spec.arch.to_owned(),
            reason: "prefill_step requires at least one prompt token".to_owned(),
        });
    }
    let start_pos = ctx.start_position();
    let end_pos = start_pos
        .checked_add(tokens.len())
        .ok_or(K3Error::ContextLengthExceeded {
            requested_tokens: usize::MAX,
            max_context_tokens: ctx.n_ctx(),
        })?;
    if end_pos > ctx.n_ctx() {
        return Err(K3Error::ContextLengthExceeded {
            requested_tokens: end_pos,
            max_context_tokens: ctx.n_ctx(),
        });
    }
    spec.validate_hyperparams()?;
    let n_ctx = ctx.n_ctx();
    let compute_logits = ctx.compute_logits();
    let (logits, kv_cache, _) = ctx.buffers_and_scratch_mut();
    execute_variant_forward(
        spec,
        attached_cache,
        &tokens,
        start_pos,
        n_ctx,
        compute_logits,
        logits,
        kv_cache,
        weights,
    )?;
    ctx.advance_position(tokens.len())?;
    Ok(())
}

fn decode_variant(
    spec: VariantSpec,
    attached_cache: Option<&VariantModelCache>,
    ctx: &mut ExecutionContext<'_>,
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    let token = ctx
        .decode_token()
        .ok_or_else(|| K3Error::CapabilityMismatch {
            architecture: spec.arch.to_owned(),
            reason: "decode_step called without staged decode token".to_owned(),
        })?;
    let pos = ctx.position();
    if pos + 1 > ctx.n_ctx() {
        return Err(K3Error::ContextLengthExceeded {
            requested_tokens: pos + 1,
            max_context_tokens: ctx.n_ctx(),
        });
    }
    spec.validate_hyperparams()?;
    let n_ctx = ctx.n_ctx();
    let compute_logits = ctx.compute_logits();
    let (logits, kv_cache, _) = ctx.buffers_and_scratch_mut();
    execute_variant_forward(
        spec,
        attached_cache,
        &[token],
        pos,
        n_ctx,
        compute_logits,
        logits,
        kv_cache,
        weights,
    )?;
    ctx.advance_position(1)?;
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "shared looped Transformer forward execution across RicursiveRecipe and DomynEdgeRecipe"
)]
fn execute_variant_forward(
    spec: VariantSpec,
    attached_cache: Option<&VariantModelCache>,
    tokens: &[u32],
    start_pos: usize,
    n_ctx: usize,
    compute_logits: bool,
    logits_out: &mut [f32],
    kv_cache: &mut [f32],
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    let m_tok = tokens.len();
    if compute_logits && logits_out.len() < spec.vocab_size {
        return Err(K3Error::TensorBoundsError {
            tensor_name: "logits".to_owned(),
            offset: 0,
            byte_len: size_of_val(logits_out),
            buffer_len: spec.vocab_size.saturating_mul(size_of::<f32>()),
            reason: format!(
                "{}: logits buffer len {} smaller than vocab_size {}",
                spec.arch,
                logits_out.len(),
                spec.vocab_size
            ),
        });
    }
    for &tok in tokens {
        if tok as usize >= spec.vocab_size {
            return Err(K3Error::TensorBoundsError {
                tensor_name: "tokens".to_owned(),
                offset: tok as usize,
                byte_len: 1,
                buffer_len: spec.vocab_size,
                reason: format!(
                    "{}: token id {tok} out of bounds for vocab {}",
                    spec.arch, spec.vocab_size
                ),
            });
        }
    }

    let kv_geom = spec.kv_geometry(n_ctx)?;
    let kv_required = kv_geom.required_f32_len()?;
    if weights.tensor_count() == 0 {
        if compute_logits {
            let last_tok = tokens[m_tok - 1];
            #[expect(clippy::cast_precision_loss, reason = "loop count and pos fit in f32")]
            let base = (spec.n_loops as f32) * 0.1 + (start_pos as f32) * 0.01;
            for (i, slot) in logits_out[..spec.vocab_size].iter_mut().enumerate() {
                #[expect(
                    clippy::cast_precision_loss,
                    clippy::cast_possible_truncation,
                    reason = "synthetic smoke logits"
                )]
                let v = ((last_tok.wrapping_add(i as u32) % 17) as f32) * 0.05 + base;
                *slot = v;
            }
        }
        return Ok(());
    }
    if kv_cache.len() < kv_required {
        return Err(K3Error::TensorBoundsError {
            tensor_name: "kv_cache".to_owned(),
            offset: 0,
            byte_len: kv_required.saturating_mul(size_of::<f32>()),
            buffer_len: size_of_val(kv_cache),
            reason: format!(
                "{}: kv_cache len {} smaller than required {kv_required}",
                spec.arch,
                kv_cache.len()
            ),
        });
    }

    let owned_cache;
    let cache = if let Some(c) = attached_cache {
        if c.arch != spec.arch || c.layers.len() != spec.physical_layer_count() as usize {
            return Err(K3Error::CapabilityMismatch {
                architecture: spec.arch.to_owned(),
                reason: "attached physical cache does not match recipe architecture or layer count"
                    .to_owned(),
            });
        }
        c
    } else {
        owned_cache = build_variant_cache(spec, weights)?;
        &owned_cache
    };

    let mut kv_view = KvCacheView::new(&mut kv_cache[..kv_required], kv_geom)?;
    let hidden = spec.hidden_dim as usize;
    let embd_view = weights.tensor(&cache.token_embd_name)?;
    let mut cur = vec![0.0_f32; m_tok * hidden];
    for (t, &tok) in tokens.iter().enumerate() {
        quant::dequantize_row_to_f32_scaled(
            &embd_view,
            tok as usize,
            hidden,
            &mut cur[t * hidden..(t + 1) * hidden],
            cache.token_embd_nvfp4_scale,
        )
        .map_err(|e| retag_err(spec.arch, e))?;
    }

    // Segment 1: prelude input layers.
    let mut il = 0_u32;
    for _ in 0..spec.n_input_layers {
        let p = spec.virtual_to_physical_layer(il)? as usize;
        let kv_slot = spec.virtual_to_cache_layer(il)? as usize;
        run_variant_block(
            spec,
            &cache.layers[p],
            &mut cur,
            m_tok,
            start_pos,
            kv_slot,
            &mut kv_view,
        )?;
        il += 1;
    }

    // Segment 2: shared recurrent core repeated `n_loops` times.
    let input_h = cur.clone();
    for k in 0..spec.n_loops {
        if k > 0 && spec.input_mix_scale != 0.0 {
            for (dst, &h) in cur.iter_mut().zip(&input_h) {
                *dst += spec.input_mix_scale * h;
            }
        }
        let loop_entry = if (spec.loop_residual_scale - 1.0_f32).abs() > f32::EPSILON {
            Some(cur.clone())
        } else {
            None
        };
        for _ in 0..spec.n_recurrent_layers {
            let p = spec.virtual_to_physical_layer(il)? as usize;
            let kv_slot = spec.virtual_to_cache_layer(il)? as usize;
            run_variant_block(
                spec,
                &cache.layers[p],
                &mut cur,
                m_tok,
                start_pos,
                kv_slot,
                &mut kv_view,
            )?;
            il += 1;
        }
        if let Some(entry) = loop_entry {
            for (dst, &e) in cur.iter_mut().zip(&entry) {
                *dst = e + spec.loop_residual_scale * (*dst - e);
            }
        }
    }

    // Segment 3: coda output layers.
    for _ in 0..spec.n_output_layers {
        let p = spec.virtual_to_physical_layer(il)? as usize;
        let kv_slot = spec.virtual_to_cache_layer(il)? as usize;
        run_variant_block(
            spec,
            &cache.layers[p],
            &mut cur,
            m_tok,
            start_pos,
            kv_slot,
            &mut kv_view,
        )?;
        il += 1;
    }

    if compute_logits {
        let last_hidden = &cur[(m_tok - 1) * hidden..m_tok * hidden];
        let mut last_normed = vec![0.0_f32; hidden];
        rmsnorm_rows(
            &mut last_normed,
            last_hidden,
            cache.output_norm.as_slice(),
            1,
            hidden,
            spec.rms_norm_eps,
        );
        cache
            .lm_head
            .project_f32(&mut logits_out[..spec.vocab_size], &last_normed)
            .map_err(|e| retag_err(spec.arch, e))?;
    }

    Ok(())
}

#[expect(
    clippy::too_many_lines,
    clippy::cast_precision_loss,
    reason = "single Transformer block with RMSNorm, optional QK-norm, NeoX RoPE, causal SWA GQA, and SwiGLU MLP"
)]
fn run_variant_block(
    spec: VariantSpec,
    layer: &VariantLayerCache,
    cur: &mut [f32],
    m_tok: usize,
    start_pos: usize,
    kv_slot: usize,
    kv_view: &mut KvCacheView<'_>,
) -> Result<(), K3Error> {
    let hidden = spec.hidden_dim as usize;
    let ffn = spec.ffn_dim as usize;
    let n_heads = spec.num_heads as usize;
    let n_kv = spec.num_kv_heads as usize;
    let head_dim = spec.head_dim as usize;
    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv * head_dim;
    let group_size = n_heads / n_kv;
    let attn_scale = 1.0_f32 / (head_dim as f32).sqrt();

    let mut normed = vec![0.0_f32; m_tok * hidden];
    rmsnorm_rows(
        &mut normed,
        cur,
        layer.attn_norm.as_slice(),
        m_tok,
        hidden,
        spec.rms_norm_eps,
    );

    let mut q = vec![0.0_f32; m_tok * q_dim];
    let mut k = vec![0.0_f32; m_tok * kv_dim];
    let mut v = vec![0.0_f32; m_tok * kv_dim];
    layer
        .wq
        .project_batch_f32(&mut q, &normed, m_tok)
        .map_err(|e| retag_err(spec.arch, e))?;
    layer
        .wk
        .project_batch_f32(&mut k, &normed, m_tok)
        .map_err(|e| retag_err(spec.arch, e))?;
    layer
        .wv
        .project_batch_f32(&mut v, &normed, m_tok)
        .map_err(|e| retag_err(spec.arch, e))?;

    for t in 0..m_tok {
        let pos = start_pos + t;
        let q_row = &mut q[t * q_dim..(t + 1) * q_dim];
        let k_row = &mut k[t * kv_dim..(t + 1) * kv_dim];
        let v_row = &v[t * kv_dim..(t + 1) * kv_dim];

        if let Some(ref qn) = layer.q_norm {
            let tmp = q_row.to_vec();
            rmsnorm_rows(
                q_row,
                &tmp,
                qn.as_slice(),
                n_heads,
                head_dim,
                spec.rms_norm_eps,
            );
        }
        if let Some(ref kn) = layer.k_norm {
            let tmp = k_row.to_vec();
            rmsnorm_rows(
                k_row,
                &tmp,
                kn.as_slice(),
                n_kv,
                head_dim,
                spec.rms_norm_eps,
            );
        }
        apply_neox_rope(q_row, n_heads, head_dim, pos, spec.rope_theta);
        apply_neox_rope(k_row, n_kv, head_dim, pos, spec.rope_theta);

        let (k_dst, v_dst) = kv_view.write_pos_range(kv_slot, pos)?;
        k_dst.copy_from_slice(k_row);
        v_dst.copy_from_slice(v_row);
    }

    let (k_plane, v_plane) = kv_view.layer_kv(kv_slot)?;
    let mut attn_out = vec![0.0_f32; m_tok * q_dim];
    let mut scores = vec![0.0_f32; start_pos + m_tok];

    for t in 0..m_tok {
        let pos = start_pos + t;
        let win_start = spec
            .sliding_window
            .map_or(0, |sw| (pos + 1).saturating_sub(sw as usize));
        let win_len = (pos + 1) - win_start;
        let q_row = &q[t * q_dim..(t + 1) * q_dim];
        let out_row = &mut attn_out[t * q_dim..(t + 1) * q_dim];

        for h in 0..n_heads {
            let kv_h = h / group_size;
            let q_head = &q_row[h * head_dim..(h + 1) * head_dim];
            let mut max_score = f32::NEG_INFINITY;
            for (s, slot) in scores.iter_mut().enumerate().take(win_len) {
                let p = win_start + s;
                let k_head =
                    &k_plane[p * kv_dim + kv_h * head_dim..p * kv_dim + (kv_h + 1) * head_dim];
                let mut dot = 0.0_f32;
                for (&a, &b) in q_head.iter().zip(k_head) {
                    dot += a * b;
                }
                let sc = dot * attn_scale;
                *slot = sc;
                if sc > max_score {
                    max_score = sc;
                }
            }
            let mut exp_sum = 0.0_f32;
            for sc in &mut scores[..win_len] {
                let e = (*sc - max_score).exp();
                *sc = e;
                exp_sum += e;
            }
            let inv_sum = if exp_sum > 0.0 {
                1.0_f32 / exp_sum
            } else {
                0.0_f32
            };
            let o_head = &mut out_row[h * head_dim..(h + 1) * head_dim];
            o_head.fill(0.0);
            for (s, &w) in scores[..win_len].iter().enumerate() {
                let weight = w * inv_sum;
                let p = win_start + s;
                let v_head =
                    &v_plane[p * kv_dim + kv_h * head_dim..p * kv_dim + (kv_h + 1) * head_dim];
                for (dst, &val) in o_head.iter_mut().zip(v_head) {
                    *dst += weight * val;
                }
            }
        }
    }

    let mut attn_proj = vec![0.0_f32; m_tok * hidden];
    layer
        .wo
        .project_batch_f32(&mut attn_proj, &attn_out, m_tok)
        .map_err(|e| retag_err(spec.arch, e))?;
    for (dst, &delta) in cur.iter_mut().zip(&attn_proj) {
        *dst += delta;
    }

    rmsnorm_rows(
        &mut normed,
        cur,
        layer.ffn_norm.as_slice(),
        m_tok,
        hidden,
        spec.rms_norm_eps,
    );
    let mut gate = vec![0.0_f32; m_tok * ffn];
    let mut up = vec![0.0_f32; m_tok * ffn];
    layer
        .wgate
        .project_batch_f32(&mut gate, &normed, m_tok)
        .map_err(|e| retag_err(spec.arch, e))?;
    layer
        .wup
        .project_batch_f32(&mut up, &normed, m_tok)
        .map_err(|e| retag_err(spec.arch, e))?;
    for (g, &u) in gate.iter_mut().zip(&up) {
        *g = silu_f32(*g) * u;
    }
    let mut mlp_out = vec![0.0_f32; m_tok * hidden];
    layer
        .wdown
        .project_batch_f32(&mut mlp_out, &gate, m_tok)
        .map_err(|e| retag_err(spec.arch, e))?;
    for (dst, &delta) in cur.iter_mut().zip(&mlp_out) {
        *dst += delta;
    }
    Ok(())
}

// ============================================================================
// Metadata parsing helpers
// ============================================================================

fn retag_err(arch: &str, err: K3Error) -> K3Error {
    match err {
        K3Error::CapabilityMismatch { reason, .. } => K3Error::CapabilityMismatch {
            architecture: arch.to_owned(),
            reason,
        },
        other => other,
    }
}

fn parse_kv_mode(arch: &str, mode: &str) -> Result<DoryKvCacheMode, K3Error> {
    match mode {
        "per_loop" => Ok(DoryKvCacheMode::PerLoop),
        "last_loop" => Ok(DoryKvCacheMode::LastLoop),
        _ => Err(K3Error::CapabilityMismatch {
            architecture: arch.to_owned(),
            reason: format!(
                "{arch}.recurrent_kv_cache_mode must be 'per_loop' or 'last_loop', got '{mode}'"
            ),
        }),
    }
}

fn read_arch_u32(gguf: &GgufFile<'_>, arch: &str, key: &str) -> Result<Option<u32>, K3Error> {
    let Some(val) = gguf.metadata_value(key) else {
        return Ok(None);
    };
    val.as_u32()
        .map(Some)
        .ok_or_else(|| K3Error::CapabilityMismatch {
            architecture: arch.to_owned(),
            reason: format!("GGUF key '{key}' must be a non-negative integer fitting u32"),
        })
}

fn read_arch_f32(gguf: &GgufFile<'_>, arch: &str, key: &str) -> Result<Option<f32>, K3Error> {
    let Some(val) = gguf.metadata_value(key) else {
        return Ok(None);
    };
    val.as_f32()
        .map(Some)
        .ok_or_else(|| K3Error::CapabilityMismatch {
            architecture: arch.to_owned(),
            reason: format!("GGUF key '{key}' must be a float"),
        })
}

fn read_arch_str<'a>(
    gguf: &'a GgufFile<'a>,
    arch: &str,
    key: &str,
) -> Result<Option<&'a str>, K3Error> {
    let Some(val) = gguf.metadata_value(key) else {
        return Ok(None);
    };
    val.as_str()
        .map(Some)
        .ok_or_else(|| K3Error::CapabilityMismatch {
            architecture: arch.to_owned(),
            reason: format!("GGUF key '{key}' must be a string"),
        })
}

fn parse_meta_u32(
    meta: &BTreeMap<String, String>,
    arch: &str,
    keys: &[&str],
) -> Result<Option<u32>, K3Error> {
    for &key in keys {
        if let Some(raw) = meta.get(key) {
            let parsed = raw
                .trim()
                .parse::<u32>()
                .map_err(|_| K3Error::CapabilityMismatch {
                    architecture: arch.to_owned(),
                    reason: format!("metadata key '{key}' value '{raw}' is not a valid u32"),
                })?;
            return Ok(Some(parsed));
        }
    }
    Ok(None)
}

fn parse_meta_f32(
    meta: &BTreeMap<String, String>,
    arch: &str,
    keys: &[&str],
) -> Result<Option<f32>, K3Error> {
    for &key in keys {
        if let Some(raw) = meta.get(key) {
            let parsed = raw
                .trim()
                .parse::<f32>()
                .map_err(|_| K3Error::CapabilityMismatch {
                    architecture: arch.to_owned(),
                    reason: format!("metadata key '{key}' value '{raw}' is not a valid f32"),
                })?;
            if !parsed.is_finite() {
                return Err(K3Error::CapabilityMismatch {
                    architecture: arch.to_owned(),
                    reason: format!("metadata key '{key}' must be finite"),
                });
            }
            return Ok(Some(parsed));
        }
    }
    Ok(None)
}

fn apply_common_metadata(
    spec: &mut VariantSpec,
    metadata: &ModelMetadata,
    allow_sliding_window: bool,
) -> Result<(), K3Error> {
    if metadata.architecture() != spec.arch {
        return Err(K3Error::CapabilityMismatch {
            architecture: metadata.architecture().to_owned(),
            reason: format!(
                "expected architecture '{}', got '{}'",
                spec.arch,
                metadata.architecture()
            ),
        });
    }
    if let Some(dim) = u32::try_from(metadata.embedding_dim())
        .ok()
        .filter(|&v| v > 0)
    {
        spec.hidden_dim = dim;
    }
    if let Some(ffn) = metadata
        .feed_forward_length()
        .and_then(|v| u32::try_from(v).ok())
        .filter(|&v| v > 0)
    {
        spec.ffn_dim = ffn;
    }
    if let Some(nh) = u32::try_from(metadata.head_count()).ok().filter(|&v| v > 0) {
        spec.num_heads = nh;
    }
    if let Some(nkv) = u32::try_from(metadata.head_count_kv())
        .ok()
        .filter(|&v| v > 0)
    {
        spec.num_kv_heads = nkv;
    }
    if let Some(kl) = metadata
        .key_length()
        .and_then(|v| u32::try_from(v).ok())
        .filter(|&v| v > 0)
    {
        spec.head_dim = kl;
    } else if spec.hidden_dim != 256 && spec.num_heads > 0 {
        spec.head_dim = spec.hidden_dim / spec.num_heads;
    }
    if let Some(eps) = metadata.rms_norm_eps() {
        spec.rms_norm_eps = eps;
    }
    if let Some(freq) = metadata.rope_freq_base() {
        spec.rope_theta = freq;
    }
    if allow_sliding_window {
        if let Some(sw) = metadata
            .sliding_window()
            .and_then(|v| u32::try_from(v).ok())
        {
            spec.sliding_window = (sw > 0).then_some(sw);
        }
    }
    if let Some(vs) = metadata.vocab_size().filter(|&v| v > 0) {
        spec.vocab_size = vs;
    } else if let Some(embd) = metadata
        .find_tensor("token_embd.weight")
        .or_else(|| metadata.find_tensor("model.embed_tokens.weight"))
    {
        if embd.shape().len() == 2 {
            let hidden = spec.hidden_dim as usize;
            let (d0, d1) = (embd.shape()[0], embd.shape()[1]);
            if d0 == hidden && d1 > 0 {
                spec.vocab_size = d1;
            } else if d1 == hidden && d0 > 0 {
                spec.vocab_size = d0;
            }
        }
    }
    Ok(())
}

fn apply_common_gguf(
    spec: &mut VariantSpec,
    gguf: &GgufFile<'_>,
    allow_sliding_window: bool,
) -> Result<(), K3Error> {
    let arch = spec.arch;
    if gguf.architecture() != arch {
        return Err(K3Error::CapabilityMismatch {
            architecture: gguf.architecture().to_owned(),
            reason: format!(
                "expected GGUF architecture '{arch}', got '{}'",
                gguf.architecture()
            ),
        });
    }
    apply_common_metadata(spec, gguf.metadata(), allow_sliding_window)?;
    let mut saw_split = false;
    if let Some(v) = read_arch_u32(gguf, arch, &format!("{arch}.input_layer_count"))? {
        spec.n_input_layers = v;
        saw_split = true;
    }
    if let Some(v) = read_arch_u32(gguf, arch, &format!("{arch}.recurrent_layer_count"))? {
        spec.n_recurrent_layers = v;
        saw_split = true;
    }
    if let Some(v) = read_arch_u32(gguf, arch, &format!("{arch}.output_layer_count"))? {
        spec.n_output_layers = v;
        saw_split = true;
    }
    if let Some(v) = read_arch_u32(gguf, arch, &format!("{arch}.num_loops"))? {
        spec.n_loops = v;
    } else if let Some(v) = read_arch_u32(gguf, arch, &format!("{arch}.n_loops"))? {
        spec.n_loops = v;
    }
    if let Some(mode) = read_arch_str(gguf, arch, &format!("{arch}.recurrent_kv_cache_mode"))? {
        spec.kv_cache_mode = parse_kv_mode(arch, mode)?;
    }
    if let Some(v) = read_arch_u32(gguf, arch, &format!("{arch}.embedding_length"))? {
        spec.hidden_dim = v;
    }
    if let Some(v) = read_arch_u32(gguf, arch, &format!("{arch}.feed_forward_length"))? {
        spec.ffn_dim = v;
    }
    if let Some(v) = read_arch_u32(gguf, arch, &format!("{arch}.attention.head_count"))? {
        spec.num_heads = v;
    }
    if let Some(v) = read_arch_u32(gguf, arch, &format!("{arch}.attention.head_count_kv"))? {
        spec.num_kv_heads = v;
    }
    let kl = read_arch_u32(gguf, arch, &format!("{arch}.attention.key_length"))?;
    let vl = read_arch_u32(gguf, arch, &format!("{arch}.attention.value_length"))?;
    if let (Some(k), Some(v)) = (kl, vl) {
        if k != v {
            return Err(K3Error::CapabilityMismatch {
                architecture: arch.to_owned(),
                reason: format!("{arch}.attention.key_length ({k}) must equal value_length ({v})"),
            });
        }
    }
    if let Some(k) = kl.or(vl) {
        spec.head_dim = k;
    }
    if let Some(v) = read_arch_f32(
        gguf,
        arch,
        &format!("{arch}.attention.layer_norm_rms_epsilon"),
    )? {
        spec.rms_norm_eps = v;
    }
    if let Some(v) = read_arch_f32(gguf, arch, &format!("{arch}.rope.freq_base"))? {
        spec.rope_theta = v;
    }
    if let Some(v) = read_arch_u32(gguf, arch, &format!("{arch}.vocab_size"))? {
        spec.vocab_size = v as usize;
    }
    if allow_sliding_window {
        if let Some(val) = gguf.metadata_value(&format!("{arch}.attention.sliding_window")) {
            let sw = val.as_u32().ok_or_else(|| K3Error::CapabilityMismatch {
                architecture: arch.to_owned(),
                reason: format!("{arch}.attention.sliding_window must be an integer"),
            })?;
            spec.sliding_window = Some(sw);
        }
    }
    if saw_split {
        if let Some(block_count) = read_arch_u32(gguf, arch, &format!("{arch}.block_count"))? {
            let phys = spec
                .n_input_layers
                .checked_add(spec.n_recurrent_layers)
                .and_then(|s| s.checked_add(spec.n_output_layers))
                .ok_or_else(|| K3Error::CapabilityMismatch {
                    architecture: arch.to_owned(),
                    reason: "physical layer count overflow".to_owned(),
                })?;
            if phys != block_count {
                return Err(K3Error::CapabilityMismatch {
                    architecture: arch.to_owned(),
                    reason: format!(
                        "{arch}.block_count ({block_count}) != input+recurrent+output ({phys})"
                    ),
                });
            }
        }
    }
    Ok(())
}

fn apply_common_json(
    spec: &mut VariantSpec,
    obj: &BTreeMap<String, JsonValue>,
    allow_sliding_window: bool,
) -> Result<(), K3Error> {
    let arch = spec.arch;
    if let Some(mt) = json_opt_str(obj, "model_type").map_err(|e| retag_err(arch, e))? {
        if mt != arch {
            return Err(K3Error::CapabilityMismatch {
                architecture: mt.to_owned(),
                reason: format!("expected model_type '{arch}', got '{mt}'"),
            });
        }
    }
    if let Some(v) = json_opt_u32(obj, "n_input_layers").map_err(|e| retag_err(arch, e))? {
        spec.n_input_layers = v;
    }
    if let Some(v) = json_opt_u32(obj, "n_recurrent_layers").map_err(|e| retag_err(arch, e))? {
        spec.n_recurrent_layers = v;
    }
    if let Some(v) = json_opt_u32(obj, "n_output_layers").map_err(|e| retag_err(arch, e))? {
        spec.n_output_layers = v;
    }
    if let Some(v) = json_opt_u32(obj, "n_recurrent_loops").map_err(|e| retag_err(arch, e))? {
        spec.n_loops = v;
    } else if let Some(v) = json_opt_u32(obj, "num_loops").map_err(|e| retag_err(arch, e))? {
        spec.n_loops = v;
    }
    if let Some(mode) =
        json_opt_str(obj, "recurrent_kv_cache_mode").map_err(|e| retag_err(arch, e))?
    {
        spec.kv_cache_mode = parse_kv_mode(arch, mode)?;
    }
    if let Some(v) = json_opt_u32(obj, "hidden_size").map_err(|e| retag_err(arch, e))? {
        spec.hidden_dim = v;
    }
    if let Some(v) = json_opt_u32(obj, "intermediate_size").map_err(|e| retag_err(arch, e))? {
        spec.ffn_dim = v;
    }
    if let Some(v) = json_opt_u32(obj, "num_attention_heads").map_err(|e| retag_err(arch, e))? {
        spec.num_heads = v;
    }
    if let Some(v) = json_opt_u32(obj, "num_key_value_heads").map_err(|e| retag_err(arch, e))? {
        spec.num_kv_heads = v;
    }
    if let Some(v) = json_opt_u32(obj, "head_dim").map_err(|e| retag_err(arch, e))? {
        spec.head_dim = v;
    } else if spec.hidden_dim != 256 && spec.num_heads > 0 {
        spec.head_dim = spec.hidden_dim / spec.num_heads;
    }
    if let Some(v) = json_opt_u32(obj, "vocab_size").map_err(|e| retag_err(arch, e))? {
        spec.vocab_size = v as usize;
    }
    if let Some(v) = json_opt_f32(obj, "rms_norm_eps").map_err(|e| retag_err(arch, e))? {
        spec.rms_norm_eps = v;
    }
    if let Some(v) = json_opt_f32(obj, "rope_theta").map_err(|e| retag_err(arch, e))? {
        spec.rope_theta = v;
    }
    if allow_sliding_window {
        if let Some(v) = json_opt_u32(obj, "sliding_window").map_err(|e| retag_err(arch, e))? {
            spec.sliding_window = Some(v);
        }
    }
    Ok(())
}

#[expect(
    clippy::too_many_lines,
    reason = "parses all architecture-prefixed flat SafeTensors metadata keys"
)]
fn apply_common_safetensors_meta(
    spec: &mut VariantSpec,
    sf: &SafeTensorsFile<'_>,
    allow_sliding_window: bool,
) -> Result<(), K3Error> {
    let arch = spec.arch;
    let meta = sf.custom_metadata();
    if let Some(v) = parse_meta_u32(
        meta,
        arch,
        &[&format!("{arch}.input_layer_count"), "n_input_layers"],
    )? {
        spec.n_input_layers = v;
    }
    if let Some(v) = parse_meta_u32(
        meta,
        arch,
        &[
            &format!("{arch}.recurrent_layer_count"),
            "n_recurrent_layers",
        ],
    )? {
        spec.n_recurrent_layers = v;
    }
    if let Some(v) = parse_meta_u32(
        meta,
        arch,
        &[&format!("{arch}.output_layer_count"), "n_output_layers"],
    )? {
        spec.n_output_layers = v;
    }
    if let Some(v) = parse_meta_u32(
        meta,
        arch,
        &[
            &format!("{arch}.num_loops"),
            &format!("{arch}.n_loops"),
            "n_recurrent_loops",
        ],
    )? {
        spec.n_loops = v;
    }
    if let Some(mode) = meta
        .get(&format!("{arch}.recurrent_kv_cache_mode"))
        .or_else(|| meta.get("recurrent_kv_cache_mode"))
    {
        spec.kv_cache_mode = parse_kv_mode(arch, mode.trim())?;
    }
    if let Some(v) = parse_meta_u32(
        meta,
        arch,
        &[&format!("{arch}.embedding_length"), "hidden_size"],
    )? {
        spec.hidden_dim = v;
    }
    if let Some(v) = parse_meta_u32(
        meta,
        arch,
        &[&format!("{arch}.feed_forward_length"), "intermediate_size"],
    )? {
        spec.ffn_dim = v;
    }
    if let Some(v) = parse_meta_u32(
        meta,
        arch,
        &[
            &format!("{arch}.attention.head_count"),
            "num_attention_heads",
        ],
    )? {
        spec.num_heads = v;
    }
    if let Some(v) = parse_meta_u32(
        meta,
        arch,
        &[
            &format!("{arch}.attention.head_count_kv"),
            "num_key_value_heads",
        ],
    )? {
        spec.num_kv_heads = v;
    }
    if let Some(v) = parse_meta_u32(
        meta,
        arch,
        &[&format!("{arch}.attention.key_length"), "head_dim"],
    )? {
        spec.head_dim = v;
    } else if spec.hidden_dim != 256 && spec.num_heads > 0 {
        spec.head_dim = spec.hidden_dim / spec.num_heads;
    }
    if let Some(v) = parse_meta_u32(meta, arch, &[&format!("{arch}.vocab_size"), "vocab_size"])? {
        spec.vocab_size = v as usize;
    }
    if let Some(v) = parse_meta_f32(
        meta,
        arch,
        &[
            &format!("{arch}.attention.layer_norm_rms_epsilon"),
            "rms_norm_eps",
        ],
    )? {
        spec.rms_norm_eps = v;
    }
    if let Some(v) = parse_meta_f32(
        meta,
        arch,
        &[&format!("{arch}.rope.freq_base"), "rope_theta"],
    )? {
        spec.rope_theta = v;
    }
    if allow_sliding_window {
        if let Some(v) = parse_meta_u32(
            meta,
            arch,
            &[
                &format!("{arch}.attention.sliding_window"),
                "sliding_window",
            ],
        )? {
            spec.sliding_window = Some(v);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use jero_core::GgufValue;
    use jero_core::gguf::test_helpers::create_synthetic_gguf_v3_with_kvs;
    use jero_core::safetensors::test_helpers::create_synthetic_safetensors;

    struct OwnedTensor {
        name: String,
        quant: QuantType,
        shape: Vec<usize>,
        bytes: Vec<u8>,
    }

    struct OwnedWeights {
        tensors: Vec<OwnedTensor>,
    }

    impl OwnedWeights {
        fn new() -> Self {
            Self {
                tensors: Vec::new(),
            }
        }

        fn insert(&mut self, name: &str, quant: QuantType, shape: Vec<usize>, bytes: Vec<u8>) {
            self.tensors.retain(|t| t.name != name);
            self.tensors.push(OwnedTensor {
                name: name.to_owned(),
                quant,
                shape,
                bytes,
            });
        }
    }

    impl ModelWeights for OwnedWeights {
        fn tensor(&self, name: &str) -> Result<TensorView<'_>, K3Error> {
            let t = self
                .tensors
                .iter()
                .find(|t| t.name == name)
                .ok_or_else(|| K3Error::TensorBoundsError {
                    tensor_name: name.to_owned(),
                    offset: 0,
                    byte_len: 0,
                    buffer_len: 0,
                    reason: "tensor missing in test fixture".to_owned(),
                })?;
            TensorView::from_bytes(&t.name, t.quant, &t.shape, 0, &t.bytes)
        }

        fn contains_tensor(&self, name: &str) -> bool {
            self.tensors.iter().any(|t| t.name == name)
        }

        fn tensor_count(&self) -> usize {
            self.tensors.len()
        }

        fn total_weight_bytes(&self) -> usize {
            self.tensors.iter().map(|t| t.bytes.len()).sum()
        }
    }

    struct EmptyWeights;

    impl ModelWeights for EmptyWeights {
        fn tensor(&self, name: &str) -> Result<TensorView<'_>, K3Error> {
            Err(K3Error::TensorBoundsError {
                tensor_name: name.to_owned(),
                offset: 0,
                byte_len: 0,
                buffer_len: 0,
                reason: "empty".to_owned(),
            })
        }

        fn tensor_count(&self) -> usize {
            0
        }

        fn total_weight_bytes(&self) -> usize {
            0
        }
    }

    fn det_f32_bytes(len: usize, seed_init: u64, scale: f32) -> Vec<u8> {
        let mut s = seed_init;
        let mut out = Vec::with_capacity(len * 4);
        for _ in 0..len {
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            #[expect(clippy::cast_precision_loss, reason = "bounded test PRNG mantissa")]
            let v = (((s >> 40) as i32 - 8_388_608) as f32 / 8_388_608.0_f32) * scale;
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn encode_nvfp4_matrix(rows: usize, cols: usize, seed_init: u64) -> Vec<u8> {
        assert_eq!(cols % 16, 0);
        let mut s = seed_init;
        let mut out = Vec::with_capacity(rows * (cols / 16) * 9);
        for _ in 0..(rows * (cols / 16)) {
            // fp8_e4m3 scale byte 0x38 == 1.0
            let mut block = [0_u8; 9];
            block[0] = 0x38_u8;
            for byte in &mut block[1..] {
                s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                let lo = u8::try_from((s >> 48) & 0x0F).expect("masked nibble fits u8");
                let hi = u8::try_from((s >> 52) & 0x0F).expect("masked nibble fits u8");
                *byte = lo | (hi << 4);
            }
            out.extend_from_slice(&block);
        }
        out
    }

    fn encode_mxfp8_matrix(rows: usize, cols: usize, seed_init: u64) -> Vec<u8> {
        assert_eq!(cols % 32, 0);
        let mut s = seed_init;
        let mut out = Vec::with_capacity(rows * (cols / 32) * 33);
        for _ in 0..(rows * (cols / 32)) {
            // e8m0 scale byte 126 == 0.5
            let mut block = [0_u8; 33];
            block[0] = 126_u8;
            for byte in &mut block[1..] {
                s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                // Avoid NaN encodings (0x7F and 0xFF) in valid fixtures.
                let mut b = u8::try_from((s >> 48) & 0x3F).expect("masked byte fits u8");
                if (s >> 56) & 1 != 0 {
                    b |= 0x80;
                }
                *byte = b;
            }
            out.extend_from_slice(&block);
        }
        out
    }

    fn ones_f32(len: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(len * 4);
        for _ in 0..len {
            out.extend_from_slice(&1.0_f32.to_le_bytes());
        }
        out
    }

    #[expect(
        clippy::too_many_lines,
        reason = "test fixture populating global and per-layer tensors for both GGUF and HF layouts"
    )]
    fn build_compact_weights(
        spec: VariantSpec,
        proj_quant: QuantType,
        hf_names: bool,
        nvfp4_scale: Option<f32>,
    ) -> OwnedWeights {
        let mut w = OwnedWeights::new();
        let h = spec.hidden_dim as usize;
        let ffn = spec.ffn_dim as usize;
        let q_dim = (spec.num_heads as usize) * (spec.head_dim as usize);
        let kv_dim = (spec.num_kv_heads as usize) * (spec.head_dim as usize);
        let v = spec.vocab_size;

        let pick = |gguf: &str, hf: &str| {
            if hf_names {
                hf.to_owned()
            } else {
                gguf.to_owned()
            }
        };

        let insert_mat = |w: &mut OwnedWeights, name: &str, rows: usize, cols: usize, seed: u64| {
            let bytes = match proj_quant {
                QuantType::NVFP4 => encode_nvfp4_matrix(rows, cols, seed),
                QuantType::MXFP8 => encode_mxfp8_matrix(rows, cols, seed),
                QuantType::F32 => det_f32_bytes(rows * cols, seed, 0.2),
                other => panic!("unexpected test quant {other}"),
            };
            w.insert(name, proj_quant, vec![cols, rows], bytes);
            if proj_quant == QuantType::NVFP4 {
                if let Some(gs) = nvfp4_scale {
                    w.insert(
                        &format!("{name}.weight_scale_2"),
                        QuantType::F32,
                        vec![1],
                        gs.to_le_bytes().to_vec(),
                    );
                }
            }
        };

        let embd_name = pick("token_embd.weight", "model.embed_tokens.weight");
        insert_mat(&mut w, &embd_name, v, h, 101);
        w.insert(
            &pick("output_norm.weight", "model.norm.weight"),
            QuantType::F32,
            vec![h],
            ones_f32(h),
        );
        let lm_name = pick("output.weight", "lm_head.weight");
        insert_mat(&mut w, &lm_name, v, h, 202);

        for p in 0..spec.physical_layer_count() {
            let seed = u64::from(p) * 97 + 17;
            w.insert(
                &pick(
                    &format!("blk.{p}.attn_norm.weight"),
                    &format!("model.layers.{p}.input_layernorm.weight"),
                ),
                QuantType::F32,
                vec![h],
                ones_f32(h),
            );
            insert_mat(
                &mut w,
                &pick(
                    &format!("blk.{p}.attn_q.weight"),
                    &format!("model.layers.{p}.self_attn.q_proj.weight"),
                ),
                q_dim,
                h,
                seed + 1,
            );
            insert_mat(
                &mut w,
                &pick(
                    &format!("blk.{p}.attn_k.weight"),
                    &format!("model.layers.{p}.self_attn.k_proj.weight"),
                ),
                kv_dim,
                h,
                seed + 2,
            );
            insert_mat(
                &mut w,
                &pick(
                    &format!("blk.{p}.attn_v.weight"),
                    &format!("model.layers.{p}.self_attn.v_proj.weight"),
                ),
                kv_dim,
                h,
                seed + 3,
            );
            insert_mat(
                &mut w,
                &pick(
                    &format!("blk.{p}.attn_output.weight"),
                    &format!("model.layers.{p}.self_attn.o_proj.weight"),
                ),
                h,
                q_dim,
                seed + 4,
            );
            w.insert(
                &pick(
                    &format!("blk.{p}.ffn_norm.weight"),
                    &format!("model.layers.{p}.post_attention_layernorm.weight"),
                ),
                QuantType::F32,
                vec![h],
                ones_f32(h),
            );
            insert_mat(
                &mut w,
                &pick(
                    &format!("blk.{p}.ffn_gate.weight"),
                    &format!("model.layers.{p}.mlp.gate_proj.weight"),
                ),
                ffn,
                h,
                seed + 5,
            );
            insert_mat(
                &mut w,
                &pick(
                    &format!("blk.{p}.ffn_up.weight"),
                    &format!("model.layers.{p}.mlp.up_proj.weight"),
                ),
                ffn,
                h,
                seed + 6,
            );
            insert_mat(
                &mut w,
                &pick(
                    &format!("blk.{p}.ffn_down.weight"),
                    &format!("model.layers.{p}.mlp.down_proj.weight"),
                ),
                h,
                ffn,
                seed + 7,
            );
        }
        w
    }

    fn compact_ricursive(n_loops: u32) -> RicursiveRecipe {
        let mut r = RicursiveRecipe::new()
            .with_loops(n_loops)
            .expect("valid loops");
        r.n_input_layers = 1;
        r.n_recurrent_layers = 2;
        r.n_output_layers = 1;
        r.hidden_dim = 32;
        r.ffn_dim = 32;
        r.num_heads = 2;
        r.num_kv_heads = 1;
        r.head_dim = 16;
        r.vocab_size = 8;
        r
    }

    fn compact_domynedge(n_loops: u32, sliding_window: Option<u32>) -> DomynEdgeRecipe {
        let mut r = DomynEdgeRecipe::new()
            .with_loops(n_loops)
            .expect("valid loops")
            .with_sliding_window(sliding_window)
            .expect("valid window")
            .with_loop_residual_scale(0.75)
            .expect("valid residual scale");
        r.n_input_layers = 1;
        r.n_recurrent_layers = 2;
        r.n_output_layers = 1;
        r.hidden_dim = 32;
        r.ffn_dim = 32;
        r.num_heads = 2;
        r.num_kv_heads = 1;
        r.head_dim = 16;
        r.vocab_size = 8;
        r
    }

    #[test]
    fn test_ricursive_and_domynedge_defaults_mapping_and_quants() {
        let ric = RicursiveRecipe::new();
        assert_eq!(ric.architecture_id(), "ricursive");
        assert!(ric.supports_quant(QuantType::NVFP4));
        assert!(ric.supports_quant(QuantType::MXFP8));
        assert!(!ric.supports_quant(QuantType::MXFP4));
        assert_eq!(ric.physical_layer_count(), 8);
        assert_eq!(ric.virtual_layer_count(), 12);
        assert_eq!(ric.kv_layer_count(), 12);
        assert_eq!(ric.virtual_to_physical_layer(0).unwrap(), 0);
        assert_eq!(ric.virtual_to_physical_layer(2).unwrap(), 2);
        assert_eq!(ric.virtual_to_physical_layer(6).unwrap(), 2);
        assert_eq!(ric.virtual_to_physical_layer(10).unwrap(), 6);
        assert!(ric.virtual_to_physical_layer(12).is_err());

        let ric_last = ric
            .clone()
            .with_loops(6)
            .unwrap()
            .with_kv_cache_mode(DoryKvCacheMode::LastLoop);
        assert_eq!(ric_last.virtual_layer_count(), 28);
        assert_eq!(ric_last.kv_layer_count(), 8);
        assert_eq!(ric_last.virtual_to_cache_layer(6).unwrap(), 2);

        let dom = DomynEdgeRecipe::new();
        assert_eq!(dom.architecture_id(), "domynedge");
        assert!(dom.supports_quant(QuantType::NVFP4));
        assert!(dom.supports_quant(QuantType::MXFP8));
        assert!(!dom.supports_quant(QuantType::MXFP4));
        assert_eq!(dom.sliding_window, Some(DOMYNEDGE_DEFAULT_SLIDING_WINDOW));
        let dom_last = dom
            .with_loops(5)
            .unwrap()
            .with_kv_cache_mode(DoryKvCacheMode::LastLoop);
        assert_eq!(dom_last.virtual_layer_count(), 24);
        assert_eq!(dom_last.kv_layer_count(), 8);
        assert_eq!(dom_last.virtual_to_cache_layer(10).unwrap(), 2);
    }

    #[test]
    fn test_ricursive_and_domynedge_gguf_and_safetensors_hydration() {
        let ric_kvs = [
            ("ricursive.input_layer_count", GgufValue::Uint32(1)),
            ("ricursive.recurrent_layer_count", GgufValue::Uint32(2)),
            ("ricursive.output_layer_count", GgufValue::Uint32(1)),
            ("ricursive.block_count", GgufValue::Uint32(4)),
            ("ricursive.num_loops", GgufValue::Uint32(4)),
            ("ricursive.embedding_length", GgufValue::Uint32(64)),
            ("ricursive.feed_forward_length", GgufValue::Uint32(128)),
            ("ricursive.attention.head_count", GgufValue::Uint32(4)),
            ("ricursive.attention.head_count_kv", GgufValue::Uint32(2)),
            ("ricursive.attention.key_length", GgufValue::Uint32(16)),
            ("ricursive.attention.value_length", GgufValue::Uint32(16)),
            ("ricursive.vocab_size", GgufValue::Uint32(32)),
            (
                "ricursive.recurrent_kv_cache_mode",
                GgufValue::String("last_loop"),
            ),
            ("ricursive.input_mix_scale", GgufValue::Float32(0.25)),
        ];
        let ric_gguf_bytes = create_synthetic_gguf_v3_with_kvs("ricursive", 32, &ric_kvs, &[]);
        let ric_gguf = GgufFile::parse(&ric_gguf_bytes).unwrap();
        let ric = RicursiveRecipe::from_gguf(&ric_gguf).unwrap();
        assert_eq!(ric.n_loops, 4);
        assert_eq!(ric.hidden_dim, 64);
        assert_eq!(ric.ffn_dim, 128);
        assert_eq!(ric.kv_cache_mode, DoryKvCacheMode::LastLoop);
        assert!((ric.input_mix_scale - 0.25).abs() < 1e-6);

        let ric_cfg = r#"{"model_type":"ricursive","n_input_layers":1,"n_recurrent_layers":2,"n_output_layers":1,"n_recurrent_loops":3,"hidden_size":32,"intermediate_size":64,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":16,"vocab_size":16,"input_mix_scale":0.75}"#;
        let ric_sf_bytes = create_synthetic_safetensors(
            &[("model_type", "ricursive"), ("config_json", ric_cfg)],
            &[("model.norm.weight", QuantType::F32, &[32], &ones_f32(32))],
        );
        let ric_sf = SafeTensorsFile::parse(&ric_sf_bytes).unwrap();
        let ric_from_sf = RicursiveRecipe::from_safetensors(&ric_sf).unwrap();
        assert_eq!(ric_from_sf.n_loops, 3);
        assert_eq!(ric_from_sf.vocab_size, 16);
        assert!((ric_from_sf.input_mix_scale - 0.75).abs() < 1e-6);

        let dom_kvs = [
            ("domynedge.input_layer_count", GgufValue::Uint32(1)),
            ("domynedge.recurrent_layer_count", GgufValue::Uint32(2)),
            ("domynedge.output_layer_count", GgufValue::Uint32(1)),
            ("domynedge.block_count", GgufValue::Uint32(4)),
            ("domynedge.num_loops", GgufValue::Uint32(3)),
            ("domynedge.embedding_length", GgufValue::Uint32(32)),
            ("domynedge.feed_forward_length", GgufValue::Uint32(64)),
            ("domynedge.attention.head_count", GgufValue::Uint32(2)),
            ("domynedge.attention.head_count_kv", GgufValue::Uint32(1)),
            ("domynedge.attention.key_length", GgufValue::Uint32(16)),
            ("domynedge.attention.sliding_window", GgufValue::Uint32(4)),
            ("domynedge.vocab_size", GgufValue::Uint32(16)),
            ("domynedge.loop_residual_scale", GgufValue::Float32(0.5)),
        ];
        let dom_gguf_bytes = create_synthetic_gguf_v3_with_kvs("domynedge", 32, &dom_kvs, &[]);
        let dom_gguf = GgufFile::parse(&dom_gguf_bytes).unwrap();
        let dom = DomynEdgeRecipe::from_gguf(&dom_gguf).unwrap();
        assert_eq!(dom.n_loops, 3);
        assert_eq!(dom.sliding_window, Some(4));
        assert!((dom.loop_residual_scale - 0.5).abs() < 1e-6);

        let dom_sf_bytes = create_synthetic_safetensors(
            &[
                ("model_type", "domynedge"),
                ("n_input_layers", "1"),
                ("n_recurrent_layers", "2"),
                ("n_output_layers", "1"),
                ("n_recurrent_loops", "4"),
                ("hidden_size", "32"),
                ("intermediate_size", "64"),
                ("num_attention_heads", "2"),
                ("num_key_value_heads", "1"),
                ("head_dim", "16"),
                ("vocab_size", "16"),
                ("sliding_window", "8"),
                ("loop_residual_scale", "0.6"),
            ],
            &[("model.norm.weight", QuantType::F32, &[32], &ones_f32(32))],
        );
        let dom_sf = SafeTensorsFile::parse(&dom_sf_bytes).unwrap();
        let dom_from_sf = DomynEdgeRecipe::from_safetensors(&dom_sf).unwrap();
        assert_eq!(dom_from_sf.n_loops, 4);
        assert_eq!(dom_from_sf.sliding_window, Some(8));
        assert!((dom_from_sf.loop_residual_scale - 0.6).abs() < 1e-6);
    }

    #[test]
    fn test_ricursive_loop_scaling_and_prefill_decode_parity() {
        let base_spec = compact_ricursive(1).as_spec();
        let weights = build_compact_weights(base_spec, QuantType::F32, false, None);

        let mut final_logits = Vec::new();
        for loops in [1_u32, 2_u32, 4_u32] {
            let recipe = compact_ricursive(loops);
            let cache = recipe.build_physical_cache(&weights).unwrap();
            let recipe = recipe.with_physical_cache(cache).unwrap();
            let kv_len = recipe.kv_geometry(8).unwrap().required_f32_len().unwrap();

            let mut kv_pf = vec![0.0_f32; kv_len];
            let mut logits_pf = vec![0.0_f32; recipe.vocab_size];
            let mut ctx_pf =
                ExecutionContext::new(&[1, 2, 3], 8, &mut logits_pf, &mut kv_pf).unwrap();
            recipe.prefill_step(&mut ctx_pf, &weights).unwrap();

            let mut kv_dc = vec![0.0_f32; kv_len];
            let mut logits_dc = vec![0.0_f32; recipe.vocab_size];
            let mut ctx_dc = ExecutionContext::new(&[1], 8, &mut logits_dc, &mut kv_dc).unwrap();
            recipe.prefill_step(&mut ctx_dc, &weights).unwrap();
            ctx_dc.prepare_decode(2).unwrap();
            recipe.decode_step(&mut ctx_dc, &weights).unwrap();
            ctx_dc.prepare_decode(3).unwrap();
            recipe.decode_step(&mut ctx_dc, &weights).unwrap();

            for (a, b) in logits_pf.iter().zip(&logits_dc) {
                assert!(a.is_finite() && b.is_finite());
                assert!(
                    (a - b).abs() < 1e-4,
                    "ricursive loops={loops} prefill vs decode mismatch: {a} vs {b}"
                );
            }
            final_logits.push(logits_pf);
        }

        assert_ne!(final_logits[0], final_logits[1]);
        assert_ne!(final_logits[1], final_logits[2]);
    }

    #[test]
    fn test_domynedge_nvfp4_mxfp8_streaming_and_sliding_window_parity() {
        for (quant, hf_names, scale) in [
            (QuantType::NVFP4, true, Some(0.5_f32)),
            (QuantType::MXFP8, false, None),
        ] {
            let recipe = compact_domynedge(2, Some(2));
            let weights = build_compact_weights(recipe.as_spec(), quant, hf_names, scale);
            let cache = recipe.build_physical_cache(&weights).unwrap();
            let recipe = recipe.with_physical_cache(cache).unwrap();
            let kv_len = recipe.kv_geometry(8).unwrap().required_f32_len().unwrap();

            let mut kv_pf = vec![0.0_f32; kv_len];
            let mut logits_pf = vec![0.0_f32; recipe.vocab_size];
            let mut ctx_pf =
                ExecutionContext::new(&[0, 1, 2, 3], 8, &mut logits_pf, &mut kv_pf).unwrap();
            recipe.prefill_step(&mut ctx_pf, &weights).unwrap();

            let mut kv_dc = vec![0.0_f32; kv_len];
            let mut logits_dc = vec![0.0_f32; recipe.vocab_size];
            let mut ctx_dc = ExecutionContext::new(&[0], 8, &mut logits_dc, &mut kv_dc).unwrap();
            recipe.prefill_step(&mut ctx_dc, &weights).unwrap();
            for next_tok in [1_u32, 2_u32, 3_u32] {
                ctx_dc.prepare_decode(next_tok).unwrap();
                recipe.decode_step(&mut ctx_dc, &weights).unwrap();
            }

            assert!(logits_pf.iter().any(|&v| v.abs() > 1e-6));
            for (a, b) in logits_pf.iter().zip(&logits_dc) {
                assert!(a.is_finite() && b.is_finite());
                assert!(
                    (a - b).abs() < 1e-4,
                    "domynedge {quant} prefill vs decode mismatch: {a} vs {b}"
                );
            }
        }
    }

    #[test]
    fn test_ricursive_and_domynedge_negative_validation() {
        assert!(RicursiveRecipe::new().with_loops(0).is_err());
        assert!(
            RicursiveRecipe::new()
                .with_loops(RICURSIVE_MAX_LOOPS + 1)
                .is_err()
        );
        assert!(RicursiveRecipe::new().with_input_mix_scale(-0.1).is_err());
        assert!(
            RicursiveRecipe::new()
                .with_input_mix_scale(f32::NAN)
                .is_err()
        );
        assert!(DomynEdgeRecipe::new().with_loops(0).is_err());
        assert!(
            DomynEdgeRecipe::new()
                .with_loops(DOMYNEDGE_MAX_LOOPS + 1)
                .is_err()
        );
        assert!(DomynEdgeRecipe::new().with_sliding_window(Some(0)).is_err());
        assert!(
            DomynEdgeRecipe::new()
                .with_loop_residual_scale(0.0)
                .is_err()
        );
        assert!(
            DomynEdgeRecipe::new()
                .with_loop_residual_scale(f32::INFINITY)
                .is_err()
        );

        // Architecture mismatch in GGUF / SafeTensors config_json
        let bad_gguf_bytes = create_synthetic_gguf_v3_with_kvs("llama", 32, &[], &[]);
        let bad_gguf = GgufFile::parse(&bad_gguf_bytes).unwrap();
        assert!(RicursiveRecipe::from_gguf(&bad_gguf).is_err());
        assert!(DomynEdgeRecipe::from_gguf(&bad_gguf).is_err());

        // block_count mismatch
        let bad_blk_bytes = create_synthetic_gguf_v3_with_kvs(
            "ricursive",
            32,
            &[
                ("ricursive.input_layer_count", GgufValue::Uint32(1)),
                ("ricursive.recurrent_layer_count", GgufValue::Uint32(2)),
                ("ricursive.output_layer_count", GgufValue::Uint32(1)),
                ("ricursive.block_count", GgufValue::Uint32(5)),
            ],
            &[],
        );
        let bad_blk = GgufFile::parse(&bad_blk_bytes).unwrap();
        assert!(RicursiveRecipe::from_gguf(&bad_blk).is_err());

        // Cross-architecture cache rejection
        let ric = compact_ricursive(1);
        let dom = compact_domynedge(1, Some(2));
        let ric_w = build_compact_weights(ric.as_spec(), QuantType::F32, false, None);
        let ric_cache = ric.build_physical_cache(&ric_w).unwrap();
        assert!(dom.clone().with_physical_cache(ric_cache).is_err());

        // Non-finite NVFP4 weight_scale_2 fails closed
        let mut bad_nv = build_compact_weights(dom.as_spec(), QuantType::NVFP4, false, Some(1.0));
        bad_nv.insert(
            "blk.0.attn_q.weight.weight_scale_2",
            QuantType::F32,
            vec![1],
            f32::NAN.to_le_bytes().to_vec(),
        );
        assert!(dom.build_physical_cache(&bad_nv).is_err());

        // Empty weights fail closed on build_physical_cache, pass synthetic forward
        assert!(dom.build_physical_cache(&EmptyWeights).is_err());
        let mut logits = vec![0.0_f32; dom.vocab_size];
        let mut kv = vec![0.0_f32; 16];
        let mut ctx = ExecutionContext::new(&[0, 1], 4, &mut logits, &mut kv).unwrap();
        dom.prefill_step(&mut ctx, &EmptyWeights).unwrap();
        assert_eq!(ctx.position(), 2);

        // Out-of-range token and short KV cache fail closed
        let mut bad_ctx = ExecutionContext::new(&[99], 4, &mut logits, &mut kv).unwrap();
        assert!(dom.prefill_step(&mut bad_ctx, &EmptyWeights).is_err());
        let mut short_kv = vec![0.0_f32; 1];
        let mut short_ctx = ExecutionContext::new(&[0], 4, &mut logits, &mut short_kv).unwrap();
        assert!(dom.prefill_step(&mut short_ctx, &ric_w).is_err());

        // Unsupported quant fails validate_model
        let mut bad_q_w = build_compact_weights(ric.as_spec(), QuantType::F32, false, None);
        bad_q_w.insert(
            "blk.0.attn_q.weight",
            QuantType::MXFP4,
            vec![32, 32],
            vec![0_u8; 17 * 32],
        );
        assert!(ric.build_physical_cache(&bad_q_w).is_err());
    }
}
