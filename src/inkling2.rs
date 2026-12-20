//! HuggingFace/llama.cpp `inkling2` and `inkling2_loop` architecture recipes for `Dory`.
//!
//! Implements [`ArchRecipe`] for `inkling2` and `inkling2_loop` checkpoints, including:
//! - Padded vs unpadded vocabulary slicing (`vocab_size` vs `vocab_size_unpadded`) and optional
//!   final logit softcapping;
//! - Block attention depth residuals (`attn_res.block_size`, `attn_res_query`, `ffn_res_query`,
//!   `output_res_query`), causal short convolutions (`shortconv.l_cache`, `attn_k_conv`,
//!   `attn_v_conv`, `attn_post_conv`, `ffn_post_conv`, dynamic per-head `conv_proj`);
//! - `L2` QK clipping (`attn_q_clip`, `qk_clip`), V `RMSNorm`, log-scaled positions (`tau`), sink
//!   logits (`attn_sink_proj`), and relative position bias (`attn_rel`, `attn_rel_bias`,
//!   `attn_rel_clip`);
//! - `SiTu` gated `MoE` experts (`ffn_gate_up_exps`, `ffn_down_exps`, `ffn_gate_inp`, optional
//!   `ffn_exp_probs_b`) with `beta * tanh(gate / beta) * sigmoid(gate) * (lb > 0 ? lb * tanh(up / lb) : up)`;
//! - Looped core depth `[loop.start, loop.end)` repeated `loop.count` times with controller
//!   (`loop_msg_query`, `loop_*_ctrl_{down,gain,forget}`) and optional step-indexed sigmoid gates
//!   (`attn_gate.{step}`, `ffn_loop_gate.{step}`), expanding KV and recurrent conv slots per pass;
//! - `OnceLock`-cached 1D norms/scales, 8 `IQ*` quantization admission, and shared
//!   [`PreQuantizedInput`] / [`DoryBatchAct`] batched prefill projections.

use std::cell::RefCell;
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex, PoisonError};

use jero_core::{
    ArchRecipe, ExecutionContext, GgufArray, GgufFile, GgufValue, K3Error, KvCacheView, KvGeometry,
    ModelMetadata, ModelWeights, QuantType, TensorView,
};
#[cfg(feature = "with-kernels")]
use jero_kernels_rvv::PreQuantizedInput;
#[cfg(not(miri))]
use rayon::prelude::*;

use crate::physical_cache::{AlignedF32Vec, DoryBatchAct, DoryCachedWeight};
use crate::quant;
use crate::recipe::DoryRecipe;

const DEFAULT_EPS: f32 = 1.0e-6;

/// Architecture recipe for `inkling2` and looped `inkling2_loop` checkpoints.
#[derive(Debug, Clone, PartialEq)]
pub struct Inkling2Recipe {
    /// Canonical architecture tag (`"inkling2"` or `"inkling2_loop"`).
    pub architecture: &'static str,
    /// Number of physical layers (`n_phys`).
    pub num_layers: u32,
    /// Model embedding dimension (`n_embd`).
    pub hidden_dim: u32,
    /// Feed-forward / expert intermediate dimension (`n_ff_exp`).
    pub ffn_dim: u32,
    /// Number of query attention heads (`n_head`).
    pub num_heads: u32,
    /// Number of key-value attention heads (`n_head_kv`).
    pub num_kv_heads: u32,
    /// Attention head dimension (`key_length`).
    pub head_dim: u32,
    /// Total routed expert count (`0` for dense FFN fallback).
    pub num_experts: u32,
    /// Active experts routed per token.
    pub num_experts_per_tok: u32,
    /// Scaling factor applied to normalized router expert weights.
    pub expert_weights_scale: f32,
    /// RMS normalization epsilon (`attention.layer_norm_rms_epsilon`).
    pub rms_eps: f32,
    /// Maximum L2 norm threshold applied to Q/K head vectors (`attention.qk_clip`).
    pub qk_clip: f32,
    /// Relative position projection vector width per head (`attention.relative_length`).
    pub relative_length: u32,
    /// Maximum distance covered by relative position bias (`attention.relative_extent`).
    pub relative_extent: u32,
    /// Maximum L2 norm threshold applied to R vectors (`attention.relative_clip`).
    pub relative_clip: f32,
    /// Minimum sequence divisor for log position scaling (`attention.log_scale_floor`).
    pub log_scale_floor: u32,
    /// Log position scaling strength (`attention.log_scale_alpha`).
    pub log_scale_alpha: f32,
    /// Number of layers per attention-residual block (`attn_res.block_size`).
    pub attn_res_block_size: u32,
    /// Kernel width of causal short convolutions (`shortconv.l_cache >= 2`).
    pub shortconv_l_cache: u32,
    /// Sliding-window span for SWA layers (`attention.sliding_window`).
    pub sliding_window: u32,
    /// Per-physical-layer SWA flag (`attention.sliding_window_pattern`).
    pub swa_pattern: Vec<bool>,
    /// `SiTu` gate nonlinearity saturation parameter `beta` (`activation.situ_beta`).
    pub situ_beta: f32,
    /// `SiTu` up-branch linear clipping `lb` (`activation.situ_linear_beta`; `<= 0` leaves linear).
    pub situ_linear_beta: f32,
    /// Optional final logit softcapping threshold (`0.0` disables).
    pub final_logit_softcapping: f32,
    /// Padded token embedding / LM head vocabulary rows (`vocab_size`).
    pub vocab_size_padded: usize,
    /// Unpadded effective vocabulary rows returned in output logits (`vocab_size_unpadded`).
    pub vocab_size_unpadded: usize,
    /// First physical layer index of the looped core (`loop.start`).
    pub loop_start: u32,
    /// Exclusive physical layer end of the looped core (`loop.end`).
    pub loop_end: u32,
    /// Number of recurrent loop passes executed over `[loop_start, loop_end)` (`loop.count`).
    pub loop_count: u32,
    /// Controller low-rank bottleneck dimension (`loop.gate_rank`).
    pub loop_gate_rank: u32,
    /// Whether variable pass counts are permitted (`loop.varying`).
    pub loop_varying: bool,
    /// Optional worker thread partition override.
    pub worker_partitions: Option<usize>,
}

impl Default for Inkling2Recipe {
    fn default() -> Self {
        Self::new()
    }
}

impl Inkling2Recipe {
    /// Creates a default `inkling2` recipe (`const fn` for static capability tables).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            architecture: "inkling2",
            num_layers: 1,
            hidden_dim: 2048,
            ffn_dim: 4096,
            num_heads: 16,
            num_kv_heads: 4,
            head_dim: 128,
            num_experts: 8,
            num_experts_per_tok: 2,
            expert_weights_scale: 1.0,
            rms_eps: DEFAULT_EPS,
            qk_clip: 1.0,
            relative_length: 8,
            relative_extent: 64,
            relative_clip: 1.0,
            log_scale_floor: 64,
            log_scale_alpha: 0.1,
            attn_res_block_size: 1,
            shortconv_l_cache: 4,
            sliding_window: 0,
            swa_pattern: Vec::new(),
            situ_beta: 1.0,
            situ_linear_beta: 0.0,
            final_logit_softcapping: 0.0,
            vocab_size_padded: 32_768,
            vocab_size_unpadded: 32_000,
            loop_start: 0,
            loop_end: 0,
            loop_count: 1,
            loop_gate_rank: 0,
            loop_varying: false,
            worker_partitions: None,
        }
    }

    /// Creates a default `inkling2_loop` recipe (`const fn` for static capability tables).
    #[must_use]
    pub const fn new_loop() -> Self {
        let mut recipe = Self::new();
        recipe.architecture = "inkling2_loop";
        recipe.loop_count = 2;
        recipe.loop_gate_rank = 16;
        recipe
    }

    /// Returns total physical+looped KV and recurrent state slot count required across passes.
    #[must_use]
    pub const fn cache_slot_count(&self) -> usize {
        let n_phys = self.num_layers as usize;
        if self.loop_count <= 1 || self.loop_end <= self.loop_start {
            return n_phys;
        }
        let extra_passes = (self.loop_count - 1) as usize;
        let core_len = (self.loop_end - self.loop_start) as usize;
        n_phys.saturating_add(extra_passes.saturating_mul(core_len))
    }

    /// Maps `(pass, phys_layer)` to its isolated KV/shortconv cache slot index.
    #[must_use]
    pub const fn cache_slot_for(&self, pass: u32, phys_layer: usize) -> usize {
        if pass == 0 || self.loop_end <= self.loop_start {
            return phys_layer;
        }
        let n_phys = self.num_layers as usize;
        let core_start = self.loop_start as usize;
        let core_len = (self.loop_end - self.loop_start) as usize;
        n_phys + ((pass - 1) as usize) * core_len + phys_layer.saturating_sub(core_start)
    }

    /// Returns whether physical layer `phys_layer` uses Sliding Window Attention.
    #[must_use]
    pub fn layer_is_swa(&self, phys_layer: usize) -> bool {
        self.swa_pattern
            .get(phys_layer)
            .copied()
            .unwrap_or(self.sliding_window > 0)
    }

    /// Returns the total shortconv channel count per cache slot (`2 * kv_dim + 2 * hidden_dim`).
    #[must_use]
    pub const fn shortconv_channel_count(&self) -> usize {
        let kv_dim = (self.num_kv_heads as usize).saturating_mul(self.head_dim as usize);
        2 * kv_dim + 2 * (self.hidden_dim as usize)
    }

    /// Computes [`KvGeometry`] covering all physical and looped cache slots for `seq_capacity`.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::CapabilityMismatch`] on zero heads/dimensions or invalid KV layout.
    pub fn kv_geometry(&self, seq_capacity: usize) -> Result<KvGeometry, K3Error> {
        let slots = self.cache_slot_count().max(1);
        let kv_heads = (self.num_kv_heads as usize).max(1);
        let head_dim = (self.head_dim as usize).max(2);
        KvGeometry::new(slots, kv_heads, head_dim, seq_capacity, None)
    }

    /// Hydrates an [`Inkling2Recipe`] from generic GGUF [`ModelMetadata`].
    #[must_use]
    pub fn from_metadata(meta: &ModelMetadata) -> Self {
        let mut recipe = if meta.architecture() == "inkling2_loop" {
            Self::new_loop()
        } else {
            Self::new()
        };

        if meta.layer_count() > 0
            && let Ok(layers) = u32::try_from(meta.layer_count())
        {
            recipe.num_layers = layers;
        }
        if meta.embedding_dim() > 0
            && let Ok(embd) = u32::try_from(meta.embedding_dim())
        {
            recipe.hidden_dim = embd;
        }
        if let Some(ffn) = meta
            .expert_feed_forward_length()
            .or_else(|| meta.feed_forward_length())
            .filter(|&v| v > 0)
            && let Ok(ffn_u32) = u32::try_from(ffn)
        {
            recipe.ffn_dim = ffn_u32;
        }
        if meta.head_count() > 0
            && let Ok(hq) = u32::try_from(meta.head_count())
        {
            recipe.num_heads = hq;
        }
        if meta.head_count_kv() > 0
            && let Ok(hkv) = u32::try_from(meta.head_count_kv())
        {
            recipe.num_kv_heads = hkv;
        }
        if let Some(kd) = meta.key_length().filter(|&v| v >= 2)
            && let Ok(kd_u32) = u32::try_from(kd)
        {
            recipe.head_dim = kd_u32;
        } else if let Some(d) = recipe.hidden_dim.checked_div(recipe.num_heads) {
            recipe.head_dim = d.max(2);
        }
        if let Some(ec) = meta.expert_count()
            && let Ok(ec_u32) = u32::try_from(ec)
        {
            recipe.num_experts = ec_u32;
        }
        if let Some(used) = meta.expert_used_count()
            && let Ok(used_u32) = u32::try_from(used)
        {
            recipe.num_experts_per_tok = used_u32;
        }
        if let Some(eps) = meta.rms_norm_eps().filter(|v| v.is_finite() && *v > 0.0) {
            recipe.rms_eps = eps;
        }
        if let Some(sw) = meta.sliding_window()
            && let Ok(sw_u32) = u32::try_from(sw)
        {
            recipe.sliding_window = sw_u32;
        }
        if let Some(v) = meta.vocab_size().filter(|&v| v > 0) {
            recipe.vocab_size_padded = v;
            recipe.vocab_size_unpadded = v;
        }
        if let Some(ls) = meta.loop_start()
            && let Ok(ls_u32) = u32::try_from(ls)
        {
            recipe.loop_start = ls_u32;
        }
        if let Some(le) = meta.loop_end()
            && let Ok(le_u32) = u32::try_from(le)
        {
            recipe.loop_end = le_u32;
        }
        if let Some(lc) = meta.loop_count().filter(|&v| v > 0)
            && let Ok(lc_u32) = u32::try_from(lc)
        {
            recipe.loop_count = lc_u32;
        }
        recipe
    }

    /// Hydrates an [`Inkling2Recipe`] from a parsed [`GgufFile`].
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::CapabilityMismatch`] if `gguf.architecture()` is not `"inkling2"` or
    /// `"inkling2_loop"`, or if required parameters fail validation.
    #[expect(
        clippy::too_many_lines,
        reason = "hydrates all inkling2/inkling2_loop scalar and array GGUF metadata fields in one pass"
    )]
    pub fn from_gguf(gguf: &GgufFile<'_>) -> Result<Self, K3Error> {
        let arch = gguf.architecture();
        if !matches!(arch, "inkling2" | "inkling2_loop") {
            return Err(K3Error::CapabilityMismatch {
                architecture: arch.to_owned(),
                reason: format!(
                    "Inkling2Recipe supports 'inkling2' and 'inkling2_loop', got '{arch}'"
                ),
            });
        }

        let mut recipe = Self::from_metadata(gguf.metadata());
        recipe.architecture = if arch == "inkling2_loop" {
            "inkling2_loop"
        } else {
            "inkling2"
        };

        if let Some(hq) =
            read_u32_or_first_arr(gguf, arch, "attention.head_count").filter(|&v| v > 0)
        {
            recipe.num_heads = hq;
        }
        if let Some(hkv) =
            read_u32_or_first_arr(gguf, arch, "attention.head_count_kv").filter(|&v| v > 0)
        {
            recipe.num_kv_heads = hkv;
        }
        if let Some(kd) = read_u32_or_first_arr(gguf, arch, "attention.key_length")
            .or_else(|| read_u32_or_first_arr(gguf, arch, "attention.key_length_swa"))
            .filter(|&v| v >= 2)
        {
            recipe.head_dim = kd;
        } else if gguf.metadata().key_length().is_none()
            && let Some(d) = recipe.hidden_dim.checked_div(recipe.num_heads)
        {
            recipe.head_dim = d.max(2);
        }
        if let Some(ffn) = read_u32_or_first_arr(gguf, arch, "expert_feed_forward_length")
            .or_else(|| read_u32_or_first_arr(gguf, arch, "feed_forward_length"))
            .filter(|&v| v > 0)
        {
            recipe.ffn_dim = ffn;
        }
        if let Some(v) = read_positive_f32(gguf, arch, "attention.qk_clip") {
            recipe.qk_clip = v;
        }
        if let Some(v) =
            read_positive_u32_any(gguf, arch, &["attn_res.block_size", "attn_res_block_size"])
        {
            recipe.attn_res_block_size = v;
        }
        if let Some(v) = read_positive_u32(gguf, arch, "shortconv.l_cache") {
            recipe.shortconv_l_cache = v;
        }
        if let Some(v) = read_u32_or_first_arr(gguf, arch, "attention.relative_length")
            .or_else(|| read_u32_or_first_arr(gguf, arch, "relative_length"))
            .filter(|&v| v > 0)
        {
            recipe.relative_length = v;
        }
        if let Some(v) = read_u32_or_first_arr(gguf, arch, "attention.relative_extent")
            .or_else(|| read_u32_or_first_arr(gguf, arch, "relative_extent"))
            .filter(|&v| v > 0)
        {
            recipe.relative_extent = v;
        }
        if let Some(v) = read_positive_f32(gguf, arch, "attention.relative_clip") {
            recipe.relative_clip = v;
        }
        if let Some(v) = read_positive_u32(gguf, arch, "attention.log_scale_floor") {
            recipe.log_scale_floor = v;
        }
        if let Some(v) = read_nonneg_f32(gguf, arch, "attention.log_scale_alpha") {
            recipe.log_scale_alpha = v;
        }
        if let Some(v) = read_positive_u32(gguf, arch, "vocab_size") {
            recipe.vocab_size_padded = v as usize;
        }
        if let Some(v) = read_positive_u32(gguf, arch, "vocab_size_unpadded") {
            recipe.vocab_size_unpadded = v as usize;
        } else {
            recipe.vocab_size_unpadded = recipe.vocab_size_padded;
        }
        if let Some(v) = read_positive_f32(gguf, arch, "activation.situ_beta") {
            recipe.situ_beta = v;
        }
        if let Some(v) = read_nonneg_f32(gguf, arch, "activation.situ_linear_beta") {
            recipe.situ_linear_beta = v;
        }
        if let Some(v) = read_positive_f32(gguf, arch, "expert_weights_scale") {
            recipe.expert_weights_scale = v;
        }
        if let Some(v) = read_nonneg_f32(gguf, arch, "final_logit_softcapping") {
            recipe.final_logit_softcapping = v;
        }
        if let Some(pattern) = read_bool_pattern(gguf, arch, "attention.sliding_window_pattern") {
            recipe.swa_pattern = pattern;
        }
        if let Some(v) = read_nonneg_u32(gguf, arch, "loop.start") {
            recipe.loop_start = v;
        }
        if let Some(v) = read_nonneg_u32(gguf, arch, "loop.end") {
            recipe.loop_end = v;
        }
        if let Some(v) = read_positive_u32(gguf, arch, "loop.count") {
            recipe.loop_count = v;
        }
        if let Some(v) = read_nonneg_u32(gguf, arch, "loop.gate_rank") {
            recipe.loop_gate_rank = v;
        }
        if let Some(v) = gguf
            .metadata_value(&format!("{arch}.loop.varying"))
            .and_then(GgufValue::as_bool)
        {
            recipe.loop_varying = v;
        }

        recipe.validate_hyperparams()?;
        Ok(recipe)
    }

    fn validate_hyperparams(&self) -> Result<(), K3Error> {
        let arch = self.architecture;
        if self.num_layers == 0
            || self.hidden_dim < 2
            || self.ffn_dim == 0
            || self.num_heads == 0
            || self.num_kv_heads == 0
            || self.num_kv_heads > self.num_heads
            || self.num_heads % self.num_kv_heads != 0
            || self.head_dim < 2
            || self.attn_res_block_size == 0
            || self.shortconv_l_cache < 2
            || self.relative_length == 0
            || self.relative_extent == 0
            || self.log_scale_floor == 0
            || self.vocab_size_unpadded == 0
            || self.vocab_size_padded < self.vocab_size_unpadded
        {
            return Err(K3Error::CapabilityMismatch {
                architecture: arch.to_owned(),
                reason: "invalid Inkling2 hyperparameter dimensions or vocabulary bounds"
                    .to_owned(),
            });
        }
        if !self.rms_eps.is_finite()
            || self.rms_eps <= 0.0
            || !self.qk_clip.is_finite()
            || self.qk_clip <= 0.0
            || !self.relative_clip.is_finite()
            || self.relative_clip <= 0.0
            || !self.situ_beta.is_finite()
            || self.situ_beta <= 0.0
            || !self.situ_linear_beta.is_finite()
            || self.situ_linear_beta < 0.0
            || !self.log_scale_alpha.is_finite()
            || self.log_scale_alpha < 0.0
        {
            return Err(K3Error::CapabilityMismatch {
                architecture: arch.to_owned(),
                reason: "non-finite or out-of-range Inkling2 scaling hyperparameters".to_owned(),
            });
        }
        if self.architecture == "inkling2_loop" {
            let min_passes = if self.loop_varying { 1 } else { 2 };
            if self.loop_count < min_passes
                || self.loop_start >= self.loop_end
                || self.loop_end > self.num_layers
                || self.loop_start % self.attn_res_block_size != 0
                || self.loop_end % self.attn_res_block_size != 0
            {
                return Err(K3Error::CapabilityMismatch {
                    architecture: arch.to_owned(),
                    reason: format!(
                        "invalid loop core [{}, {}) block {} passes {} for {} layers",
                        self.loop_start,
                        self.loop_end,
                        self.attn_res_block_size,
                        self.loop_count,
                        self.num_layers
                    ),
                });
            }
        }
        Ok(())
    }
}

impl ArchRecipe for Inkling2Recipe {
    fn architecture_id(&self) -> &'static str {
        self.architecture
    }

    fn recipe_version(&self) -> &'static str {
        "1.0.0"
    }

    fn target_layouts(&self) -> &'static [&'static str] {
        &["native", "ime_tile_8x16"]
    }

    fn supports_quant(&self, quant: QuantType) -> bool {
        DoryRecipe::is_supported_quant(quant)
    }

    fn validate_model(
        &self,
        metadata: &ModelMetadata,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        let arch = metadata.architecture();
        if !matches!(arch, "inkling2" | "inkling2_loop") {
            return Err(K3Error::CapabilityMismatch {
                architecture: arch.to_owned(),
                reason: format!("Inkling2Recipe cannot validate architecture '{arch}'"),
            });
        }
        self.validate_hyperparams()?;
        for desc in metadata.tensors() {
            if !self.supports_quant(desc.quant()) {
                return Err(K3Error::unsupported_tensor_quant(
                    arch,
                    desc.name(),
                    desc.quant(),
                ));
            }
        }
        if weights.tensor_count() == 0 {
            return Ok(());
        }
        let _ = get_or_build_inkling2_cache(self, weights)?;
        Ok(())
    }

    fn prefill_step(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        let tokens = ctx.prompt_tokens().to_vec();
        if tokens.is_empty() {
            return Err(K3Error::CapabilityMismatch {
                architecture: self.architecture.to_owned(),
                reason: "prefill_step requires at least one prompt token".to_owned(),
            });
        }
        let start_pos = ctx.start_position();
        let end_pos =
            start_pos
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

        self.validate_hyperparams()?;
        let n_ctx = ctx.n_ctx();
        let compute_logits = ctx.compute_logits();
        let (logits, kv_cache, _) = ctx.buffers_and_scratch_mut();
        self.execute_forward(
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

    fn decode_step(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        let token = ctx
            .decode_token()
            .ok_or_else(|| K3Error::CapabilityMismatch {
                architecture: self.architecture.to_owned(),
                reason: "decode_step called without staged decode token".to_owned(),
            })?;
        let pos = ctx.position();
        if pos + 1 > ctx.n_ctx() {
            return Err(K3Error::ContextLengthExceeded {
                requested_tokens: pos + 1,
                max_context_tokens: ctx.n_ctx(),
            });
        }

        self.validate_hyperparams()?;
        let n_ctx = ctx.n_ctx();
        let compute_logits = ctx.compute_logits();
        let (logits, kv_cache, _) = ctx.buffers_and_scratch_mut();
        self.execute_forward(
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
}

fn read_nonneg_u32(gguf: &GgufFile<'_>, arch: &str, suffix: &str) -> Option<u32> {
    gguf.metadata_value(&format!("{arch}.{suffix}"))
        .and_then(GgufValue::as_u64)
        .and_then(|v| u32::try_from(v).ok())
}

fn read_positive_u32(gguf: &GgufFile<'_>, arch: &str, suffix: &str) -> Option<u32> {
    read_nonneg_u32(gguf, arch, suffix).filter(|&v| v > 0)
}

fn read_positive_u32_any(gguf: &GgufFile<'_>, arch: &str, suffixes: &[&str]) -> Option<u32> {
    for &s in suffixes {
        if let Some(v) = read_positive_u32(gguf, arch, s) {
            return Some(v);
        }
    }
    None
}

fn read_u32_or_first_arr(gguf: &GgufFile<'_>, arch: &str, suffix: &str) -> Option<u32> {
    let val = gguf.metadata_value(&format!("{arch}.{suffix}"))?;
    if let Some(v) = val.as_u64().and_then(|u| u32::try_from(u).ok()) {
        return Some(v);
    }
    match val.as_array()? {
        GgufArray::Uint32(v) => v.iter().copied().find(|&x| x > 0),
        GgufArray::Int32(v) => v
            .iter()
            .filter(|&&x| x > 0)
            .find_map(|&x| u32::try_from(x).ok()),
        GgufArray::Uint64(v) => v
            .iter()
            .filter(|&&x| x > 0)
            .find_map(|&x| u32::try_from(x).ok()),
        GgufArray::Int64(v) => v
            .iter()
            .filter(|&&x| x > 0)
            .find_map(|&x| u32::try_from(x).ok()),
        _ => None,
    }
}

fn read_positive_f32(gguf: &GgufFile<'_>, arch: &str, suffix: &str) -> Option<f32> {
    gguf.metadata_value(&format!("{arch}.{suffix}"))
        .and_then(GgufValue::as_f32)
        .filter(|v| v.is_finite() && *v > 0.0)
}

fn read_nonneg_f32(gguf: &GgufFile<'_>, arch: &str, suffix: &str) -> Option<f32> {
    gguf.metadata_value(&format!("{arch}.{suffix}"))
        .and_then(GgufValue::as_f32)
        .filter(|v| v.is_finite() && *v >= 0.0)
}

fn read_bool_pattern(gguf: &GgufFile<'_>, arch: &str, suffix: &str) -> Option<Vec<bool>> {
    let arr = gguf
        .metadata_value(&format!("{arch}.{suffix}"))?
        .as_array()?;
    match arr {
        GgufArray::Bool(b) => Some(b.clone()),
        GgufArray::Uint32(v) => Some(v.iter().map(|&x| x != 0).collect()),
        GgufArray::Int32(v) => Some(v.iter().map(|&x| x != 0).collect()),
        GgufArray::Uint8(v) => Some(v.iter().map(|&x| x != 0).collect()),
        _ => None,
    }
}

#[derive(Debug, Clone)]
struct LoopControllerWeights {
    down: DoryCachedWeight,
    gain: DoryCachedWeight,
    forget: DoryCachedWeight,
}

#[derive(Debug, Clone)]
struct StepGatePair {
    attn_gate: Option<DoryCachedWeight>,
    ffn_gate: Option<DoryCachedWeight>,
}

#[derive(Debug, Clone)]
struct Inkling2MoeFfn {
    gate_inp: DoryCachedWeight,
    exp_probs_b: Option<AlignedF32Vec>,
    gate_up_exps_name: Option<String>,
    gate_exps_name: Option<String>,
    up_exps_name: Option<String>,
    down_exps_name: String,
}

#[derive(Debug, Clone)]
struct Inkling2DenseFfn {
    gate: DoryCachedWeight,
    up: DoryCachedWeight,
    down: DoryCachedWeight,
}

#[derive(Debug, Clone)]
enum Inkling2FfnWeights {
    Moe(Box<Inkling2MoeFfn>),
    Dense(Box<Inkling2DenseFfn>),
}

#[derive(Debug, Clone)]
struct Inkling2LayerCache {
    is_swa: bool,
    attn_norm: Option<AlignedF32Vec>,
    attn_q_inp_norm: Option<AlignedF32Vec>,
    attn_k_inp_norm: Option<AlignedF32Vec>,
    attn_v_inp_norm: Option<AlignedF32Vec>,
    wq: DoryCachedWeight,
    wk: DoryCachedWeight,
    wv: DoryCachedWeight,
    wo: DoryCachedWeight,
    wqkv_gate: Option<DoryCachedWeight>,
    attn_q_clip: Option<AlignedF32Vec>,
    attn_sink_proj: Option<DoryCachedWeight>,
    attn_rel: Option<DoryCachedWeight>,
    attn_rel_bias: Option<Vec<f32>>,
    attn_rel_bias_extent: usize,
    attn_rel_clip: Option<AlignedF32Vec>,
    attn_k_conv: Vec<f32>,
    attn_v_conv: Vec<f32>,
    attn_post_conv: Vec<f32>,
    attn_k_conv_proj: Option<DoryCachedWeight>,
    attn_v_conv_proj: Option<DoryCachedWeight>,
    attn_res_query: Option<Vec<f32>>,
    attn_res_n_queries: usize,
    ffn_norm: AlignedF32Vec,
    ffn_res_query: Option<Vec<f32>>,
    ffn_post_conv: Vec<f32>,
    ffn: Inkling2FfnWeights,
    loop_msg_query: Option<Vec<f32>>,
    loop_ctrls: Option<[LoopControllerWeights; 4]>,
    step_gates: HashMap<u32, StepGatePair>,
}

#[derive(Debug, Clone)]
struct Inkling2ModelCache {
    tok_norm: Option<AlignedF32Vec>,
    output_norm: AlignedF32Vec,
    output_res_query: Option<Vec<f32>>,
    lm_head: DoryCachedWeight,
    layers: Vec<Inkling2LayerCache>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Inkling2CacheKey {
    lead_ptr: usize,
    lead_len: usize,
    lead_fingerprint: u64,
    tensor_count: usize,
    architecture: &'static str,
    num_layers: u32,
    hidden_dim: u32,
    ffn_dim: u32,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    num_experts: u32,
    shortconv_l_cache: u32,
    relative_length: u32,
    sliding_window: u32,
    swa_pattern: Vec<bool>,
    loop_start: u32,
    loop_end: u32,
    loop_gate_rank: u32,
    vocab_padded: usize,
    loop_count: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct ConvStateKey {
    kv_ptr: usize,
    n_slots: usize,
    conv_channels: usize,
    n_layers: usize,
}

static INKLING2_MODEL_CACHE: Mutex<Option<(Inkling2CacheKey, Arc<Inkling2ModelCache>)>> =
    Mutex::new(None);

fn fingerprint_bytes(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    let head = &bytes[..bytes.len().min(64)];
    let tail_start = bytes.len().saturating_sub(64).max(head.len());
    for &b in head.iter().chain(&bytes[tail_start..]) {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn cache_key_for(recipe: &Inkling2Recipe, weights: &dyn ModelWeights) -> Inkling2CacheKey {
    let lead = weights
        .tensor("token_embd.weight")
        .or_else(|_| weights.tensor("output_norm.weight"));
    let (lead_ptr, lead_len, lead_fingerprint) = match lead {
        Ok(v) => (
            v.as_bytes().as_ptr().addr(),
            v.as_bytes().len(),
            fingerprint_bytes(v.as_bytes()),
        ),
        Err(_) => (0, 0, 0),
    };
    Inkling2CacheKey {
        lead_ptr,
        lead_len,
        lead_fingerprint,
        tensor_count: weights.tensor_count(),
        architecture: recipe.architecture,
        num_layers: recipe.num_layers,
        hidden_dim: recipe.hidden_dim,
        ffn_dim: recipe.ffn_dim,
        num_heads: recipe.num_heads,
        num_kv_heads: recipe.num_kv_heads,
        head_dim: recipe.head_dim,
        num_experts: recipe.num_experts,
        shortconv_l_cache: recipe.shortconv_l_cache,
        relative_length: recipe.relative_length,
        sliding_window: recipe.sliding_window,
        swa_pattern: recipe.swa_pattern.clone(),
        loop_start: recipe.loop_start,
        loop_end: recipe.loop_end,
        loop_gate_rank: recipe.loop_gate_rank,
        vocab_padded: recipe.vocab_size_padded,
        loop_count: recipe.loop_count,
    }
}

fn get_or_build_inkling2_cache(
    recipe: &Inkling2Recipe,
    weights: &dyn ModelWeights,
) -> Result<Arc<Inkling2ModelCache>, K3Error> {
    let key = cache_key_for(recipe, weights);
    {
        let guard = INKLING2_MODEL_CACHE
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some((cached_key, cached)) = guard.as_ref()
            && *cached_key == key
        {
            return Ok(Arc::clone(cached));
        }
    }
    let built = Arc::new(build_inkling2_cache(recipe, weights)?);
    let mut guard = INKLING2_MODEL_CACHE
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    *guard = Some((key, Arc::clone(&built)));
    Ok(built)
}

fn first_existing_tensor<'a>(
    weights: &'a dyn ModelWeights,
    names: &[String],
) -> Option<TensorView<'a>> {
    for n in names {
        if weights.contains_tensor(n)
            && let Ok(v) = weights.tensor(n)
        {
            return Some(v);
        }
    }
    None
}

fn decode_1d_opt(
    weights: &dyn ModelWeights,
    names: &[String],
    expected_len: usize,
) -> Result<Option<AlignedF32Vec>, K3Error> {
    let Some(view) = first_existing_tensor(weights, names) else {
        return Ok(None);
    };
    Ok(Some(AlignedF32Vec::decode_view_cached(
        &view,
        expected_len,
    )?))
}

fn decode_flat_f32(view: &TensorView<'_>, expected_elems: usize) -> Result<Vec<f32>, K3Error> {
    let actual = view.num_elements();
    if actual != expected_elems {
        return Err(K3Error::TensorBoundsError {
            tensor_name: view.name().to_owned(),
            offset: view.offset(),
            byte_len: view.byte_len(),
            buffer_len: view.as_bytes().len(),
            reason: format!("expected {expected_elems} elements, got {actual}"),
        });
    }
    if !matches!(
        view.quant(),
        QuantType::F32 | QuantType::F16 | QuantType::BF16
    ) && view.shape().len() == 2
        && view.shape()[0] > 0
        && view.shape()[1] > 0
    {
        let cols = view.shape()[0];
        let rows = view.shape()[1];
        let mut out = vec![0.0_f32; rows * cols];
        for r in 0..rows {
            quant::dequantize_row_to_f32(view, r, cols, &mut out[r * cols..(r + 1) * cols])?;
        }
        return Ok(out);
    }
    let cached = AlignedF32Vec::decode_view_cached(view, expected_elems)?;
    Ok(cached.as_slice().to_vec())
}

fn decode_conv_kernel(
    weights: &dyn ModelWeights,
    name: &str,
    n_conv: usize,
    channels: usize,
) -> Result<Vec<f32>, K3Error> {
    if !weights.contains_tensor(name) {
        let mut identity = vec![0.0_f32; channels * n_conv];
        for c in 0..channels {
            identity[c * n_conv + (n_conv - 1)] = 1.0;
        }
        return Ok(identity);
    }
    let view = weights.tensor(name)?;
    decode_flat_f32(&view, n_conv * channels)
}

#[expect(
    clippy::similar_names,
    clippy::too_many_lines,
    reason = "validates and hydrates per-layer Inkling2 tensors"
)]
fn build_inkling2_cache(
    recipe: &Inkling2Recipe,
    weights: &dyn ModelWeights,
) -> Result<Inkling2ModelCache, K3Error> {
    let hidden = recipe.hidden_dim as usize;
    let ffn_dim = recipe.ffn_dim as usize;
    let n_heads = recipe.num_heads as usize;
    let n_kv = recipe.num_kv_heads as usize;
    let head_dim = recipe.head_dim as usize;
    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv * head_dim;
    let n_conv = recipe.shortconv_l_cache as usize;
    let n_rel = recipe.relative_length as usize;

    let tok_norm = decode_1d_opt(
        weights,
        &[
            "token_embd_norm.weight".to_owned(),
            "token_embd_norm".to_owned(),
            "tok_norm.weight".to_owned(),
        ],
        hidden,
    )?;
    let out_norm_v = weights.tensor("output_norm.weight")?;
    let output_norm = AlignedF32Vec::decode_view_cached(&out_norm_v, hidden)?;
    let output_res_query = decode_1d_opt(
        weights,
        &[
            "output_res_query.weight".to_owned(),
            "output_res_query".to_owned(),
        ],
        hidden,
    )?
    .map(|v| v.as_slice().to_vec());

    let lm_view = if weights.contains_tensor("output.weight") {
        weights.tensor("output.weight")?
    } else {
        weights.tensor("token_embd.weight")?
    };
    let lm_head = DoryCachedWeight::from_tensor_view(&lm_view, recipe.vocab_size_padded, hidden)?;

    let n_phys = recipe.num_layers as usize;
    let mut layers = Vec::with_capacity(n_phys);
    for il in 0..n_phys {
        let is_swa = recipe.layer_is_swa(il);
        let wq = DoryCachedWeight::load_from_weights(
            weights,
            &format!("blk.{il}.attn_q.weight"),
            q_dim,
            hidden,
        )?;
        let wk = DoryCachedWeight::load_from_weights(
            weights,
            &format!("blk.{il}.attn_k.weight"),
            kv_dim,
            hidden,
        )?;
        let wv = DoryCachedWeight::load_from_weights(
            weights,
            &format!("blk.{il}.attn_v.weight"),
            kv_dim,
            hidden,
        )?;
        let wo = DoryCachedWeight::load_from_weights(
            weights,
            &format!("blk.{il}.attn_output.weight"),
            hidden,
            q_dim,
        )?;
        let wqkv_gate = if weights.contains_tensor(&format!("blk.{il}.attn_gate.weight")) {
            Some(DoryCachedWeight::load_from_weights(
                weights,
                &format!("blk.{il}.attn_gate.weight"),
                q_dim,
                hidden,
            )?)
        } else {
            None
        };

        let attn_norm = decode_1d_opt(weights, &[format!("blk.{il}.attn_norm.weight")], hidden)?;
        let attn_q_inp_norm = decode_1d_opt(
            weights,
            &[format!("blk.{il}.attn_q_inp_norm.weight")],
            hidden,
        )?;
        let attn_k_inp_norm = decode_1d_opt(
            weights,
            &[format!("blk.{il}.attn_k_inp_norm.weight")],
            hidden,
        )?;
        let attn_v_inp_norm = decode_1d_opt(
            weights,
            &[format!("blk.{il}.attn_v_inp_norm.weight")],
            hidden,
        )?;

        let attn_q_clip = decode_1d_opt(weights, &[format!("blk.{il}.attn_q_clip.weight")], q_dim)?;
        let attn_rel_clip = decode_1d_opt(
            weights,
            &[format!("blk.{il}.attn_rel_clip.weight")],
            n_rel * n_heads,
        )?;

        let attn_sink_proj = if weights.contains_tensor(&format!("blk.{il}.attn_sink_proj.weight"))
        {
            Some(DoryCachedWeight::load_from_weights(
                weights,
                &format!("blk.{il}.attn_sink_proj.weight"),
                n_heads,
                hidden,
            )?)
        } else {
            None
        };
        let attn_rel = if weights.contains_tensor(&format!("blk.{il}.attn_rel.weight")) {
            Some(DoryCachedWeight::load_from_weights(
                weights,
                &format!("blk.{il}.attn_rel.weight"),
                n_rel * n_heads,
                hidden,
            )?)
        } else {
            None
        };
        let (attn_rel_bias, attn_rel_bias_extent) = if let Some(rel_b) = first_existing_tensor(
            weights,
            &[
                format!("blk.{il}.attn_rel_bias.weight"),
                format!("blk.{il}.attn_rel_bias"),
            ],
        ) {
            let ext = if rel_b.shape().len() == 2 && rel_b.shape()[0] == n_rel {
                rel_b.shape()[1]
            } else {
                (rel_b.num_elements() / n_rel).max(1)
            };
            (Some(decode_flat_f32(&rel_b, n_rel * ext)?), ext)
        } else {
            (None, 0)
        };

        let attn_k_conv = decode_conv_kernel(
            weights,
            &format!("blk.{il}.attn_k_conv.weight"),
            n_conv,
            kv_dim,
        )?;
        let attn_v_conv = decode_conv_kernel(
            weights,
            &format!("blk.{il}.attn_v_conv.weight"),
            n_conv,
            kv_dim,
        )?;
        let attn_post_conv = decode_conv_kernel(
            weights,
            &format!("blk.{il}.attn_post_conv.weight"),
            n_conv,
            hidden,
        )?;
        let ffn_post_conv = decode_conv_kernel(
            weights,
            &format!("blk.{il}.ffn_post_conv.weight"),
            n_conv,
            hidden,
        )?;

        let attn_k_conv_proj =
            if !is_swa && weights.contains_tensor(&format!("blk.{il}.attn_k_conv_proj.weight")) {
                Some(DoryCachedWeight::load_from_weights(
                    weights,
                    &format!("blk.{il}.attn_k_conv_proj.weight"),
                    n_conv * n_kv,
                    hidden,
                )?)
            } else {
                None
            };
        let attn_v_conv_proj =
            if !is_swa && weights.contains_tensor(&format!("blk.{il}.attn_v_conv_proj.weight")) {
                Some(DoryCachedWeight::load_from_weights(
                    weights,
                    &format!("blk.{il}.attn_v_conv_proj.weight"),
                    n_conv * n_kv,
                    hidden,
                )?)
            } else {
                None
            };

        let expected_res_q = if is_swa { 1 } else { 3 };
        let (attn_res_query, attn_res_n_queries) = if let Some(rq) = first_existing_tensor(
            weights,
            &[
                format!("blk.{il}.attn_res_query.weight"),
                format!("blk.{il}.attn_res_query"),
            ],
        ) {
            let n_q = (rq.num_elements() / hidden).max(1);
            (Some(decode_flat_f32(&rq, n_q * hidden)?), n_q)
        } else {
            (None, expected_res_q)
        };

        let ffn_res_query = if let Some(fq) = first_existing_tensor(
            weights,
            &[
                format!("blk.{il}.ffn_res_query.weight"),
                format!("blk.{il}.ffn_res_query"),
            ],
        ) {
            Some(decode_flat_f32(&fq, hidden)?)
        } else {
            None
        };

        let ffn_norm_v = weights.tensor(&format!("blk.{il}.ffn_norm.weight"))?;
        let ffn_norm = AlignedF32Vec::decode_view_cached(&ffn_norm_v, hidden)?;

        let ffn = if recipe.num_experts > 0
            && weights.contains_tensor(&format!("blk.{il}.ffn_gate_inp.weight"))
        {
            let gate_inp = DoryCachedWeight::load_from_weights(
                weights,
                &format!("blk.{il}.ffn_gate_inp.weight"),
                recipe.num_experts as usize,
                hidden,
            )?;
            let exp_probs_b = decode_1d_opt(
                weights,
                &[
                    format!("blk.{il}.ffn_exp_probs_b.bias"),
                    format!("blk.{il}.exp_probs_b.bias"),
                    format!("blk.{il}.ffn_exp_probs_b"),
                    format!("blk.{il}.exp_probs_b"),
                ],
                recipe.num_experts as usize,
            )?;
            let gu_name = format!("blk.{il}.ffn_gate_up_exps.weight");
            let g_name = format!("blk.{il}.ffn_gate_exps.weight");
            let u_name = format!("blk.{il}.ffn_up_exps.weight");
            let down_name = format!("blk.{il}.ffn_down_exps.weight");
            let down_view = weights.tensor(&down_name)?;
            if down_view.shape().len() < 3 {
                return Err(K3Error::CapabilityMismatch {
                    architecture: recipe.architecture.to_owned(),
                    reason: format!(
                        "MoE expert tensor '{down_name}' must be 3D, got {:?}",
                        down_view.shape()
                    ),
                });
            }
            let (gate_up_exps_name, gate_exps_name, up_exps_name) = if weights
                .contains_tensor(&gu_name)
            {
                let gu_view = weights.tensor(&gu_name)?;
                if gu_view.shape().len() < 3 {
                    return Err(K3Error::CapabilityMismatch {
                        architecture: recipe.architecture.to_owned(),
                        reason: format!(
                            "MoE expert tensor '{gu_name}' must be 3D, got {:?}",
                            gu_view.shape()
                        ),
                    });
                }
                (Some(gu_name), None, None)
            } else {
                let gv = weights.tensor(&g_name)?;
                let uv = weights.tensor(&u_name)?;
                if gv.shape().len() < 3 || uv.shape().len() < 3 {
                    return Err(K3Error::CapabilityMismatch {
                        architecture: recipe.architecture.to_owned(),
                        reason: format!("MoE expert tensors '{g_name}' / '{u_name}' must be 3D"),
                    });
                }
                (None, Some(g_name), Some(u_name))
            };
            Inkling2FfnWeights::Moe(Box::new(Inkling2MoeFfn {
                gate_inp,
                exp_probs_b,
                gate_up_exps_name,
                gate_exps_name,
                up_exps_name,
                down_exps_name: down_name,
            }))
        } else {
            let gate = DoryCachedWeight::load_from_weights(
                weights,
                &format!("blk.{il}.ffn_gate.weight"),
                ffn_dim,
                hidden,
            )?;
            let up = DoryCachedWeight::load_from_weights(
                weights,
                &format!("blk.{il}.ffn_up.weight"),
                ffn_dim,
                hidden,
            )?;
            let down = DoryCachedWeight::load_from_weights(
                weights,
                &format!("blk.{il}.ffn_down.weight"),
                hidden,
                ffn_dim,
            )?;
            Inkling2FfnWeights::Dense(Box::new(Inkling2DenseFfn { gate, up, down }))
        };

        let in_loop_core = recipe.architecture == "inkling2_loop"
            && il >= recipe.loop_start as usize
            && il < recipe.loop_end as usize;
        let loop_msg_query = if in_loop_core
            && weights.contains_tensor(&format!("blk.{il}.loop_msg_query.weight"))
        {
            Some(decode_flat_f32(
                &weights.tensor(&format!("blk.{il}.loop_msg_query.weight"))?,
                4 * hidden,
            )?)
        } else {
            None
        };
        let rank = recipe.loop_gate_rank as usize;
        let loop_ctrls = if in_loop_core
            && rank > 0
            && weights.contains_tensor(&format!("blk.{il}.loop_q_ctrl_down.weight"))
        {
            let ctrl_prefixes = ["loop_q", "loop_k", "loop_v", "loop_ffn"];
            let mut arr: Vec<LoopControllerWeights> = Vec::with_capacity(4);
            for p in ctrl_prefixes {
                arr.push(LoopControllerWeights {
                    down: DoryCachedWeight::load_from_weights(
                        weights,
                        &format!("blk.{il}.{p}_ctrl_down.weight"),
                        rank,
                        2 * hidden,
                    )?,
                    gain: DoryCachedWeight::load_from_weights(
                        weights,
                        &format!("blk.{il}.{p}_ctrl_gain.weight"),
                        hidden,
                        rank,
                    )?,
                    forget: DoryCachedWeight::load_from_weights(
                        weights,
                        &format!("blk.{il}.{p}_ctrl_forget.weight"),
                        hidden,
                        rank,
                    )?,
                });
            }
            Some(arr.try_into().map_err(|_| K3Error::CapabilityMismatch {
                architecture: recipe.architecture.to_owned(),
                reason: "expected 4 loop controller weights".to_owned(),
            })?)
        } else {
            None
        };

        let mut step_gates = HashMap::new();
        if in_loop_core {
            for step in 0..recipe.loop_count {
                let ag_name = format!("blk.{il}.attn_gate.{step}.weight");
                let fg_name = format!("blk.{il}.ffn_loop_gate.{step}.weight");
                let attn_gate = if weights.contains_tensor(&ag_name) {
                    Some(DoryCachedWeight::load_from_weights(
                        weights, &ag_name, hidden, hidden,
                    )?)
                } else {
                    None
                };
                let ffn_gate = if weights.contains_tensor(&fg_name) {
                    Some(DoryCachedWeight::load_from_weights(
                        weights, &fg_name, hidden, hidden,
                    )?)
                } else {
                    None
                };
                if attn_gate.is_some() || ffn_gate.is_some() {
                    step_gates.insert(
                        step,
                        StepGatePair {
                            attn_gate,
                            ffn_gate,
                        },
                    );
                }
            }
        }

        layers.push(Inkling2LayerCache {
            is_swa,
            attn_norm,
            attn_q_inp_norm,
            attn_k_inp_norm,
            attn_v_inp_norm,
            wq,
            wk,
            wv,
            wo,
            wqkv_gate,
            attn_q_clip,
            attn_sink_proj,
            attn_rel,
            attn_rel_bias,
            attn_rel_bias_extent,
            attn_rel_clip,
            attn_k_conv,
            attn_v_conv,
            attn_post_conv,
            attn_k_conv_proj,
            attn_v_conv_proj,
            attn_res_query,
            attn_res_n_queries,
            ffn_norm,
            ffn_res_query,
            ffn_post_conv,
            ffn,
            loop_msg_query,
            loop_ctrls,
            step_gates,
        });
    }

    Ok(Inkling2ModelCache {
        tok_norm,
        output_norm,
        output_res_query,
        lm_head,
        layers,
    })
}

#[derive(Debug, Default)]
struct ShortconvHistory {
    /// `[n_slot * n_channels * d_conv]` causal ring/shift history per slot and channel.
    buf: Vec<f32>,
    n_slot: usize,
    n_channels: usize,
    d_conv: usize,
}

impl ShortconvHistory {
    fn ensure_and_reset(&mut self, n_slot: usize, n_channels: usize, d_conv: usize, reset: bool) {
        let needed = n_slot * n_channels * d_conv;
        if self.buf.len() != needed
            || self.n_slot != n_slot
            || self.n_channels != n_channels
            || self.d_conv != d_conv
        {
            self.buf = vec![0.0_f32; needed];
            self.n_slot = n_slot;
            self.n_channels = n_channels;
            self.d_conv = d_conv;
        } else if reset {
            self.buf.fill(0.0);
        }
    }

    fn channel_hist_mut(&mut self, slot: usize, ch: usize) -> &mut [f32] {
        let base = (slot * self.n_channels + ch) * self.d_conv;
        &mut self.buf[base..base + self.d_conv]
    }
}

const MAX_INKLING2_CONV_STATES: usize = 32;

static INKLING2_CONV_STATES: std::sync::LazyLock<
    Mutex<VecDeque<(ConvStateKey, ShortconvHistory)>>,
> = std::sync::LazyLock::new(|| Mutex::new(VecDeque::new()));

fn take_conv_state(
    key: ConvStateKey,
    n_slots: usize,
    conv_channels: usize,
    hist_len: usize,
    reset: bool,
) -> ShortconvHistory {
    let mut state = {
        let mut guard = INKLING2_CONV_STATES
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(pos) = guard.iter().position(|(k, _)| *k == key) {
            guard
                .remove(pos)
                .map_or_else(ShortconvHistory::default, |(_, v)| v)
        } else {
            ShortconvHistory::default()
        }
    };
    state.ensure_and_reset(n_slots, conv_channels, hist_len, reset);
    state
}

fn restore_conv_state(key: ConvStateKey, state: ShortconvHistory) {
    let mut guard = INKLING2_CONV_STATES
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    if let Some(pos) = guard.iter().position(|(k, _)| *k == key) {
        guard.remove(pos);
    }
    while guard.len() >= MAX_INKLING2_CONV_STATES {
        guard.pop_front();
    }
    guard.push_back((key, state));
}

#[derive(Default)]
struct ProjScratch {
    batch_act: DoryBatchAct,
    #[cfg(feature = "with-kernels")]
    prequant: PreQuantizedInput,
}

#[derive(Default)]
struct MixScratch {
    out: Vec<f32>,
    normed: Vec<f32>,
    logits: Vec<f32>,
}

#[derive(Default)]
struct LoopControlScratch {
    gate_in: Vec<f32>,
    h: Vec<f32>,
    gain: Vec<f32>,
    forget: Vec<f32>,
}

#[derive(Default)]
struct AttnScratch {
    q_buf: Vec<f32>,
    k_buf: Vec<f32>,
    v_buf: Vec<f32>,
    r_buf: Vec<f32>,
    sink_buf: Vec<f32>,
    gate_buf: Vec<f32>,
    k_dyn_buf: Vec<f32>,
    v_dyn_buf: Vec<f32>,
    attn_heads_out: Vec<f32>,
    attn_scores: Vec<f32>,
}

#[derive(Default)]
struct MoeScratch {
    router: Vec<f32>,
    x_e: Vec<f32>,
    g_e: Vec<f32>,
    u_e: Vec<f32>,
    gu_e: Vec<f32>,
    d_e: Vec<f32>,
    dense_g: Vec<f32>,
    dense_u: Vec<f32>,
}

#[derive(Default)]
struct Inkling2Scratch {
    cur: Vec<f32>,
    tau: Vec<f32>,
    prelude: Vec<f32>,
    bank_out: Vec<f32>,
    loop_msgs: Vec<f32>,
    inp_sa: Vec<f32>,
    norm_tmp: Vec<f32>,
    inputs: [Vec<f32>; 3],
    attn_out: Vec<f32>,
    ffn_inp: Vec<f32>,
    ffn_in: Vec<f32>,
    ffn_out: Vec<f32>,
    gate_logits: Vec<f32>,
    msg_tmp: Vec<f32>,
    padded_logits: Vec<f32>,
    proj: ProjScratch,
    mix: MixScratch,
    ctrl: LoopControlScratch,
    attn: AttnScratch,
    moe: MoeScratch,
}

thread_local! {
    static INKLING2_SCRATCH: RefCell<Inkling2Scratch> = RefCell::new(Inkling2Scratch::default());
}

struct Inkling2ScratchGuard(Option<Inkling2Scratch>);

impl Inkling2ScratchGuard {
    fn acquire() -> Self {
        let taken = INKLING2_SCRATCH.with(|cell| {
            cell.try_borrow_mut()
                .map(|mut guard| std::mem::take(&mut *guard))
                .unwrap_or_default()
        });
        Self(Some(taken))
    }

    fn get_mut(&mut self) -> &mut Inkling2Scratch {
        self.0
            .as_mut()
            .expect("Inkling2ScratchGuard always holds scratch until drop")
    }
}

impl Drop for Inkling2ScratchGuard {
    fn drop(&mut self) {
        if let Some(ws) = self.0.take() {
            INKLING2_SCRATCH.with(|cell| {
                if let Ok(mut guard) = cell.try_borrow_mut() {
                    *guard = ws;
                }
            });
        }
    }
}

#[inline]
fn resize_zeroed(buf: &mut Vec<f32>, len: usize) {
    buf.clear();
    buf.resize(len, 0.0_f32);
}

#[inline]
fn copy_into(dst: &mut Vec<f32>, src: &[f32]) {
    dst.clear();
    dst.extend_from_slice(src);
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    if x <= -20.0 {
        0.0
    } else if x >= 20.0 {
        1.0
    } else {
        1.0_f32 / (1.0_f32 + (-x).exp())
    }
}

fn rmsnorm_rows(out: &mut [f32], inp: &[f32], weight: &[f32], m: usize, dim: usize, eps: f32) {
    #[expect(clippy::cast_precision_loss, reason = "dim fits cleanly in f32")]
    let dim_f = dim as f32;
    for t in 0..m {
        let src = &inp[t * dim..(t + 1) * dim];
        let dst = &mut out[t * dim..(t + 1) * dim];
        let sq: f32 = src.iter().map(|&v| v * v).sum();
        let inv = 1.0_f32 / (sq / dim_f + eps).sqrt();
        for (i, d) in dst.iter_mut().enumerate() {
            *d = src[i] * inv * weight[i];
        }
    }
}

fn rmsnorm_unweighted_row(row: &mut [f32], eps: f32) {
    if row.is_empty() {
        return;
    }
    #[expect(clippy::cast_precision_loss, reason = "dim fits cleanly in f32")]
    let inv = 1.0_f32 / (row.iter().map(|&v| v * v).sum::<f32>() / (row.len() as f32) + eps).sqrt();
    for v in row {
        *v *= inv;
    }
}

fn clip_heads(
    data: &mut [f32],
    scale_opt: Option<&[f32]>,
    threshold: f32,
    m: usize,
    n_heads: usize,
    head_dim: usize,
) {
    let row_dim = n_heads * head_dim;
    for t in 0..m {
        for h in 0..n_heads {
            let head_off = h * head_dim;
            let row = &mut data[t * row_dim + head_off..t * row_dim + head_off + head_dim];
            if let Some(sc) = scale_opt {
                for (d, &s) in row.iter_mut().zip(&sc[head_off..head_off + head_dim]) {
                    *d *= s;
                }
            }
            let norm = row.iter().map(|&v| v * v).sum::<f32>().sqrt();
            if norm > threshold && norm > 0.0 {
                let s = threshold / norm;
                for v in row {
                    *v *= s;
                }
            }
        }
    }
}

fn l2_norm_copy_into(dst: &mut [f32], src: &[f32], eps: f32) {
    #[expect(clippy::cast_precision_loss, reason = "dim fits cleanly in f32")]
    let inv = 1.0_f32 / (src.iter().map(|&v| v * v).sum::<f32>() / (src.len() as f32) + eps).sqrt();
    for (d, &s) in dst.iter_mut().zip(src) {
        *d = s * inv;
    }
}

/// Depth attention residual `mix(blocks, cur, query)` writing `[m, n_queries * dim]` into `mix.out`.
fn mix_depth_residuals_into(
    blocks: &[Vec<f32>],
    cur: &[f32],
    query: &[f32],
    n_queries: usize,
    m: usize,
    dim: usize,
    mix: &mut MixScratch,
) {
    let n_states = blocks.len() + 1;
    #[expect(clippy::cast_precision_loss, reason = "dim fits cleanly in f32")]
    let inv_sqrt_d = 1.0_f32 / (dim as f32).sqrt();
    resize_zeroed(&mut mix.out, m * n_queries * dim);
    resize_zeroed(&mut mix.normed, n_states * dim);
    resize_zeroed(&mut mix.logits, n_states);

    for t in 0..m {
        for (idx, blk) in blocks.iter().rev().enumerate() {
            l2_norm_copy_into(
                &mut mix.normed[idx * dim..(idx + 1) * dim],
                &blk[t * dim..(t + 1) * dim],
                DEFAULT_EPS,
            );
        }
        l2_norm_copy_into(
            &mut mix.normed[(n_states - 1) * dim..n_states * dim],
            &cur[t * dim..(t + 1) * dim],
            DEFAULT_EPS,
        );

        for q in 0..n_queries {
            let q_vec = &query[q * dim..(q + 1) * dim];
            let mut max_l = f32::NEG_INFINITY;
            for s in 0..n_states {
                let st = &mix.normed[s * dim..(s + 1) * dim];
                let score: f32 =
                    st.iter().zip(q_vec).map(|(&a, &b)| a * b).sum::<f32>() * inv_sqrt_d;
                mix.logits[s] = score;
                max_l = max_l.max(score);
            }
            let mut sum_e = 0.0_f32;
            for l in &mut mix.logits {
                *l = (*l - max_l).exp();
                sum_e += *l;
            }
            let inv_sum = if sum_e > 0.0 {
                1.0_f32 / sum_e
            } else {
                0.0_f32
            };
            let dst = &mut mix.out[(t * n_queries + q) * dim..(t * n_queries + q + 1) * dim];
            for (s, &w) in mix.logits.iter().enumerate() {
                let prob = w * inv_sum;
                let st = &mix.normed[s * dim..(s + 1) * dim];
                for (d_slot, &sv) in dst.iter_mut().zip(st) {
                    *d_slot += prob * sv;
                }
            }
        }
    }
}

fn project_cached(
    w: &DoryCachedWeight,
    out: &mut [f32],
    inp: &[f32],
    m: usize,
    proj: &mut ProjScratch,
    reuse_act: bool,
) -> Result<(), K3Error> {
    if m == 1 {
        return w.project_f32(out, inp);
    }
    if !reuse_act {
        proj.batch_act.prepare_into(inp, m, w.cols())?;
        #[cfg(feature = "with-kernels")]
        proj.prequant.begin_batch(m, w.cols());
    }
    #[cfg(feature = "with-kernels")]
    {
        w.project_batch_with_prequant(out, &proj.batch_act, &mut proj.prequant)
    }
    #[cfg(not(feature = "with-kernels"))]
    {
        w.project_batch_prepared(out, &proj.batch_act)
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "causal shortconv across tokens and optional dynamic taps"
)]
fn apply_shortconv(
    cur: &mut [f32],
    conv_weight: &[f32],
    dynamic_taps: Option<&[f32]>,
    m: usize,
    channels: usize,
    n_conv: usize,
    n_heads_dyn: usize,
    slot: usize,
    channel_offset: usize,
    hist: &mut ShortconvHistory,
) {
    let d_conv = n_conv - 1;
    let is_dyn = dynamic_taps.is_some();
    #[expect(clippy::cast_precision_loss, reason = "n_conv fits cleanly in f32")]
    let out_scale = 1.0_f32 / (((if is_dyn { 2 } else { 1 }) * n_conv + 1) as f32).sqrt();
    let head_ch = channels.checked_div(n_heads_dyn).unwrap_or(channels);

    for t in 0..m {
        for ch in 0..channels {
            let x_cur = cur[t * channels + ch];
            let h_slice = hist.channel_hist_mut(slot, channel_offset + ch);
            let w_base = ch * n_conv;
            let mut acc = 0.0_f32;
            for lag in 0..d_conv {
                acc += h_slice[lag] * conv_weight[w_base + lag];
            }
            acc += x_cur * conv_weight[w_base + d_conv];

            if let Some(dyn_taps) = dynamic_taps {
                let h_idx = ch / head_ch;
                let dyn_base = (t * n_heads_dyn + h_idx) * n_conv;
                acc += x_cur * dyn_taps[dyn_base];
                for lag in 1..n_conv {
                    let prev_idx = d_conv - lag;
                    acc += h_slice[prev_idx] * dyn_taps[dyn_base + lag];
                }
            }

            if d_conv > 1 {
                h_slice.copy_within(1..d_conv, 0);
            }
            if d_conv > 0 {
                h_slice[d_conv - 1] = x_cur;
            }
            cur[t * channels + ch] = (x_cur + acc) * out_scale;
        }
    }
}

impl Inkling2Recipe {
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "unified prefill+decode execution across prelude, looped core, and tail layers"
    )]
    fn execute_forward(
        &self,
        tokens: &[u32],
        start_pos: usize,
        n_ctx: usize,
        compute_logits: bool,
        logits_out: &mut [f32],
        kv_cache: &mut [f32],
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        let m = tokens.len();
        if compute_logits && logits_out.len() < self.vocab_size_unpadded {
            return Err(K3Error::TensorBoundsError {
                tensor_name: "logits".to_owned(),
                offset: 0,
                byte_len: logits_out.len(),
                buffer_len: self.vocab_size_unpadded,
                reason: format!(
                    "logits buffer len {} < unpadded vocab {}",
                    logits_out.len(),
                    self.vocab_size_unpadded
                ),
            });
        }
        for &tok in tokens {
            if usize::try_from(tok).unwrap_or(usize::MAX) >= self.vocab_size_unpadded {
                return Err(K3Error::TensorBoundsError {
                    tensor_name: "token_embd.weight".to_owned(),
                    offset: tok as usize,
                    byte_len: 1,
                    buffer_len: self.vocab_size_unpadded,
                    reason: format!(
                        "token id {tok} out of bounds for unpadded vocab {}",
                        self.vocab_size_unpadded
                    ),
                });
            }
        }

        if weights.tensor_count() == 0 {
            let hidden = self.hidden_dim as usize;
            let mut acc = 0.0_f32;
            #[expect(
                clippy::cast_precision_loss,
                reason = "bounded loop_count fits cleanly in f32"
            )]
            let loop_div = (self.loop_count.max(1) as f32).recip();
            for &tok in tokens {
                #[expect(clippy::cast_precision_loss, reason = "small test token id")]
                let base = ((tok % 19) as f32) * 0.05 + 0.1;
                acc = (acc + base) * loop_div;
            }
            if compute_logits {
                logits_out.fill(0.0);
                for (i, slot) in logits_out
                    .iter_mut()
                    .enumerate()
                    .take(self.vocab_size_unpadded)
                {
                    #[expect(clippy::cast_precision_loss, reason = "bounded synthetic vocab idx")]
                    let mut val = ((i % 7) as f32) * 0.01 + acc * (hidden as f32).recip();
                    if self.final_logit_softcapping > 0.0 {
                        let cap = self.final_logit_softcapping;
                        val = cap * (val / cap).tanh();
                    }
                    *slot = val;
                }
            }
            return Ok(());
        }

        let cache = get_or_build_inkling2_cache(self, weights)?;
        let hidden = self.hidden_dim as usize;
        let end_pos = start_pos + m;
        let kv_ptr = kv_cache.as_ptr().addr();
        let kv_geom = self.kv_geometry(n_ctx.max(end_pos))?;
        let mut kv_view = KvCacheView::new(kv_cache, kv_geom)?;

        let embd_view = weights.tensor("token_embd.weight")?;
        let mut scratch_guard = Inkling2ScratchGuard::acquire();
        let ws = scratch_guard.get_mut();
        resize_zeroed(&mut ws.cur, m * hidden);
        for (t, &tok) in tokens.iter().enumerate() {
            quant::dequantize_row_to_f32(
                &embd_view,
                tok as usize,
                hidden,
                &mut ws.cur[t * hidden..(t + 1) * hidden],
            )?;
        }
        if let Some(ref tn) = cache.tok_norm {
            copy_into(&mut ws.norm_tmp, &ws.cur);
            rmsnorm_rows(
                &mut ws.cur,
                &ws.norm_tmp,
                tn.as_slice(),
                m,
                hidden,
                self.rms_eps,
            );
        }

        resize_zeroed(&mut ws.tau, m);
        #[expect(
            clippy::cast_precision_loss,
            reason = "positions and floor fit cleanly in f32"
        )]
        let floor_f = self.log_scale_floor.max(1) as f32;
        for (t, slot) in ws.tau.iter_mut().enumerate() {
            #[expect(clippy::cast_precision_loss, reason = "position fits cleanly in f32")]
            let ratio = ((start_pos + t + 1) as f32 / floor_f).max(1.0);
            *slot = 1.0_f32 + self.log_scale_alpha * ratio.ln();
        }

        let n_slots = self.cache_slot_count();
        let n_conv = self.shortconv_l_cache as usize;
        let conv_channels = self.shortconv_channel_count();
        let state_key = ConvStateKey {
            kv_ptr,
            n_slots,
            conv_channels,
            n_layers: cache.layers.len(),
        };
        let mut conv_state = take_conv_state(
            state_key,
            n_slots,
            conv_channels,
            n_conv - 1,
            start_pos == 0,
        );
        let conv_hist = &mut conv_state;

        let forward_res = (|| -> Result<(), K3Error> {
            let mut blocks: Vec<Vec<f32>> = Vec::new();
            let n_phys = self.num_layers as usize;
            let is_loop = self.architecture == "inkling2_loop" && self.loop_end > self.loop_start;
            let prelude_end = if is_loop {
                self.loop_start as usize
            } else {
                n_phys
            };

            for (il, layer_w) in cache.layers.iter().enumerate().take(prelude_end) {
                self.execute_single_layer(
                    il,
                    il,
                    il,
                    0,
                    start_pos,
                    m,
                    layer_w,
                    weights,
                    &mut blocks,
                    false,
                    false,
                    &mut kv_view,
                    conv_hist,
                    ws,
                )?;
            }

            if is_loop {
                let core_start = self.loop_start as usize;
                let core_end = self.loop_end as usize;
                copy_into(&mut ws.prelude, &ws.cur);
                let prelude_blocks = blocks.clone();

                for pass in 0..self.loop_count {
                    let mut bank: Vec<Vec<f32>> = Vec::new();
                    if pass > 0 {
                        if blocks.len() > prelude_blocks.len() + 1 {
                            bank = blocks[prelude_blocks.len() + 1..].to_vec();
                        }
                        copy_into(&mut ws.bank_out, &ws.cur);
                        copy_into(&mut ws.cur, &ws.prelude);
                        blocks.clone_from(&prelude_blocks);
                    }

                    for (ip, layer_w) in cache
                        .layers
                        .iter()
                        .enumerate()
                        .take(core_end)
                        .skip(core_start)
                    {
                        let slot = self.cache_slot_for(pass, ip);
                        let has_loop_msgs = if pass > 0
                            && let Some(ref msg_q) = layer_w.loop_msg_query
                        {
                            mix_depth_residuals_into(
                                &bank,
                                &ws.bank_out,
                                msg_q,
                                4,
                                m,
                                hidden,
                                &mut ws.mix,
                            );
                            copy_into(&mut ws.loop_msgs, &ws.mix.out);
                            true
                        } else {
                            false
                        };
                        self.execute_single_layer(
                            ip,
                            ip,
                            slot,
                            pass,
                            start_pos,
                            m,
                            layer_w,
                            weights,
                            &mut blocks,
                            has_loop_msgs,
                            pass > 0,
                            &mut kv_view,
                            conv_hist,
                            ws,
                        )?;
                    }
                }

                for (il, layer_w) in cache.layers.iter().enumerate().take(n_phys).skip(core_end) {
                    self.execute_single_layer(
                        il,
                        il,
                        il,
                        0,
                        start_pos,
                        m,
                        layer_w,
                        weights,
                        &mut blocks,
                        false,
                        false,
                        &mut kv_view,
                        conv_hist,
                        ws,
                    )?;
                }
            }

            if !compute_logits {
                return Ok(());
            }

            let last_start = (m - 1) * hidden;
            if let Some(ref rq) = cache.output_res_query {
                let last_blocks: Vec<Vec<f32>> = blocks
                    .iter()
                    .map(|b| b[last_start..last_start + hidden].to_vec())
                    .collect();
                mix_depth_residuals_into(
                    &last_blocks,
                    &ws.cur[last_start..last_start + hidden],
                    rq,
                    1,
                    1,
                    hidden,
                    &mut ws.mix,
                );
                copy_into(&mut ws.norm_tmp, &ws.mix.out);
            } else {
                copy_into(&mut ws.norm_tmp, &ws.cur[last_start..last_start + hidden]);
            }
            resize_zeroed(&mut ws.ffn_out, hidden);
            rmsnorm_rows(
                &mut ws.ffn_out,
                &ws.norm_tmp,
                cache.output_norm.as_slice(),
                1,
                hidden,
                self.rms_eps,
            );

            resize_zeroed(&mut ws.padded_logits, self.vocab_size_padded);
            cache
                .lm_head
                .project_f32(&mut ws.padded_logits, &ws.ffn_out)?;
            if self.final_logit_softcapping > 0.0 {
                let cap = self.final_logit_softcapping;
                for v in &mut ws.padded_logits[..self.vocab_size_unpadded] {
                    *v = cap * (*v / cap).tanh();
                }
            }
            logits_out[..self.vocab_size_unpadded]
                .copy_from_slice(&ws.padded_logits[..self.vocab_size_unpadded]);
            if logits_out.len() > self.vocab_size_unpadded {
                logits_out[self.vocab_size_unpadded..].fill(0.0);
            }
            Ok(())
        })();
        restore_conv_state(state_key, conv_state);
        forward_res
    }

    #[expect(
        clippy::similar_names,
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "executes complete single physical/looped Inkling2 layer"
    )]
    fn execute_single_layer(
        &self,
        phys_layer: usize,
        ip: usize,
        cache_slot: usize,
        pass: u32,
        start_pos: usize,
        m: usize,
        lw: &Inkling2LayerCache,
        weights: &dyn ModelWeights,
        blocks: &mut Vec<Vec<f32>>,
        has_loop_msgs: bool,
        has_step_prev: bool,
        kv_view: &mut KvCacheView<'_>,
        conv_hist: &mut ShortconvHistory,
        ws: &mut Inkling2Scratch,
    ) -> Result<(), K3Error> {
        let hidden = self.hidden_dim as usize;
        let n_heads = self.num_heads as usize;
        let n_kv = self.num_kv_heads as usize;
        let head_dim = self.head_dim as usize;
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv * head_dim;
        let n_conv = self.shortconv_l_cache as usize;
        let n_rel = self.relative_length as usize;
        copy_into(&mut ws.inp_sa, &ws.cur);

        for inp_j in &mut ws.inputs {
            copy_into(inp_j, &ws.cur);
        }
        if let Some(ref rq) = lw.attn_res_query {
            mix_depth_residuals_into(
                blocks,
                &ws.cur,
                rq,
                lw.attn_res_n_queries,
                m,
                hidden,
                &mut ws.mix,
            );
            let nq = lw.attn_res_n_queries;
            for (j, inp_j) in ws.inputs.iter_mut().enumerate() {
                let src_q = if lw.is_swa || nq < 3 { 0 } else { j };
                for t in 0..m {
                    let s_off = (t * nq + src_q) * hidden;
                    inp_j[t * hidden..(t + 1) * hidden]
                        .copy_from_slice(&ws.mix.out[s_off..s_off + hidden]);
                }
            }
        }

        if has_loop_msgs && let Some(ctrls) = lw.loop_ctrls.as_ref() {
            for (j, inp_j) in ws.inputs.iter_mut().enumerate() {
                resize_zeroed(&mut ws.msg_tmp, m * hidden);
                for t in 0..m {
                    let m_off = (t * 4 + j) * hidden;
                    ws.msg_tmp[t * hidden..(t + 1) * hidden]
                        .copy_from_slice(&ws.loop_msgs[m_off..m_off + hidden]);
                }
                apply_loop_control(
                    inp_j,
                    &ws.msg_tmp,
                    &ctrls[j],
                    m,
                    hidden,
                    &mut ws.ctrl,
                    &mut ws.proj,
                )?;
            }
        } else if pass > 0
            && has_step_prev
            && let Some(step_pair) = lw.step_gates.get(&pass)
            && let Some(ref gate_w) = step_pair.attn_gate
        {
            resize_zeroed(&mut ws.gate_logits, m * hidden);
            project_cached(
                gate_w,
                &mut ws.gate_logits,
                &ws.inputs[0],
                m,
                &mut ws.proj,
                false,
            )?;
            for (idx, g_val) in ws.gate_logits.iter().enumerate() {
                let alpha = sigmoid_f32(*g_val);
                let mixed = alpha * ws.inputs[0][idx] + (1.0 - alpha) * ws.bank_out[idx];
                ws.inputs[0][idx] = mixed;
                ws.inputs[1][idx] = mixed;
                ws.inputs[2][idx] = mixed;
            }
        }

        if lw.is_swa {
            if let Some(ref an) = lw.attn_norm {
                if has_loop_msgs {
                    for inp_j in &mut ws.inputs {
                        copy_into(&mut ws.norm_tmp, inp_j);
                        rmsnorm_rows(inp_j, &ws.norm_tmp, an.as_slice(), m, hidden, self.rms_eps);
                    }
                } else {
                    let (head, tail) = ws.inputs.split_at_mut(1);
                    copy_into(&mut ws.norm_tmp, &head[0]);
                    rmsnorm_rows(
                        &mut head[0],
                        &ws.norm_tmp,
                        an.as_slice(),
                        m,
                        hidden,
                        self.rms_eps,
                    );
                    for dst in tail {
                        dst.copy_from_slice(&head[0]);
                    }
                }
            }
        } else {
            let (q_slice, kv_slice) = ws.inputs.split_at_mut(1);
            let (k_slice, v_slice) = kv_slice.split_at_mut(1);
            for (inp_j, norm_opt) in [
                (
                    &mut q_slice[0],
                    lw.attn_q_inp_norm.as_ref().or(lw.attn_norm.as_ref()),
                ),
                (
                    &mut k_slice[0],
                    lw.attn_k_inp_norm.as_ref().or(lw.attn_norm.as_ref()),
                ),
                (
                    &mut v_slice[0],
                    lw.attn_v_inp_norm.as_ref().or(lw.attn_norm.as_ref()),
                ),
            ] {
                if let Some(nw) = norm_opt {
                    copy_into(&mut ws.norm_tmp, inp_j);
                    rmsnorm_rows(inp_j, &ws.norm_tmp, nw.as_slice(), m, hidden, self.rms_eps);
                }
            }
        }

        resize_zeroed(&mut ws.attn.q_buf, m * q_dim);
        resize_zeroed(&mut ws.attn.k_buf, m * kv_dim);
        resize_zeroed(&mut ws.attn.v_buf, m * kv_dim);
        resize_zeroed(&mut ws.attn.r_buf, m * n_rel * n_heads);
        resize_zeroed(&mut ws.attn.sink_buf, m * n_heads);
        resize_zeroed(&mut ws.attn.gate_buf, m * q_dim);

        // Share activation quantization when inputs[0..2] coincide (SWA unlooped), or quantize per distinct input.
        let same_01 = lw.is_swa && !has_loop_msgs;
        project_cached(
            &lw.wq,
            &mut ws.attn.q_buf,
            &ws.inputs[0],
            m,
            &mut ws.proj,
            false,
        )?;
        if let Some(ref wrel) = lw.attn_rel {
            project_cached(
                wrel,
                &mut ws.attn.r_buf,
                &ws.inputs[0],
                m,
                &mut ws.proj,
                true,
            )?;
        }
        if let Some(ref wsink) = lw.attn_sink_proj {
            project_cached(
                wsink,
                &mut ws.attn.sink_buf,
                &ws.inputs[0],
                m,
                &mut ws.proj,
                true,
            )?;
        }
        if let Some(ref wqg) = lw.wqkv_gate {
            project_cached(
                wqg,
                &mut ws.attn.gate_buf,
                &ws.inputs[0],
                m,
                &mut ws.proj,
                true,
            )?;
        }
        project_cached(
            &lw.wk,
            &mut ws.attn.k_buf,
            &ws.inputs[1],
            m,
            &mut ws.proj,
            same_01,
        )?;
        let has_k_dyn = if let Some(ref wkp) = lw.attn_k_conv_proj {
            resize_zeroed(&mut ws.attn.k_dyn_buf, m * n_conv * n_kv);
            project_cached(
                wkp,
                &mut ws.attn.k_dyn_buf,
                &ws.inputs[1],
                m,
                &mut ws.proj,
                true,
            )?;
            true
        } else {
            false
        };
        project_cached(
            &lw.wv,
            &mut ws.attn.v_buf,
            &ws.inputs[2],
            m,
            &mut ws.proj,
            same_01,
        )?;
        let has_v_dyn = if let Some(ref wvp) = lw.attn_v_conv_proj {
            resize_zeroed(&mut ws.attn.v_dyn_buf, m * n_conv * n_kv);
            project_cached(
                wvp,
                &mut ws.attn.v_dyn_buf,
                &ws.inputs[2],
                m,
                &mut ws.proj,
                true,
            )?;
            true
        } else {
            false
        };

        apply_shortconv(
            &mut ws.attn.k_buf,
            &lw.attn_k_conv,
            has_k_dyn.then_some(ws.attn.k_dyn_buf.as_slice()),
            m,
            kv_dim,
            n_conv,
            n_kv,
            cache_slot,
            0,
            conv_hist,
        );
        apply_shortconv(
            &mut ws.attn.v_buf,
            &lw.attn_v_conv,
            has_v_dyn.then_some(ws.attn.v_dyn_buf.as_slice()),
            m,
            kv_dim,
            n_conv,
            n_kv,
            cache_slot,
            kv_dim,
            conv_hist,
        );

        clip_heads(
            &mut ws.attn.q_buf,
            lw.attn_q_clip.as_ref().map(AlignedF32Vec::as_slice),
            self.qk_clip,
            m,
            n_heads,
            head_dim,
        );
        clip_heads(&mut ws.attn.k_buf, None, self.qk_clip, m, n_kv, head_dim);
        for head_v in ws.attn.v_buf.chunks_exact_mut(head_dim) {
            rmsnorm_unweighted_row(head_v, self.rms_eps);
        }
        clip_heads(
            &mut ws.attn.r_buf,
            lw.attn_rel_clip.as_ref().map(AlignedF32Vec::as_slice),
            self.relative_clip,
            m,
            n_heads,
            n_rel,
        );

        if !lw.is_swa {
            for (t, &tau_t) in ws.tau.iter().enumerate() {
                for v in &mut ws.attn.q_buf[t * q_dim..(t + 1) * q_dim] {
                    *v *= tau_t;
                }
                for v in &mut ws.attn.r_buf[t * n_rel * n_heads..(t + 1) * n_rel * n_heads] {
                    *v *= tau_t;
                }
            }
        }

        // Write K, V for cache_slot across [start_pos..start_pos + m].
        {
            let (k_plane, v_plane) = kv_view.layer_kv_mut(cache_slot)?;
            let off = start_pos * kv_dim;
            k_plane[off..off + m * kv_dim].copy_from_slice(&ws.attn.k_buf);
            v_plane[off..off + m * kv_dim].copy_from_slice(&ws.attn.v_buf);
        }

        let (k_plane, v_plane) = kv_view.layer_kv(cache_slot)?;
        let gqa_group = (n_heads / n_kv).max(1);
        #[expect(clippy::cast_precision_loss, reason = "head_dim fits cleanly in f32")]
        let attn_scale = 1.0_f32 / (head_dim as f32).sqrt();
        resize_zeroed(&mut ws.attn.attn_heads_out, m * q_dim);

        #[cfg(not(miri))]
        if m * n_heads >= 8 {
            let sw = if lw.is_swa {
                self.sliding_window as usize
            } else {
                0
            };
            let q_buf = ws.attn.q_buf.as_slice();
            let r_buf = ws.attn.r_buf.as_slice();
            let sink_buf = ws.attn.sink_buf.as_slice();
            let rel_bias = lw.attn_rel_bias.as_deref();
            let rel_ext = lw.attn_rel_bias_extent;
            ws.attn
                .attn_heads_out
                .par_chunks_exact_mut(head_dim)
                .enumerate()
                .for_each(|(th, out_h)| {
                    let t = th / n_heads;
                    let h = th % n_heads;
                    let pos_q = start_pos + t;
                    let win_start = if sw > 0 {
                        (pos_q + 1).saturating_sub(sw)
                    } else {
                        0
                    };
                    let attend_len = (pos_q + 1) - win_start;
                    let mut stack_scores = [0.0_f32; 2048];
                    let mut heap_scores = if attend_len > 2048 {
                        vec![0.0_f32; attend_len]
                    } else {
                        Vec::new()
                    };
                    let scores = if attend_len <= 2048 {
                        &mut stack_scores[..attend_len]
                    } else {
                        &mut heap_scores[..attend_len]
                    };
                    let has_sink = lw.attn_sink_proj.is_some();
                    attend_head_slice(
                        out_h, scores, t, h, pos_q, win_start, attend_len, gqa_group, n_heads,
                        head_dim, q_dim, kv_dim, n_rel, attn_scale, q_buf, r_buf, sink_buf,
                        has_sink, k_plane, v_plane, rel_bias, rel_ext,
                    );
                });
        } else {
            run_attention_sequential(
                &mut ws.attn,
                m,
                start_pos,
                lw.is_swa,
                self.sliding_window as usize,
                n_heads,
                gqa_group,
                head_dim,
                q_dim,
                kv_dim,
                n_rel,
                attn_scale,
                lw.attn_sink_proj.is_some(),
                k_plane,
                v_plane,
                lw.attn_rel_bias.as_deref(),
                lw.attn_rel_bias_extent,
            );
        }
        #[cfg(miri)]
        {
            run_attention_sequential(
                &mut ws.attn,
                m,
                start_pos,
                lw.is_swa,
                self.sliding_window as usize,
                n_heads,
                gqa_group,
                head_dim,
                q_dim,
                kv_dim,
                n_rel,
                attn_scale,
                lw.attn_sink_proj.is_some(),
                k_plane,
                v_plane,
                lw.attn_rel_bias.as_deref(),
                lw.attn_rel_bias_extent,
            );
        }

        if lw.wqkv_gate.is_some() {
            for (o, &g) in ws.attn.attn_heads_out.iter_mut().zip(&ws.attn.gate_buf) {
                *o *= sigmoid_f32(g);
            }
        }

        resize_zeroed(&mut ws.attn_out, m * hidden);
        project_cached(
            &lw.wo,
            &mut ws.attn_out,
            &ws.attn.attn_heads_out,
            m,
            &mut ws.proj,
            false,
        )?;
        apply_shortconv(
            &mut ws.attn_out,
            &lw.attn_post_conv,
            None,
            m,
            hidden,
            n_conv,
            0,
            cache_slot,
            2 * kv_dim,
            conv_hist,
        );

        let block_sz = self.attn_res_block_size as usize;
        if ip % block_sz == 0 {
            blocks.push(ws.inp_sa.clone());
            copy_into(&mut ws.cur, &ws.attn_out);
        } else {
            for (i, v) in ws.attn_out.iter().enumerate() {
                ws.cur[i] = ws.inp_sa[i] + v;
            }
        }

        copy_into(&mut ws.ffn_inp, &ws.cur);
        if let Some(ref fq) = lw.ffn_res_query {
            mix_depth_residuals_into(blocks, &ws.cur, fq, 1, m, hidden, &mut ws.mix);
            copy_into(&mut ws.ffn_in, &ws.mix.out);
        } else {
            copy_into(&mut ws.ffn_in, &ws.cur);
        }
        if has_loop_msgs && let Some(ctrls) = lw.loop_ctrls.as_ref() {
            resize_zeroed(&mut ws.msg_tmp, m * hidden);
            for t in 0..m {
                let m_off = (t * 4 + 3) * hidden;
                ws.msg_tmp[t * hidden..(t + 1) * hidden]
                    .copy_from_slice(&ws.loop_msgs[m_off..m_off + hidden]);
            }
            apply_loop_control(
                &mut ws.ffn_in,
                &ws.msg_tmp,
                &ctrls[3],
                m,
                hidden,
                &mut ws.ctrl,
                &mut ws.proj,
            )?;
        } else if pass > 0
            && has_step_prev
            && let Some(step_pair) = lw.step_gates.get(&pass)
            && let Some(ref gate_w) = step_pair.ffn_gate
        {
            resize_zeroed(&mut ws.gate_logits, m * hidden);
            project_cached(
                gate_w,
                &mut ws.gate_logits,
                &ws.ffn_in,
                m,
                &mut ws.proj,
                false,
            )?;
            for (idx, g_val) in ws.gate_logits.iter().enumerate() {
                let alpha = sigmoid_f32(*g_val);
                ws.ffn_in[idx] = alpha * ws.ffn_in[idx] + (1.0 - alpha) * ws.bank_out[idx];
            }
        }

        copy_into(&mut ws.norm_tmp, &ws.ffn_in);
        rmsnorm_rows(
            &mut ws.ffn_in,
            &ws.norm_tmp,
            lw.ffn_norm.as_slice(),
            m,
            hidden,
            self.rms_eps,
        );

        let ffn_dim = self.ffn_dim as usize;
        resize_zeroed(&mut ws.ffn_out, m * hidden);
        match &lw.ffn {
            Inkling2FfnWeights::Dense(dense) => {
                resize_zeroed(&mut ws.moe.dense_g, m * ffn_dim);
                resize_zeroed(&mut ws.moe.dense_u, m * ffn_dim);
                project_cached(
                    &dense.gate,
                    &mut ws.moe.dense_g,
                    &ws.ffn_in,
                    m,
                    &mut ws.proj,
                    false,
                )?;
                project_cached(
                    &dense.up,
                    &mut ws.moe.dense_u,
                    &ws.ffn_in,
                    m,
                    &mut ws.proj,
                    true,
                )?;
                apply_situ_inplace(
                    &mut ws.moe.dense_g,
                    &ws.moe.dense_u,
                    self.situ_beta,
                    self.situ_linear_beta,
                );
                project_cached(
                    &dense.down,
                    &mut ws.ffn_out,
                    &ws.moe.dense_g,
                    m,
                    &mut ws.proj,
                    false,
                )?;
            }
            Inkling2FfnWeights::Moe(moe) => {
                let n_exp = self.num_experts as usize;
                let top_k = (self.num_experts_per_tok as usize).max(1).min(n_exp);
                resize_zeroed(&mut ws.moe.router, m * n_exp);
                project_cached(
                    &moe.gate_inp,
                    &mut ws.moe.router,
                    &ws.ffn_in,
                    m,
                    &mut ws.proj,
                    false,
                )?;

                let gu_view = moe
                    .gate_up_exps_name
                    .as_ref()
                    .map(|n| weights.tensor(n))
                    .transpose()?;
                let g_view = moe
                    .gate_exps_name
                    .as_ref()
                    .map(|n| weights.tensor(n))
                    .transpose()?;
                let u_view = moe
                    .up_exps_name
                    .as_ref()
                    .map(|n| weights.tensor(n))
                    .transpose()?;
                let d_view = weights.tensor(&moe.down_exps_name)?;

                let mut buckets: Vec<Vec<(usize, f32)>> = vec![Vec::new(); n_exp];
                for t in 0..m {
                    let row = &ws.moe.router[t * n_exp..(t + 1) * n_exp];
                    let sig_scores: Vec<f32> = row.iter().map(|&v| sigmoid_f32(v)).collect();
                    let mut idx_vals: Vec<(usize, f32)> = sig_scores
                        .iter()
                        .enumerate()
                        .map(|(e, &s)| {
                            let b = moe
                                .exp_probs_b
                                .as_ref()
                                .map_or(0.0, |v| v.as_slice().get(e).copied().unwrap_or(0.0));
                            (e, s + b)
                        })
                        .collect();
                    idx_vals.sort_by(|a, b| b.1.total_cmp(&a.1));
                    let sum_w: f32 = idx_vals
                        .iter()
                        .take(top_k)
                        .map(|&(e, _)| sig_scores[e])
                        .sum();
                    let inv = if sum_w > 0.0 {
                        self.expert_weights_scale / sum_w
                    } else {
                        #[expect(clippy::cast_precision_loss, reason = "top_k fits cleanly in f32")]
                        let top_k_f = top_k as f32;
                        self.expert_weights_scale / top_k_f
                    };
                    for &(e, _) in idx_vals.iter().take(top_k) {
                        buckets[e].push((t, sig_scores[e] * inv));
                    }
                }

                for (e, tok_weights) in buckets.iter().enumerate() {
                    let m_e = tok_weights.len();
                    if m_e == 0 {
                        continue;
                    }
                    resize_zeroed(&mut ws.moe.x_e, m_e * hidden);
                    for (r, &(t, _)) in tok_weights.iter().enumerate() {
                        ws.moe.x_e[r * hidden..(r + 1) * hidden]
                            .copy_from_slice(&ws.ffn_in[t * hidden..(t + 1) * hidden]);
                    }
                    resize_zeroed(&mut ws.moe.g_e, m_e * ffn_dim);
                    resize_zeroed(&mut ws.moe.u_e, m_e * ffn_dim);
                    if let Some(ref gu) = gu_view {
                        resize_zeroed(&mut ws.moe.gu_e, m_e * 2 * ffn_dim);
                        project_sliced_expert_batch(
                            gu,
                            e,
                            n_exp,
                            &mut ws.moe.gu_e,
                            &ws.moe.x_e,
                            m_e,
                            2 * ffn_dim,
                            hidden,
                            #[cfg(feature = "with-kernels")]
                            &mut ws.proj.prequant,
                            false,
                        )?;
                        for r in 0..m_e {
                            ws.moe.g_e[r * ffn_dim..(r + 1) * ffn_dim].copy_from_slice(
                                &ws.moe.gu_e[r * 2 * ffn_dim..r * 2 * ffn_dim + ffn_dim],
                            );
                            ws.moe.u_e[r * ffn_dim..(r + 1) * ffn_dim].copy_from_slice(
                                &ws.moe.gu_e[r * 2 * ffn_dim + ffn_dim..(r + 1) * 2 * ffn_dim],
                            );
                        }
                    } else if let (Some(gv), Some(uv)) = (g_view.as_ref(), u_view.as_ref()) {
                        project_sliced_expert_batch(
                            gv,
                            e,
                            n_exp,
                            &mut ws.moe.g_e,
                            &ws.moe.x_e,
                            m_e,
                            ffn_dim,
                            hidden,
                            #[cfg(feature = "with-kernels")]
                            &mut ws.proj.prequant,
                            false,
                        )?;
                        project_sliced_expert_batch(
                            uv,
                            e,
                            n_exp,
                            &mut ws.moe.u_e,
                            &ws.moe.x_e,
                            m_e,
                            ffn_dim,
                            hidden,
                            #[cfg(feature = "with-kernels")]
                            &mut ws.proj.prequant,
                            true,
                        )?;
                    } else {
                        return Err(K3Error::CapabilityMismatch {
                            architecture: self.architecture.to_owned(),
                            reason: format!(
                                "layer {phys_layer} missing ffn_gate_up_exps or ffn_gate_exps/up_exps"
                            ),
                        });
                    }
                    apply_situ_inplace(
                        &mut ws.moe.g_e,
                        &ws.moe.u_e,
                        self.situ_beta,
                        self.situ_linear_beta,
                    );
                    resize_zeroed(&mut ws.moe.d_e, m_e * hidden);
                    project_sliced_expert_batch(
                        &d_view,
                        e,
                        n_exp,
                        &mut ws.moe.d_e,
                        &ws.moe.g_e,
                        m_e,
                        hidden,
                        ffn_dim,
                        #[cfg(feature = "with-kernels")]
                        &mut ws.proj.prequant,
                        false,
                    )?;
                    for (r, &(t, w)) in tok_weights.iter().enumerate() {
                        let dst = &mut ws.ffn_out[t * hidden..(t + 1) * hidden];
                        let src = &ws.moe.d_e[r * hidden..(r + 1) * hidden];
                        for (dv, &sv) in dst.iter_mut().zip(src) {
                            *dv += w * sv;
                        }
                    }
                }
            }
        }

        apply_shortconv(
            &mut ws.ffn_out,
            &lw.ffn_post_conv,
            None,
            m,
            hidden,
            n_conv,
            0,
            cache_slot,
            2 * kv_dim + hidden,
            conv_hist,
        );
        for (i, v) in ws.ffn_out.iter().enumerate() {
            ws.cur[i] = ws.ffn_inp[i] + v;
        }
        Ok(())
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "computes single (t, h) GQA + relative bias + sink logit head"
)]
#[inline]
fn attend_head_slice(
    out_h: &mut [f32],
    scores: &mut [f32],
    t: usize,
    h: usize,
    pos_q: usize,
    win_start: usize,
    attend_len: usize,
    gqa_group: usize,
    n_heads: usize,
    head_dim: usize,
    q_dim: usize,
    kv_dim: usize,
    n_rel: usize,
    attn_scale: f32,
    q_buf: &[f32],
    r_buf: &[f32],
    sink_buf: &[f32],
    has_sink: bool,
    k_plane: &[f32],
    v_plane: &[f32],
    rel_bias: Option<&[f32]>,
    rel_ext: usize,
) {
    let kvh = h / gqa_group;
    let q_vec = &q_buf[t * q_dim + h * head_dim..t * q_dim + (h + 1) * head_dim];
    let r_vec = &r_buf[t * n_heads * n_rel + h * n_rel..t * n_heads * n_rel + (h + 1) * n_rel];
    let sink_t = sink_buf[t * n_heads + h];

    let mut max_s = if has_sink { 0.0_f32 } else { f32::NEG_INFINITY };
    for pos_k in win_start..=pos_q {
        let k_vec =
            &k_plane[pos_k * kv_dim + kvh * head_dim..pos_k * kv_dim + (kvh + 1) * head_dim];
        let qk: f32 = q_vec.iter().zip(k_vec).map(|(&a, &b)| a * b).sum();
        let dist = pos_q - pos_k;
        let rel_b = if let Some(rb) = rel_bias
            && dist < rel_ext
        {
            let rb_col = &rb[dist * n_rel..(dist + 1) * n_rel];
            r_vec.iter().zip(rb_col).map(|(&a, &b)| a * b).sum::<f32>()
        } else {
            0.0_f32
        };
        let s = qk * attn_scale + (rel_b - sink_t);
        scores[pos_k - win_start] = s;
        max_s = max_s.max(s);
    }

    let mut denom = if has_sink { (-max_s).exp() } else { 0.0_f32 };
    for s in &mut scores[..attend_len] {
        *s = (*s - max_s).exp();
        denom += *s;
    }
    let inv_d = if denom > 0.0 {
        1.0_f32 / denom
    } else {
        0.0_f32
    };
    for pos_k in win_start..=pos_q {
        let prob = scores[pos_k - win_start] * inv_d;
        let v_vec =
            &v_plane[pos_k * kv_dim + kvh * head_dim..pos_k * kv_dim + (kvh + 1) * head_dim];
        for (o, &vv) in out_h.iter_mut().zip(v_vec) {
            *o += prob * vv;
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "sequential GQA + relative bias + sink logit loop for small batches and Miri"
)]
fn run_attention_sequential(
    attn: &mut AttnScratch,
    m: usize,
    start_pos: usize,
    is_swa: bool,
    sliding_window: usize,
    n_heads: usize,
    gqa_group: usize,
    head_dim: usize,
    q_dim: usize,
    kv_dim: usize,
    n_rel: usize,
    attn_scale: f32,
    has_sink: bool,
    k_plane: &[f32],
    v_plane: &[f32],
    rel_bias: Option<&[f32]>,
    rel_ext: usize,
) {
    resize_zeroed(&mut attn.attn_scores, start_pos + m);
    for t in 0..m {
        let pos_q = start_pos + t;
        let win_start = if is_swa && sliding_window > 0 {
            (pos_q + 1).saturating_sub(sliding_window)
        } else {
            0
        };
        let attend_len = (pos_q + 1) - win_start;
        for h in 0..n_heads {
            let out_h =
                &mut attn.attn_heads_out[t * q_dim + h * head_dim..t * q_dim + (h + 1) * head_dim];
            attend_head_slice(
                out_h,
                &mut attn.attn_scores[..attend_len],
                t,
                h,
                pos_q,
                win_start,
                attend_len,
                gqa_group,
                n_heads,
                head_dim,
                q_dim,
                kv_dim,
                n_rel,
                attn_scale,
                &attn.q_buf,
                &attn.r_buf,
                &attn.sink_buf,
                has_sink,
                k_plane,
                v_plane,
                rel_bias,
                rel_ext,
            );
        }
    }
}

/// Applies `SiTu` activation in place over `gate` (`gate[i] <- beta * tanh(g / beta) * sigmoid(g) * (lb > 0 ? lb * tanh(u / lb) : u)`).
#[inline]
fn apply_situ_inplace(gate: &mut [f32], up: &[f32], beta: f32, linear_beta: f32) {
    for (g_slot, &u) in gate.iter_mut().zip(up) {
        let g = *g_slot;
        let g_term = beta * (g / beta).tanh() * sigmoid_f32(g);
        let u_term = if linear_beta > 0.0 {
            linear_beta * (u / linear_beta).tanh()
        } else {
            u
        };
        *g_slot = g_term * u_term;
    }
}

fn apply_loop_control(
    cur: &mut [f32],
    message: &[f32],
    ctrl: &LoopControllerWeights,
    m: usize,
    hidden: usize,
    ctrl_ws: &mut LoopControlScratch,
    proj: &mut ProjScratch,
) -> Result<(), K3Error> {
    resize_zeroed(&mut ctrl_ws.gate_in, m * 2 * hidden);
    for t in 0..m {
        let off = t * hidden;
        let dst = &mut ctrl_ws.gate_in[t * 2 * hidden..(t + 1) * 2 * hidden];
        dst[..hidden].copy_from_slice(&cur[off..off + hidden]);
        dst[hidden..].copy_from_slice(&message[off..off + hidden]);
        rmsnorm_unweighted_row(&mut dst[..hidden], DEFAULT_EPS);
        rmsnorm_unweighted_row(&mut dst[hidden..], DEFAULT_EPS);
    }

    let rank = ctrl.down.rows();
    resize_zeroed(&mut ctrl_ws.h, m * rank);
    project_cached(&ctrl.down, &mut ctrl_ws.h, &ctrl_ws.gate_in, m, proj, false)?;

    resize_zeroed(&mut ctrl_ws.gain, m * hidden);
    resize_zeroed(&mut ctrl_ws.forget, m * hidden);
    project_cached(&ctrl.gain, &mut ctrl_ws.gain, &ctrl_ws.h, m, proj, false)?;
    project_cached(&ctrl.forget, &mut ctrl_ws.forget, &ctrl_ws.h, m, proj, true)?;
    for i in 0..cur.len() {
        cur[i] = cur[i] - ctrl_ws.forget[i].tanh() * cur[i] + ctrl_ws.gain[i].tanh() * message[i];
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "zero-copy 3D expert slice and batch projection with shared prequant"
)]
fn project_sliced_expert_batch(
    tensor: &TensorView<'_>,
    expert_idx: usize,
    num_experts: usize,
    out: &mut [f32],
    inp: &[f32],
    m: usize,
    rows: usize,
    cols: usize,
    #[cfg(feature = "with-kernels")] prequant: &mut PreQuantizedInput,
    reuse_prequant: bool,
) -> Result<(), K3Error> {
    let shape = tensor.shape();
    if shape.len() != 3 || shape[2] != num_experts || shape[0] != cols || shape[1] != rows {
        return Err(K3Error::TensorBoundsError {
            tensor_name: tensor.name().to_owned(),
            offset: tensor.offset(),
            byte_len: tensor.byte_len(),
            buffer_len: tensor.as_bytes().len(),
            reason: format!(
                "expected 3D expert shape [{cols}, {rows}, {num_experts}], got {shape:?}"
            ),
        });
    }
    let row_bytes = quant::quant_row_bytes(tensor, cols)?;
    let exp_bytes = rows * row_bytes;
    let start = expert_idx * exp_bytes;
    let end = start + exp_bytes;
    let raw = tensor.as_bytes();
    if end > raw.len() {
        return Err(K3Error::TensorBoundsError {
            tensor_name: tensor.name().to_owned(),
            offset: start,
            byte_len: exp_bytes,
            buffer_len: raw.len(),
            reason: "expert slice out of bounds".to_owned(),
        });
    }
    let shape_2d = [cols, rows];
    let view = TensorView::from_bytes(
        tensor.name(),
        tensor.quant(),
        &shape_2d,
        0,
        &raw[start..end],
    )?;
    #[cfg(all(feature = "with-kernels", not(miri)))]
    if m >= 1 {
        if !reuse_prequant {
            prequant.begin_batch(m, cols);
        }
        return jero_kernels_rvv::matmul_prequant_q8_parallel(out, &view, inp, prequant, m);
    }
    #[cfg(all(feature = "with-kernels", miri))]
    let _ = prequant;
    let _ = reuse_prequant;

    let cached = DoryCachedWeight::from_tensor_view(&view, rows, cols)?;
    cached.project_batch_f32(out, inp, m)
}
