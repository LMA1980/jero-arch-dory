//! NVIDIA Nemotron-Labs Dory 2.0 hybrid looped architecture recipe (`general.architecture = "dory2"`).
//!
//! Implements [`ArchRecipe`] for `Dory2ForCausalLM` (`nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B`),
//! supporting:
//! - Three-segment elastic latent recurrence: `n_input` + `n_recurrent * n_loops` (`1..=4`) +
//!   `n_output` virtual layers (`52` physical layers, `76` at `n_loops = 2`, `124` at `n_loops = 4`).
//! - Hybrid `M*-` sub-layer stack:
//!   - `'M'`: Rectangular multi-Householder Gated `DeltaProduct` (GDP) linear attention with causal
//!     depthwise `conv1d` + `SiLU`, L2-normalized `q`/`k`, `m`-step delta updates over per-virtual-pass
//!     `[sk, sv, hv]` recurrent state, `SiLU(z)` gating, grouped `RMSNorm` x `ssm_norm`, and `ssm_out`.
//!   - `'*'`: Full Grouped-Query Attention (GQA) with separate `q`/`k`/`v`/`o` projections, optional
//!     QK-norm, `NeoX` `RoPE`, and `1 / sqrt(head_dim)` causal scaling.
//!   - `'-'`: Two-matrix Squared-ReLU (`relu2`) MLP (`ffn_up -> max(0, x)^2 -> ffn_down`, no `ffn_gate`).
//! - Sinusoidal loop conditioning (`c_k`), loop-entry `FiLM` and optional input mixing, per-layer
//!   (`p >= n_input`) `FiLM` + optional low-rank adapter + residual branch gate, and adaptive-delta
//!   recurrent loop state updates.
//! - Hybrid cache routing where `last_loop` shares attention KV slots on recurrent `'*'` layers
//!   only, while GDP `[sk, sv, hv]` recurrent state and `conv1d` histories remain isolated per
//!   virtual `'M'` pass.
//! - GGUF (`dory2.*`) and `SafeTensors` (`config.json` / Hugging Face tensor names) hydration with
//!   fail-closed validation and direct quantized streaming via [`DoryCachedWeight`].

use std::borrow::Cow;
use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use jero_core::{
    ArchRecipe, ExecutionContext, GgufFile, GgufValue, K3Error, KvCacheView, KvGeometry,
    ModelMetadata, ModelWeights, QuantType, SafeTensorsFile, TensorView,
};
#[cfg(feature = "with-kernels")]
use jero_kernels_rvv::{
    AttentionMaskConfig, BaselineKernel, PreQuantizedInput, VectorKernel,
    gqa_causal_attention_prefill_f32,
};
#[cfg(all(feature = "with-kernels", not(miri)))]
use jero_kernels_rvv::{
    gemv_prequant_group_q8_0, gemv_prequant_group_q8k, quantize_row_q8_0, quantize_row_q8_k,
};

use crate::physical_cache::{AlignedF32Vec, DoryBatchAct, DoryCachedWeight};
use crate::quant;
use crate::recipe::{DoryKvCacheMode, DoryRecipe, f16_bits_to_f32_finite, l2_normalize_in_place};

/// Canonical 52-layer sub-layer pattern for `NVIDIA-Nemotron-Labs-Dory2.0-4B`
/// (`14` input + `24` recurrent + `14` output).
pub const CANONICAL_DORY2_LAYER_PATTERN: &str =
    "M-M-M-*-M-M-*-M-M-M-*-M-M-M-*-M-M-M-*-M-M-M-*-M-M-*-";

/// Canonical vocabulary size for `Dory2.0-4B` (`131,072`).
pub const DORY2_DEFAULT_VOCAB_SIZE: usize = 131_072;

/// Default `RMSNorm` epsilon for `Dory2.0`.
pub const DORY2_DEFAULT_RMS_EPS: f32 = 1.0e-5;

/// Default `RoPE` base frequency for full-attention `'*'` sub-layers in `Dory2.0`.
pub const DORY2_DEFAULT_ROPE_THETA: f32 = 10_000.0;

/// L2 normalization epsilon applied to GDP query and key head vectors.
pub const DORY2_L2_EPS: f32 = 1.0e-6;

/// Upper bound on Householder micro-steps per token (`m`) in Gated `DeltaProduct` layers.
pub const DORY2_MAX_HOUSEHOLDER: u32 = 16;

/// Canonical `Dory2.0` beginning-of-sequence token ID (`"<s>"`).
pub const DORY2_BOS_TOKEN_ID: u32 = 1;

/// Canonical `Dory2.0` beginning-of-sequence token text (`"<s>"`).
pub const DORY2_BOS_TOKEN: &str = "<s>";

/// Canonical `Dory2.0` `ChatML` turn-start token ID (`"<|im_start|>"`).
pub const DORY2_IM_START_TOKEN_ID: u32 = 10;

/// Canonical `Dory2.0` `ChatML` turn-start token text (`"<|im_start|>"`).
pub const DORY2_IM_START_TOKEN: &str = "<|im_start|>";

/// Canonical `Dory2.0` end-of-sequence / end-of-turn token ID (`"<|im_end|>"`).
pub const DORY2_EOS_TOKEN_ID: u32 = 11;

/// Canonical `Dory2.0` end-of-sequence / end-of-turn token text (`"<|im_end|>"`).
pub const DORY2_EOS_TOKEN: &str = "<|im_end|>";

/// Canonical `Dory2.0` padding token ID (`"<|im_end|>"`, aliased to EOS).
pub const DORY2_PAD_TOKEN_ID: u32 = 11;

/// Canonical `Dory2.0` padding token text (`"<|im_end|>"`).
pub const DORY2_PAD_TOKEN: &str = "<|im_end|>";

/// Canonical `Dory2.0` opening reasoning delimiter token ID (`"<think>"`).
pub const DORY2_THINK_OPEN_TOKEN_ID: u32 = 12;

/// Canonical `Dory2.0` opening reasoning delimiter token text (`"<think>"`).
pub const DORY2_THINK_OPEN_TOKEN: &str = "<think>";

/// Canonical `Dory2.0` closing reasoning delimiter token ID (`"</think>"`).
pub const DORY2_THINK_CLOSE_TOKEN_ID: u32 = 13;

/// Canonical `Dory2.0` closing reasoning delimiter token text (`"</think>"`).
pub const DORY2_THINK_CLOSE_TOKEN: &str = "</think>";

const MAX_DORY2_MODEL_CACHE_ENTRIES: usize = 8;
const MAX_DORY2_STATE_CACHE_ENTRIES: usize = 32;

const _: () = {
    assert!(CANONICAL_DORY2_LAYER_PATTERN.len() == 52);
};

/// Sub-layer kind encoded in `dory2.layer_pattern` (`'M'`, `'*'`, `'-'`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dory2SubLayerKind {
    /// Multi-Householder rectangular Gated `DeltaProduct` linear attention (`'M'`).
    GatedDeltaProduct,
    /// Full-context Grouped-Query Attention (`'*'`).
    FullAttention,
    /// Two-matrix Squared-ReLU (`relu2`) feed-forward network (`'-'`).
    Relu2Mlp,
}

impl Dory2SubLayerKind {
    /// Parses a single `dory2.layer_pattern` character (`'M'`, `'*'`, or `'-'`).
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] for any other character.
    pub fn from_pattern_char(ch: char) -> Result<Self, K3Error> {
        match ch {
            'M' => Ok(Self::GatedDeltaProduct),
            '*' => Ok(Self::FullAttention),
            '-' => Ok(Self::Relu2Mlp),
            _ => Err(K3Error::CapabilityMismatch {
                architecture: "dory2".to_owned(),
                reason: format!(
                    "invalid character '{ch}' in dory2.layer_pattern (expected 'M', '*', or '-')"
                ),
            }),
        }
    }

    /// Returns the canonical pattern character (`'M'`, `'*'`, or `'-'`).
    #[must_use]
    pub const fn as_char(self) -> char {
        match self {
            Self::GatedDeltaProduct => 'M',
            Self::FullAttention => '*',
            Self::Relu2Mlp => '-',
        }
    }

    /// Returns `true` when this sub-layer allocates attention KV cache slots (`'*'`).
    #[must_use]
    pub const fn has_kv_cache(self) -> bool {
        matches!(self, Self::FullAttention)
    }

    /// Returns `true` when this sub-layer allocates GDP recurrent and `conv1d` state (`'M'`).
    #[must_use]
    pub const fn has_gdp_state(self) -> bool {
        matches!(self, Self::GatedDeltaProduct)
    }
}

/// Per-virtual-layer Gated `DeltaProduct` recurrent state (`[sk, sv, hv]`) and causal `conv1d`
/// ring-buffer histories (`[(d_conv - 1), conv_dim]`).
///
/// Every virtual `'M'` pass owns a distinct slot regardless of whether
/// [`DoryKvCacheMode::PerLoop`] or [`DoryKvCacheMode::LastLoop`] is selected for attention KV.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Dory2RecurrentState {
    slot_count: usize,
    conv_elems_per_layer: usize,
    state_elems_per_layer: usize,
    conv_hist: Vec<f32>,
    ssm_state: Vec<f32>,
}

impl Dory2RecurrentState {
    /// Allocates zero-initialized GDP recurrent and `conv1d` buffers for `slot_count` virtual
    /// `'M'` passes.
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] if element counts overflow `usize`.
    pub fn new(
        slot_count: usize,
        conv_elems_per_layer: usize,
        state_elems_per_layer: usize,
    ) -> Result<Self, K3Error> {
        let conv_total = slot_count
            .checked_mul(conv_elems_per_layer)
            .ok_or_else(|| K3Error::CapabilityMismatch {
                architecture: "dory2".to_owned(),
                reason: "GDP conv1d history size overflow".to_owned(),
            })?;
        let state_total = slot_count
            .checked_mul(state_elems_per_layer)
            .ok_or_else(|| K3Error::CapabilityMismatch {
                architecture: "dory2".to_owned(),
                reason: "GDP recurrent state size overflow".to_owned(),
            })?;
        Ok(Self {
            slot_count,
            conv_elems_per_layer,
            state_elems_per_layer,
            conv_hist: vec![0.0_f32; conv_total],
            ssm_state: vec![0.0_f32; state_total],
        })
    }

    /// Reconfigures backing storage for the requested geometry and optionally zeros all buffers.
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] if element counts overflow `usize`.
    pub fn ensure_geometry(
        &mut self,
        slot_count: usize,
        conv_elems_per_layer: usize,
        state_elems_per_layer: usize,
        reset: bool,
    ) -> Result<(), K3Error> {
        let conv_total = slot_count
            .checked_mul(conv_elems_per_layer)
            .ok_or_else(|| K3Error::CapabilityMismatch {
                architecture: "dory2".to_owned(),
                reason: "GDP conv1d history size overflow".to_owned(),
            })?;
        let state_total = slot_count
            .checked_mul(state_elems_per_layer)
            .ok_or_else(|| K3Error::CapabilityMismatch {
                architecture: "dory2".to_owned(),
                reason: "GDP recurrent state size overflow".to_owned(),
            })?;
        if self.slot_count != slot_count
            || self.conv_elems_per_layer != conv_elems_per_layer
            || self.state_elems_per_layer != state_elems_per_layer
            || self.conv_hist.len() != conv_total
            || self.ssm_state.len() != state_total
        {
            self.slot_count = slot_count;
            self.conv_elems_per_layer = conv_elems_per_layer;
            self.state_elems_per_layer = state_elems_per_layer;
            self.conv_hist = vec![0.0_f32; conv_total];
            self.ssm_state = vec![0.0_f32; state_total];
        } else if reset {
            self.reset();
        }
        Ok(())
    }

    /// Zeros all GDP recurrent matrices and `conv1d` histories.
    pub fn reset(&mut self) {
        self.conv_hist.fill(0.0);
        self.ssm_state.fill(0.0);
    }

    /// Number of distinct virtual `'M'` state slots.
    #[must_use]
    pub const fn slot_count(&self) -> usize {
        self.slot_count
    }

    /// Elements stored per `'M'` slot for `conv1d` history (`(d_conv - 1) * conv_dim`).
    #[must_use]
    pub const fn conv_elems_per_layer(&self) -> usize {
        self.conv_elems_per_layer
    }

    /// Elements stored per `'M'` slot for the `[sk, sv, hv]` recurrent state (`sk * vd`).
    #[must_use]
    pub const fn state_elems_per_layer(&self) -> usize {
        self.state_elems_per_layer
    }

    /// Total `f32` elements across all `conv1d` and recurrent state buffers.
    #[must_use]
    pub fn total_f32_len(&self) -> usize {
        self.conv_hist.len().saturating_add(self.ssm_state.len())
    }

    /// Immutable slice for virtual `'M'` slot `slot`'s `conv1d` history.
    #[must_use]
    pub fn conv_slice(&self, slot: usize) -> Option<&[f32]> {
        let start = slot.checked_mul(self.conv_elems_per_layer)?;
        let end = start.checked_add(self.conv_elems_per_layer)?;
        self.conv_hist.get(start..end)
    }

    /// Mutable slice for virtual `'M'` slot `slot`'s `conv1d` history.
    pub fn conv_slice_mut(&mut self, slot: usize) -> Option<&mut [f32]> {
        let start = slot.checked_mul(self.conv_elems_per_layer)?;
        let end = start.checked_add(self.conv_elems_per_layer)?;
        self.conv_hist.get_mut(start..end)
    }

    /// Immutable slice for virtual `'M'` slot `slot`'s `[sk, sv, hv]` recurrent state.
    #[must_use]
    pub fn state_slice(&self, slot: usize) -> Option<&[f32]> {
        let start = slot.checked_mul(self.state_elems_per_layer)?;
        let end = start.checked_add(self.state_elems_per_layer)?;
        self.ssm_state.get(start..end)
    }

    /// Mutable slice for virtual `'M'` slot `slot`'s `[sk, sv, hv]` recurrent state.
    pub fn state_slice_mut(&mut self, slot: usize) -> Option<&mut [f32]> {
        let start = slot.checked_mul(self.state_elems_per_layer)?;
        let end = start.checked_add(self.state_elems_per_layer)?;
        self.ssm_state.get_mut(start..end)
    }

    fn slot_pair_mut(&mut self, slot: usize) -> Result<(&mut [f32], &mut [f32]), K3Error> {
        let conv_start = slot.checked_mul(self.conv_elems_per_layer).ok_or_else(|| {
            K3Error::CapabilityMismatch {
                architecture: "dory2".to_owned(),
                reason: format!("GDP conv slot {slot} offset overflow"),
            }
        })?;
        let conv_end = conv_start
            .checked_add(self.conv_elems_per_layer)
            .ok_or_else(|| K3Error::CapabilityMismatch {
                architecture: "dory2".to_owned(),
                reason: format!("GDP conv slot {slot} end overflow"),
            })?;
        let state_start = slot
            .checked_mul(self.state_elems_per_layer)
            .ok_or_else(|| K3Error::CapabilityMismatch {
                architecture: "dory2".to_owned(),
                reason: format!("GDP state slot {slot} offset overflow"),
            })?;
        let state_end = state_start
            .checked_add(self.state_elems_per_layer)
            .ok_or_else(|| K3Error::CapabilityMismatch {
                architecture: "dory2".to_owned(),
                reason: format!("GDP state slot {slot} end overflow"),
            })?;
        let conv = self
            .conv_hist
            .get_mut(conv_start..conv_end)
            .ok_or_else(|| K3Error::CapabilityMismatch {
                architecture: "dory2".to_owned(),
                reason: format!("GDP conv slot {slot} out of bounds"),
            })?;
        let state = self
            .ssm_state
            .get_mut(state_start..state_end)
            .ok_or_else(|| K3Error::CapabilityMismatch {
                architecture: "dory2".to_owned(),
                reason: format!("GDP state slot {slot} out of bounds"),
            })?;
        Ok((conv, state))
    }
}

enum GdpStateRef<'a> {
    Inline {
        conv: &'a mut [f32],
        ssm: &'a mut [f32],
        conv_elems: usize,
        state_elems: usize,
    },
    Owned(&'a mut Dory2RecurrentState),
}

impl GdpStateRef<'_> {
    fn slot_pair_mut(&mut self, slot: usize) -> Result<(&mut [f32], &mut [f32]), K3Error> {
        match self {
            Self::Owned(st) => st.slot_pair_mut(slot),
            Self::Inline {
                conv,
                ssm,
                conv_elems,
                state_elems,
            } => {
                let cs =
                    slot.checked_mul(*conv_elems)
                        .ok_or_else(|| K3Error::CapabilityMismatch {
                            architecture: "dory2".to_owned(),
                            reason: format!("GDP conv slot {slot} offset overflow"),
                        })?;
                let ce =
                    cs.checked_add(*conv_elems)
                        .ok_or_else(|| K3Error::CapabilityMismatch {
                            architecture: "dory2".to_owned(),
                            reason: format!("GDP conv slot {slot} end overflow"),
                        })?;
                let ss =
                    slot.checked_mul(*state_elems)
                        .ok_or_else(|| K3Error::CapabilityMismatch {
                            architecture: "dory2".to_owned(),
                            reason: format!("GDP state slot {slot} offset overflow"),
                        })?;
                let se =
                    ss.checked_add(*state_elems)
                        .ok_or_else(|| K3Error::CapabilityMismatch {
                            architecture: "dory2".to_owned(),
                            reason: format!("GDP state slot {slot} end overflow"),
                        })?;
                let c = conv
                    .get_mut(cs..ce)
                    .ok_or_else(|| K3Error::CapabilityMismatch {
                        architecture: "dory2".to_owned(),
                        reason: format!("GDP conv slot {slot} out of bounds"),
                    })?;
                let s = ssm
                    .get_mut(ss..se)
                    .ok_or_else(|| K3Error::CapabilityMismatch {
                        architecture: "dory2".to_owned(),
                        reason: format!("GDP state slot {slot} out of bounds"),
                    })?;
                Ok((c, s))
            }
        }
    }
}

/// Shared load-time physical weight and decoded 1D norm/bias cache for [`Dory2Recipe`].
#[derive(Debug, Clone)]
pub struct Dory2PhysicalCache {
    inner: Arc<Dory2ModelCache>,
}

impl Dory2PhysicalCache {
    /// Number of physical layers materialized inside this cache.
    #[must_use]
    pub fn physical_layer_count(&self) -> usize {
        self.inner.layers.len()
    }
}

/// Architecture recipe for NVIDIA Nemotron-Labs `Dory2.0-4B` (`general.architecture = "dory2"`).
#[derive(Debug, Clone)]
pub struct Dory2Recipe {
    /// Number of physical input layers (`dory2.input_layer_count`, default `14`).
    pub n_input_layers: u32,
    /// Number of physical shared recurrent layers (`dory2.recurrent_layer_count`, default `24`).
    pub n_recurrent_layers: u32,
    /// Number of physical output layers (`dory2.output_layer_count`, default `14`).
    pub n_output_layers: u32,
    /// Number of recurrent loop passes (`dory2.num_loops`, `1..=4`, default `2`).
    pub n_loops: u32,
    /// Model embedding dimension (`dory2.embedding_length`, default `3072`).
    pub hidden_dim: u32,
    /// Two-matrix `relu2` MLP intermediate dimension (`dory2.feed_forward_length`, default `12288`).
    pub ffn_dim: u32,
    /// Number of query attention heads on `'*'` layers (`dory2.attention.head_count`, default `24`).
    pub num_heads: u32,
    /// Number of key/value attention heads on `'*'` layers (`dory2.attention.head_count_kv`, default `8`).
    pub num_kv_heads: u32,
    /// Per-head key/value dimension on `'*'` layers (`dory2.attention.key_length`, default `128`).
    pub head_dim: u32,
    /// Model vocabulary size (`dory2.vocab_size`, default `131_072`).
    pub vocab_size: usize,
    /// `RMSNorm` epsilon (`dory2.attention.layer_norm_rms_epsilon`, default `1e-5`).
    pub rms_norm_eps: f32,
    /// `NeoX` `RoPE` base frequency for `'*'` layers (`dory2.rope.freq_base`, default `10_000.0`).
    pub rope_theta: f32,
    /// Attention KV sharing mode across recurrent loops (`per_loop` or `last_loop`).
    pub kv_cache_mode: DoryKvCacheMode,
    /// Physical layer pattern string (`'M'`, `'*'`, `'-'`; exact length `physical_layer_count()`).
    pub layer_pattern: Cow<'static, str>,
    /// Sinusoidal loop conditioning MLP hidden dimension (`dory2.loop_conditioning.hidden_size`, default `256`).
    pub loop_cond_hidden_size: u32,
    /// Maximum loop count used to normalize budget embeddings (`dory2.loop_conditioning.max_loops`, default `4`).
    pub loop_cond_max_loops: u32,
    /// Rank of per-layer low-rank loop adapters (`dory2.loop_adapter_rank`, default `256`; `0` disables).
    pub loop_adapter_rank: u32,
    /// Whether loop entry mixes `input_h * loop_input_mix(c_k)` (`dory2.loop_input_mixing`, default `true`).
    pub loop_input_mixing: bool,
    /// Causal depthwise `conv1d` kernel width on `'M'` layers (`dory2.ssm.conv_kernel`, default `4`).
    pub ssm_conv_kernel: u32,
    /// GDP inner value projection width `hv * sv` (`dory2.ssm.inner_size`, default `3072`).
    pub ssm_d_inner: u32,
    /// GDP key head dimension `sk` (`dory2.ssm.state_size`, default `64`).
    pub ssm_d_state: u32,
    /// GDP value head count `hv` (`dory2.ssm.time_step_rank`, default `96`).
    pub ssm_dt_rank: u32,
    /// GDP key head count `hk` (`dory2.ssm.group_count`, default `8`).
    pub ssm_n_group: u32,
    /// GDP Householder micro-steps per token `m` (`dory2.ssm.householder_count`, default `3`).
    pub ssm_n_householder: u32,
    /// Optional explicitly attached physical weight cache.
    physical_cache: Option<Arc<Dory2ModelCache>>,
    /// Optional output-row worker partition count override.
    worker_partitions: Option<usize>,
}

impl PartialEq for Dory2Recipe {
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
            && self.layer_pattern == other.layer_pattern
            && self.loop_cond_hidden_size == other.loop_cond_hidden_size
            && self.loop_cond_max_loops == other.loop_cond_max_loops
            && self.loop_adapter_rank == other.loop_adapter_rank
            && self.loop_input_mixing == other.loop_input_mixing
            && self.ssm_conv_kernel == other.ssm_conv_kernel
            && self.ssm_d_inner == other.ssm_d_inner
            && self.ssm_d_state == other.ssm_d_state
            && self.ssm_dt_rank == other.ssm_dt_rank
            && self.ssm_n_group == other.ssm_n_group
            && self.ssm_n_householder == other.ssm_n_householder
    }
}

impl Default for Dory2Recipe {
    fn default() -> Self {
        Self::new()
    }
}

impl Dory2Recipe {
    /// Creates a [`Dory2Recipe`] initialized with canonical `NVIDIA-Nemotron-Labs-Dory2.0-4B` defaults.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            n_input_layers: 14,
            n_recurrent_layers: 24,
            n_output_layers: 14,
            n_loops: 2,
            hidden_dim: 3072,
            ffn_dim: 12_288,
            num_heads: 24,
            num_kv_heads: 8,
            head_dim: 128,
            vocab_size: DORY2_DEFAULT_VOCAB_SIZE,
            rms_norm_eps: DORY2_DEFAULT_RMS_EPS,
            rope_theta: DORY2_DEFAULT_ROPE_THETA,
            kv_cache_mode: DoryKvCacheMode::PerLoop,
            layer_pattern: Cow::Borrowed(CANONICAL_DORY2_LAYER_PATTERN),
            loop_cond_hidden_size: 256,
            loop_cond_max_loops: 4,
            loop_adapter_rank: 256,
            loop_input_mixing: true,
            ssm_conv_kernel: 4,
            ssm_d_inner: 3072,
            ssm_d_state: 64,
            ssm_dt_rank: 96,
            ssm_n_group: 8,
            ssm_n_householder: 3,
            physical_cache: None,
            worker_partitions: None,
        }
    }

    /// Returns `true` when `quant` is supported by the `dory2` streaming and float kernels.
    #[must_use]
    pub const fn is_supported_quant(quant: QuantType) -> bool {
        DoryRecipe::is_supported_quant(quant)
    }

    /// Parses `recurrent_kv_cache_mode` (`"per_loop"` or `"last_loop"`).
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] on any unrecognized string.
    pub fn parse_kv_cache_mode(mode: &str) -> Result<DoryKvCacheMode, K3Error> {
        match mode {
            "per_loop" => Ok(DoryKvCacheMode::PerLoop),
            "last_loop" => Ok(DoryKvCacheMode::LastLoop),
            _ => Err(K3Error::CapabilityMismatch {
                architecture: "dory2".to_owned(),
                reason: format!(
                    "dory2.recurrent_kv_cache_mode must be 'per_loop' or 'last_loop', got '{mode}'"
                ),
            }),
        }
    }

    /// Returns a copy of this recipe with `n_loops` set to `1..=4`.
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] if `n_loops == 0` or `n_loops > 4`.
    pub fn with_loops(mut self, n_loops: u32) -> Result<Self, K3Error> {
        if n_loops == 0 || n_loops > 4 {
            return Err(K3Error::CapabilityMismatch {
                architecture: "dory2".to_owned(),
                reason: format!("dory2.num_loops must be in 1..=4, got {n_loops}"),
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

    /// Returns a copy of this recipe with an explicit static or owned `M*-` layer pattern.
    #[must_use]
    pub fn with_layer_pattern(mut self, pattern: impl Into<Cow<'static, str>>) -> Self {
        self.layer_pattern = pattern.into();
        self
    }

    /// Attaches a pre-built [`Dory2PhysicalCache`] to avoid global cache lookup during inference.
    #[must_use]
    pub fn with_physical_cache(mut self, cache: Dory2PhysicalCache) -> Self {
        self.physical_cache = Some(cache.inner);
        self
    }

    /// Builds a [`Dory2PhysicalCache`] holding all physical weights, norms, and biases once.
    ///
    /// # Errors
    /// Returns [`K3Error`] if hyperparameters are invalid or any required tensor fails admission.
    pub fn build_physical_cache(
        &self,
        weights: &dyn ModelWeights,
    ) -> Result<Dory2PhysicalCache, K3Error> {
        self.validate_hyperparams()?;
        let built = Arc::new(build_dory2_cache(self, weights)?);
        Ok(Dory2PhysicalCache { inner: built })
    }

    /// Returns an explicit worker partition override, if configured.
    #[must_use]
    pub const fn with_worker_partitions(mut self, workers: Option<usize>) -> Self {
        self.worker_partitions = workers;
        self
    }

    /// Hydrates a [`Dory2Recipe`] from generic [`ModelMetadata`].
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] if `metadata.architecture() != "dory2"` or if
    /// resulting hyperparameters fail validation.
    pub fn from_metadata(metadata: &ModelMetadata) -> Result<Self, K3Error> {
        if metadata.architecture() != "dory2" {
            return Err(K3Error::CapabilityMismatch {
                architecture: metadata.architecture().to_owned(),
                reason: format!(
                    "expected architecture 'dory2', got '{}'",
                    metadata.architecture()
                ),
            });
        }

        let mut recipe = Self::new();
        if let Some(dim) = u32::try_from(metadata.embedding_dim())
            .ok()
            .filter(|&v| v > 0)
        {
            recipe.hidden_dim = dim;
        }
        if let Some(ffn) = metadata
            .feed_forward_length()
            .and_then(|v| u32::try_from(v).ok())
            .filter(|&v| v > 0)
        {
            recipe.ffn_dim = ffn;
        }
        if let Some(nh) = u32::try_from(metadata.head_count()).ok().filter(|&v| v > 0) {
            recipe.num_heads = nh;
        }
        if let Some(nkv) = u32::try_from(metadata.head_count_kv())
            .ok()
            .filter(|&v| v > 0)
        {
            recipe.num_kv_heads = nkv;
        }
        if let Some(kl) = metadata
            .key_length()
            .and_then(|v| u32::try_from(v).ok())
            .filter(|&v| v > 0)
        {
            recipe.head_dim = kl;
        } else if recipe.hidden_dim != 3072 && recipe.num_heads > 0 {
            recipe.head_dim = recipe.hidden_dim / recipe.num_heads;
        }
        if let Some(eps) = metadata.rms_norm_eps() {
            recipe.rms_norm_eps = eps;
        }
        if let Some(freq) = metadata.rope_freq_base() {
            recipe.rope_theta = freq;
        }
        if let Some(vs) = metadata.vocab_size().filter(|&v| v > 0) {
            recipe.vocab_size = vs;
        } else if let Some(embd) = metadata
            .find_tensor("token_embd.weight")
            .or_else(|| metadata.find_tensor("model.embed_tokens.weight"))
            && embd.shape().len() >= 2
            && embd.shape()[2..].iter().all(|&d| d == 1)
        {
            let hidden = recipe.hidden_dim as usize;
            let (d0, d1) = (embd.shape()[0], embd.shape()[1]);
            if d0 == hidden && d1 > 0 {
                recipe.vocab_size = d1;
            } else if d1 == hidden && d0 > 0 {
                recipe.vocab_size = d0;
            }
        }
        recipe.validate_hyperparams()?;
        Ok(recipe)
    }

    /// Hydrates a [`Dory2Recipe`] from a parsed [`GgufFile`] (`dory2.*` keys).
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] if `general.architecture != "dory2"`, any required
    /// `dory2.*` key has an invalid type or value, or dimensions/pattern fail validation.
    #[expect(
        clippy::too_many_lines,
        reason = "parses and validates all dory2.* GGUF metadata keys in a single pass"
    )]
    pub fn from_gguf(gguf: &GgufFile<'_>) -> Result<Self, K3Error> {
        if gguf.architecture() != "dory2" {
            return Err(K3Error::CapabilityMismatch {
                architecture: gguf.architecture().to_owned(),
                reason: format!(
                    "Dory2Recipe expects architecture 'dory2', got '{}'",
                    gguf.architecture()
                ),
            });
        }

        let mut recipe = Self::from_metadata(gguf.metadata())?;
        let mut saw_n_input = false;
        let mut saw_n_recurrent = false;
        let mut saw_n_output = false;

        if let Some(v) = read_gguf_u32(gguf, "dory2.input_layer_count")? {
            recipe.n_input_layers = v;
            saw_n_input = true;
        }
        if let Some(v) = read_gguf_u32(gguf, "dory2.recurrent_layer_count")? {
            recipe.n_recurrent_layers = v;
            saw_n_recurrent = true;
        }
        if let Some(v) = read_gguf_u32(gguf, "dory2.output_layer_count")? {
            recipe.n_output_layers = v;
            saw_n_output = true;
        }
        if let Some(v) = read_gguf_u32(gguf, "dory2.num_loops")? {
            recipe = recipe.with_loops(v)?;
        } else if let Some(v) = read_gguf_u32(gguf, "dory2.n_loops")? {
            recipe = recipe.with_loops(v)?;
        }
        if let Some(pattern) = read_gguf_str(gguf, "dory2.layer_pattern")? {
            recipe.layer_pattern = Cow::Owned(pattern.to_owned());
        }
        if let Some(mode) = read_gguf_str(gguf, "dory2.recurrent_kv_cache_mode")? {
            recipe.kv_cache_mode = Self::parse_kv_cache_mode(mode)?;
        }
        if let Some(v) = read_gguf_u32(gguf, "dory2.loop_conditioning.hidden_size")? {
            recipe.loop_cond_hidden_size = v;
        }
        if let Some(v) = read_gguf_u32(gguf, "dory2.loop_conditioning.max_loops")? {
            recipe.loop_cond_max_loops = v;
        }
        if let Some(v) = read_gguf_u32(gguf, "dory2.loop_adapter_rank")? {
            recipe.loop_adapter_rank = v;
        }
        if let Some(b) = read_gguf_bool(gguf, "dory2.loop_input_mixing")? {
            recipe.loop_input_mixing = b;
        }
        if let Some(v) = read_gguf_f32(gguf, "dory2.attention.layer_norm_rms_epsilon")? {
            recipe.rms_norm_eps = v;
        }
        if let Some(v) = read_gguf_f32(gguf, "dory2.rope.freq_base")? {
            recipe.rope_theta = v;
        }
        if let Some(v) = read_gguf_u32(gguf, "dory2.attention.head_count")? {
            recipe.num_heads = v;
        }
        if let Some(v) = read_gguf_u32(gguf, "dory2.attention.head_count_kv")? {
            recipe.num_kv_heads = v;
        }
        let kl = read_gguf_u32(gguf, "dory2.attention.key_length")?;
        let vl = read_gguf_u32(gguf, "dory2.attention.value_length")?;
        if let (Some(k), Some(v)) = (kl, vl)
            && k != v
        {
            return Err(K3Error::CapabilityMismatch {
                architecture: "dory2".to_owned(),
                reason: format!("dory2.attention.key_length ({k}) must equal value_length ({v})"),
            });
        }
        if let Some(k) = kl.or(vl) {
            recipe.head_dim = k;
        }
        if let Some(v) = read_gguf_u32(gguf, "dory2.embedding_length")? {
            recipe.hidden_dim = v;
        }
        if let Some(v) = read_gguf_u32(gguf, "dory2.feed_forward_length")? {
            recipe.ffn_dim = v;
        }
        if let Some(v) = read_gguf_u32(gguf, "dory2.vocab_size")? {
            recipe.vocab_size = v as usize;
        }
        if let Some(v) = read_gguf_u32(gguf, "dory2.ssm.conv_kernel")? {
            recipe.ssm_conv_kernel = v;
        }
        if let Some(v) = read_gguf_u32(gguf, "dory2.ssm.inner_size")? {
            recipe.ssm_d_inner = v;
        }
        if let Some(v) = read_gguf_u32(gguf, "dory2.ssm.state_size")? {
            recipe.ssm_d_state = v;
        }
        if let Some(v) = read_gguf_u32(gguf, "dory2.ssm.time_step_rank")? {
            recipe.ssm_dt_rank = v;
        }
        if let Some(v) = read_gguf_u32(gguf, "dory2.ssm.group_count")? {
            recipe.ssm_n_group = v;
        }
        if let Some(v) = read_gguf_u32(gguf, "dory2.ssm.householder_count")? {
            recipe.ssm_n_householder = v;
        }

        if (saw_n_input || saw_n_recurrent || saw_n_output)
            && let Some(block_count) = read_gguf_u32(gguf, "dory2.block_count")?
        {
            let phys = recipe
                .n_input_layers
                .checked_add(recipe.n_recurrent_layers)
                .and_then(|s| s.checked_add(recipe.n_output_layers))
                .ok_or_else(|| K3Error::CapabilityMismatch {
                    architecture: "dory2".to_owned(),
                    reason: "physical layer count overflow".to_owned(),
                })?;
            if phys != block_count {
                return Err(K3Error::CapabilityMismatch {
                    architecture: "dory2".to_owned(),
                    reason: format!(
                        "dory2.block_count ({block_count}) != input+recurrent+output ({phys})"
                    ),
                });
            }
        }

        recipe.validate_hyperparams()?;
        Ok(recipe)
    }

    /// Hydrates a [`Dory2Recipe`] from a Hugging Face `config.json` document.
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] on malformed JSON, non-`dory2` `model_type`,
    /// non-`relu2` `hidden_act`, or invalid hyperparameters/layer pattern.
    #[expect(
        clippy::too_many_lines,
        reason = "parses all Dory2ForCausalLM config.json fields without pulling extra dependencies"
    )]
    pub fn from_safetensors_config_json(json: &str) -> Result<Self, K3Error> {
        let obj = parse_json_object(json)?;
        if let Some(mt) = json_opt_str(&obj, "model_type")?
            && mt != "dory2"
        {
            return Err(K3Error::CapabilityMismatch {
                architecture: mt.to_owned(),
                reason: format!("expected model_type 'dory2', got '{mt}'"),
            });
        }
        if let Some(act) = json_opt_str(&obj, "hidden_act")?
            && act != "relu2"
        {
            return Err(K3Error::CapabilityMismatch {
                architecture: "dory2".to_owned(),
                reason: format!("Dory 2.0 requires hidden_act 'relu2', got '{act}'"),
            });
        }

        let mut recipe = Self::new();
        if let Some(v) = json_opt_u32(&obj, "n_input_layers")? {
            recipe.n_input_layers = v;
        }
        if let Some(v) = json_opt_u32(&obj, "n_recurrent_layers")? {
            recipe.n_recurrent_layers = v;
        }
        if let Some(v) = json_opt_u32(&obj, "n_output_layers")? {
            recipe.n_output_layers = v;
        }
        if let Some(v) = json_opt_u32(&obj, "n_recurrent_loops")? {
            recipe = recipe.with_loops(v)?;
        } else if let Some(v) = json_opt_u32(&obj, "num_loops")? {
            recipe = recipe.with_loops(v)?;
        }
        if let Some(pattern) = json_opt_str(&obj, "layer_pattern")? {
            recipe.layer_pattern = Cow::Owned(pattern.to_owned());
        } else if let Some(val) = obj.get("layer_types") {
            let items = val.as_array().ok_or_else(|| K3Error::CapabilityMismatch {
                architecture: "dory2".to_owned(),
                reason: "config.json 'layer_types' must be an array of strings".to_owned(),
            })?;
            let mut pattern = String::with_capacity(items.len());
            for item in items {
                let s = item.as_str().ok_or_else(|| K3Error::CapabilityMismatch {
                    architecture: "dory2".to_owned(),
                    reason: "config.json 'layer_types' elements must be strings".to_owned(),
                })?;
                let ch = match s {
                    "linear_attention" => 'M',
                    "full_attention" => '*',
                    "mlp" => '-',
                    other => {
                        return Err(K3Error::CapabilityMismatch {
                            architecture: "dory2".to_owned(),
                            reason: format!("unsupported Dory 2.0 layer_types entry '{other}'"),
                        });
                    }
                };
                pattern.push(ch);
            }
            recipe.layer_pattern = Cow::Owned(pattern);
        }
        if let Some(mode) = json_opt_str(&obj, "recurrent_kv_cache_mode")? {
            recipe.kv_cache_mode = Self::parse_kv_cache_mode(mode)?;
        }
        if let Some(v) = json_opt_u32(&obj, "hidden_size")? {
            recipe.hidden_dim = v;
        }
        if let Some(v) = json_opt_u32(&obj, "intermediate_size")? {
            recipe.ffn_dim = v;
        }
        if let Some(v) = json_opt_u32(&obj, "num_attention_heads")? {
            recipe.num_heads = v;
        }
        if let Some(v) = json_opt_u32(&obj, "num_key_value_heads")? {
            recipe.num_kv_heads = v;
        }
        if let Some(v) = json_opt_u32(&obj, "head_dim")? {
            recipe.head_dim = v;
        } else if recipe.hidden_dim != 3072 && recipe.num_heads > 0 {
            recipe.head_dim = recipe.hidden_dim / recipe.num_heads;
        }
        if let Some(v) = json_opt_u32(&obj, "vocab_size")? {
            recipe.vocab_size = v as usize;
        }
        if let Some(v) = json_opt_f32(&obj, "rms_norm_eps")? {
            recipe.rms_norm_eps = v;
        }
        if let Some(v) = json_opt_f32(&obj, "rope_theta")? {
            recipe.rope_theta = v;
        } else if let Some(JsonValue::Object(rope_params)) = obj.get("rope_parameters")
            && let Some(v) = json_opt_f32(rope_params, "rope_theta")?
        {
            recipe.rope_theta = v;
        }
        if let Some(v) = json_opt_u32(&obj, "loop_conditioning_hidden_size")? {
            recipe.loop_cond_hidden_size = v;
        }
        if let Some(v) = json_opt_u32(&obj, "loop_conditioning_max_loops")? {
            recipe.loop_cond_max_loops = v;
        }
        if let Some(v) = json_opt_u32(&obj, "loop_adapter_rank")? {
            recipe.loop_adapter_rank = v;
        }
        if let Some(b) = json_opt_bool(&obj, "loop_input_mixing")? {
            recipe.loop_input_mixing = b;
        }
        if let Some(v) = json_opt_u32(&obj, "linear_conv_kernel_dim")? {
            recipe.ssm_conv_kernel = v;
        }
        if let Some(v) = json_opt_u32(&obj, "linear_num_value_heads")? {
            recipe.ssm_dt_rank = v;
        }
        if let Some(sv) = json_opt_u32(&obj, "linear_value_head_dim")? {
            let inner =
                recipe
                    .ssm_dt_rank
                    .checked_mul(sv)
                    .ok_or_else(|| K3Error::CapabilityMismatch {
                        architecture: "dory2".to_owned(),
                        reason: "linear_num_value_heads * linear_value_head_dim overflow"
                            .to_owned(),
                    })?;
            recipe.ssm_d_inner = inner;
        }
        if let Some(v) = json_opt_u32(&obj, "linear_num_key_heads")? {
            recipe.ssm_n_group = v;
        }
        if let Some(v) = json_opt_u32(&obj, "linear_key_head_dim")? {
            recipe.ssm_d_state = v;
        }
        if let Some(v) = json_opt_u32(&obj, "linear_num_householder")? {
            recipe.ssm_n_householder = v;
        }

        recipe.validate_hyperparams()?;
        Ok(recipe)
    }

    /// Hydrates a [`Dory2Recipe`] from a [`SafeTensorsFile`] using either an embedded
    /// `"config_json"` metadata entry, stringified `dory2.*` / Hugging Face `"__metadata__"`
    /// keys, or standard [`ModelMetadata`] fields.
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] if the architecture conflicts with `"dory2"` or any
    /// parsed field fails validation.
    #[expect(
        clippy::too_many_lines,
        reason = "hydrates SafeTensors __metadata__ entries covering both config_json and flat keys"
    )]
    pub fn from_safetensors(sf: &SafeTensorsFile<'_>) -> Result<Self, K3Error> {
        let arch = sf.architecture();
        if arch != "dory2" && arch != "unknown" {
            return Err(K3Error::CapabilityMismatch {
                architecture: arch.to_owned(),
                reason: format!(
                    "Dory2Recipe expects SafeTensors architecture 'dory2', got '{arch}'"
                ),
            });
        }
        if let Some(cfg_json) = sf.metadata_value("config_json") {
            return Self::from_safetensors_config_json(cfg_json);
        }

        let meta = sf.custom_metadata();
        let mut recipe = Self::new();
        if let Some(v) = sf
            .metadata()
            .embedding_dim()
            .checked_sub(0)
            .filter(|&v| v > 0)
            && let Ok(dim) = u32::try_from(v)
        {
            recipe.hidden_dim = dim;
        }
        if let Some(v) = sf
            .metadata()
            .feed_forward_length()
            .and_then(|v| u32::try_from(v).ok())
            .filter(|&v| v > 0)
        {
            recipe.ffn_dim = v;
        }
        if let Some(v) = u32::try_from(sf.metadata().head_count())
            .ok()
            .filter(|&v| v > 0)
        {
            recipe.num_heads = v;
        }
        if let Some(v) = u32::try_from(sf.metadata().head_count_kv())
            .ok()
            .filter(|&v| v > 0)
        {
            recipe.num_kv_heads = v;
        }
        if let Some(v) = sf
            .metadata()
            .key_length()
            .and_then(|v| u32::try_from(v).ok())
            .filter(|&v| v > 0)
        {
            recipe.head_dim = v;
        } else if recipe.hidden_dim != 3072 && recipe.num_heads > 0 {
            recipe.head_dim = recipe.hidden_dim / recipe.num_heads;
        }
        if let Some(v) = sf.metadata().rms_norm_eps() {
            recipe.rms_norm_eps = v;
        }
        if let Some(v) = sf.metadata().rope_freq_base() {
            recipe.rope_theta = v;
        }
        if let Some(v) = sf.metadata().vocab_size().filter(|&v| v > 0) {
            recipe.vocab_size = v;
        } else if let Some(embd) = sf
            .metadata()
            .find_tensor("model.embed_tokens.weight")
            .or_else(|| sf.metadata().find_tensor("token_embd.weight"))
            && embd.shape().len() >= 2
            && embd.shape()[2..].iter().all(|&d| d == 1)
        {
            let hidden = recipe.hidden_dim as usize;
            let (d0, d1) = (embd.shape()[0], embd.shape()[1]);
            if d0 == hidden && d1 > 0 {
                recipe.vocab_size = d1;
            } else if d1 == hidden && d0 > 0 {
                recipe.vocab_size = d0;
            }
        }

        if let Some(v) = meta_parse_u32(meta, &["dory2.input_layer_count", "n_input_layers"])? {
            recipe.n_input_layers = v;
        }
        if let Some(v) =
            meta_parse_u32(meta, &["dory2.recurrent_layer_count", "n_recurrent_layers"])?
        {
            recipe.n_recurrent_layers = v;
        }
        if let Some(v) = meta_parse_u32(meta, &["dory2.output_layer_count", "n_output_layers"])? {
            recipe.n_output_layers = v;
        }
        if let Some(v) = meta_parse_u32(meta, &["dory2.num_loops", "n_recurrent_loops"])? {
            recipe = recipe.with_loops(v)?;
        }
        if let Some(p) = meta
            .get("dory2.layer_pattern")
            .or_else(|| meta.get("layer_pattern"))
        {
            recipe.layer_pattern = Cow::Owned(p.trim().to_owned());
        }
        if let Some(m) = meta
            .get("dory2.recurrent_kv_cache_mode")
            .or_else(|| meta.get("recurrent_kv_cache_mode"))
        {
            recipe.kv_cache_mode = Self::parse_kv_cache_mode(m.trim())?;
        }
        if let Some(v) = meta_parse_u32(
            meta,
            &[
                "dory2.loop_conditioning.hidden_size",
                "loop_conditioning_hidden_size",
            ],
        )? {
            recipe.loop_cond_hidden_size = v;
        }
        if let Some(v) = meta_parse_u32(
            meta,
            &[
                "dory2.loop_conditioning.max_loops",
                "loop_conditioning_max_loops",
            ],
        )? {
            recipe.loop_cond_max_loops = v;
        }
        if let Some(v) = meta_parse_u32(meta, &["dory2.loop_adapter_rank", "loop_adapter_rank"])? {
            recipe.loop_adapter_rank = v;
        }
        if let Some(b) = meta_parse_bool(meta, &["dory2.loop_input_mixing", "loop_input_mixing"])? {
            recipe.loop_input_mixing = b;
        }
        if let Some(v) = meta_parse_u32(meta, &["dory2.ssm.conv_kernel", "linear_conv_kernel_dim"])?
        {
            recipe.ssm_conv_kernel = v;
        }
        if let Some(v) = meta_parse_u32(
            meta,
            &["dory2.ssm.time_step_rank", "linear_num_value_heads"],
        )? {
            recipe.ssm_dt_rank = v;
        }
        if let Some(v) = meta_parse_u32(meta, &["dory2.ssm.inner_size"])? {
            recipe.ssm_d_inner = v;
        } else if let Some(sv) = meta_parse_u32(meta, &["linear_value_head_dim"])? {
            recipe.ssm_d_inner =
                recipe
                    .ssm_dt_rank
                    .checked_mul(sv)
                    .ok_or_else(|| K3Error::CapabilityMismatch {
                        architecture: "dory2".to_owned(),
                        reason: "linear_num_value_heads * linear_value_head_dim overflow"
                            .to_owned(),
                    })?;
        }
        if let Some(v) = meta_parse_u32(meta, &["dory2.ssm.group_count", "linear_num_key_heads"])? {
            recipe.ssm_n_group = v;
        }
        if let Some(v) = meta_parse_u32(meta, &["dory2.ssm.state_size", "linear_key_head_dim"])? {
            recipe.ssm_d_state = v;
        }
        if let Some(v) = meta_parse_u32(
            meta,
            &["dory2.ssm.householder_count", "linear_num_householder"],
        )? {
            recipe.ssm_n_householder = v;
        }

        recipe.validate_hyperparams()?;
        Ok(recipe)
    }

    /// Validates all `dory2` hyperparameters, `M*-` pattern invariants, and checked GDP buffer bounds.
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] on any invalid dimension, loop count, overflow, or
    /// malformed layer pattern.
    #[expect(
        clippy::too_many_lines,
        reason = "validates all dory2 layer counts, pattern chars, conditioning, GQA, and GDP invariants"
    )]
    pub fn validate_hyperparams(&self) -> Result<(), K3Error> {
        if self.n_recurrent_layers == 0 {
            return Err(K3Error::CapabilityMismatch {
                architecture: "dory2".to_owned(),
                reason: "dory2.recurrent_layer_count must be > 0".to_owned(),
            });
        }
        if self.n_loops == 0 || self.n_loops > 4 {
            return Err(K3Error::CapabilityMismatch {
                architecture: "dory2".to_owned(),
                reason: format!("dory2.num_loops must be in 1..=4, got {}", self.n_loops),
            });
        }
        if self.loop_cond_max_loops == 0 {
            return Err(K3Error::CapabilityMismatch {
                architecture: "dory2".to_owned(),
                reason: "dory2.loop_conditioning.max_loops must be > 0".to_owned(),
            });
        }
        let n_physical = self
            .n_input_layers
            .checked_add(self.n_recurrent_layers)
            .and_then(|s| s.checked_add(self.n_output_layers))
            .ok_or_else(|| K3Error::CapabilityMismatch {
                architecture: "dory2".to_owned(),
                reason: "dory2 physical layer count overflow".to_owned(),
            })?;
        let _n_virtual = self
            .n_recurrent_layers
            .checked_mul(self.n_loops)
            .and_then(|r| r.checked_add(self.n_input_layers))
            .and_then(|s| s.checked_add(self.n_output_layers))
            .ok_or_else(|| K3Error::CapabilityMismatch {
                architecture: "dory2".to_owned(),
                reason: "dory2 virtual layer count overflow".to_owned(),
            })?;
        if self.layer_pattern.chars().count() != n_physical as usize {
            return Err(K3Error::CapabilityMismatch {
                architecture: "dory2".to_owned(),
                reason: format!(
                    "dory2.layer_pattern length ({}) must equal physical layer count ({n_physical})",
                    self.layer_pattern.chars().count()
                ),
            });
        }
        for (p, ch) in self.layer_pattern.chars().enumerate() {
            Dory2SubLayerKind::from_pattern_char(ch).map_err(|_| K3Error::CapabilityMismatch {
                architecture: "dory2".to_owned(),
                reason: format!(
                    "invalid character '{ch}' at physical layer {p} in dory2.layer_pattern"
                ),
            })?;
        }
        if self.hidden_dim < 2
            || self.loop_cond_hidden_size == 0
            || self.loop_cond_hidden_size % 2 != 0
            || self.loop_cond_hidden_size > self.hidden_dim
            || self.loop_adapter_rank > self.hidden_dim
        {
            return Err(K3Error::CapabilityMismatch {
                architecture: "dory2".to_owned(),
                reason: "invalid dory2 loop conditioning or adapter dimensions".to_owned(),
            });
        }
        if self.ffn_dim == 0
            || self.num_heads == 0
            || self.num_kv_heads == 0
            || self.num_heads % self.num_kv_heads != 0
            || self.head_dim < 2
            || self.head_dim % 2 != 0
            || self.vocab_size == 0
        {
            return Err(K3Error::CapabilityMismatch {
                architecture: "dory2".to_owned(),
                reason: "invalid dory2 attention, MLP, or vocab dimensions".to_owned(),
            });
        }
        if !self.rms_norm_eps.is_finite()
            || self.rms_norm_eps <= 0.0
            || !self.rope_theta.is_finite()
            || self.rope_theta <= 0.0
        {
            return Err(K3Error::CapabilityMismatch {
                architecture: "dory2".to_owned(),
                reason: "dory2 rms_norm_eps and rope_theta must be positive and finite".to_owned(),
            });
        }
        let hv = self.ssm_dt_rank;
        let hk = self.ssm_n_group;
        let sk = self.ssm_d_state;
        let inner = self.ssm_d_inner;
        let m = self.ssm_n_householder;
        if hv == 0
            || hk == 0
            || hv % hk != 0
            || inner == 0
            || inner % hv != 0
            || sk == 0
            || m == 0
            || m > DORY2_MAX_HOUSEHOLDER
            || self.ssm_conv_kernel < 2
        {
            return Err(K3Error::CapabilityMismatch {
                architecture: "dory2".to_owned(),
                reason: "invalid dory2 Gated DeltaProduct SSM dimensions".to_owned(),
            });
        }
        let _ = self.gdp_conv_dim_checked_u32()?;
        let _ = self.gdp_state_elems_checked_u32()?;
        Ok(())
    }

    fn gdp_conv_dim_checked_u32(&self) -> Result<u32, K3Error> {
        let kd = self
            .ssm_n_group
            .checked_mul(self.ssm_d_state)
            .ok_or_else(|| K3Error::CapabilityMismatch {
                architecture: "dory2".to_owned(),
                reason: "dory2 GDP key_dim overflow (u32)".to_owned(),
            })?;
        let m_plus_1 =
            self.ssm_n_householder
                .checked_add(1)
                .ok_or_else(|| K3Error::CapabilityMismatch {
                    architecture: "dory2".to_owned(),
                    reason: "dory2 GDP m + 1 overflow (u32)".to_owned(),
                })?;
        let v_part = self
            .ssm_n_householder
            .checked_mul(self.ssm_d_inner)
            .ok_or_else(|| K3Error::CapabilityMismatch {
                architecture: "dory2".to_owned(),
                reason: "dory2 GDP m * inner overflow (u32)".to_owned(),
            })?;
        let k_part = m_plus_1
            .checked_mul(kd)
            .ok_or_else(|| K3Error::CapabilityMismatch {
                architecture: "dory2".to_owned(),
                reason: "dory2 GDP (m + 1) * key_dim overflow (u32)".to_owned(),
            })?;
        let conv_dim = v_part
            .checked_add(k_part)
            .ok_or_else(|| K3Error::CapabilityMismatch {
                architecture: "dory2".to_owned(),
                reason: "dory2 GDP conv_dim overflow (u32)".to_owned(),
            })?;
        let d_conv_minus_1 = self.ssm_conv_kernel - 1;
        if conv_dim > u32::MAX / d_conv_minus_1 {
            return Err(K3Error::CapabilityMismatch {
                architecture: "dory2".to_owned(),
                reason: "dory2 GDP conv_dim * (d_conv - 1) overflows u32".to_owned(),
            });
        }
        Ok(conv_dim)
    }

    fn gdp_state_elems_checked_u32(&self) -> Result<u32, K3Error> {
        self.ssm_d_state
            .checked_mul(self.ssm_d_inner)
            .ok_or_else(|| K3Error::CapabilityMismatch {
                architecture: "dory2".to_owned(),
                reason: "dory2 GDP sk * inner overflows u32".to_owned(),
            })
    }

    /// Total physical layer count (`n_input + n_recurrent + n_output`).
    #[must_use]
    pub const fn physical_layer_count(&self) -> u32 {
        self.n_input_layers
            .saturating_add(self.n_recurrent_layers)
            .saturating_add(self.n_output_layers)
    }

    /// Total virtual execution layer count (`n_input + n_recurrent * n_loops + n_output`).
    #[must_use]
    pub const fn virtual_layer_count(&self) -> u32 {
        self.n_input_layers
            .saturating_add(self.n_recurrent_layers.saturating_mul(self.n_loops))
            .saturating_add(self.n_output_layers)
    }

    /// Resolves the [`Dory2SubLayerKind`] for physical layer `physical_idx`.
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] if out of bounds or pattern char is invalid.
    pub fn sublayer_kind(&self, physical_idx: u32) -> Result<Dory2SubLayerKind, K3Error> {
        let n_physical = self.physical_layer_count();
        if physical_idx >= n_physical {
            return Err(K3Error::CapabilityMismatch {
                architecture: "dory2".to_owned(),
                reason: format!(
                    "physical layer index {physical_idx} out of bounds (physical_layer_count={n_physical})"
                ),
            });
        }
        let ch = self
            .layer_pattern
            .chars()
            .nth(physical_idx as usize)
            .ok_or_else(|| K3Error::CapabilityMismatch {
                architecture: "dory2".to_owned(),
                reason: format!(
                    "dory2.layer_pattern missing entry for physical layer {physical_idx}"
                ),
            })?;
        Dory2SubLayerKind::from_pattern_char(ch)
    }

    /// Maps a virtual execution layer index (`0..virtual_layer_count()`) to its physical layer index.
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] if `virtual_idx >= virtual_layer_count()`.
    pub fn virtual_to_physical_layer(&self, virtual_idx: u32) -> Result<u32, K3Error> {
        let total = self.virtual_layer_count();
        if virtual_idx >= total {
            return Err(K3Error::CapabilityMismatch {
                architecture: "dory2".to_owned(),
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

    /// Maps a virtual layer index to its cache-layer index matching `llama.cpp` `dory2.cpp`:
    /// only recurrent `'*'` attention layers share physical index `p` in `LastLoop` mode;
    /// `'M'` GDP layers and `'-'` MLP layers always retain virtual index `virtual_idx`.
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] if out of bounds or pattern char is invalid.
    pub fn virtual_to_cache_layer(&self, virtual_idx: u32) -> Result<u32, K3Error> {
        let physical = self.virtual_to_physical_layer(virtual_idx)?;
        let kind = self.sublayer_kind(physical)?;
        let is_recurrent = physical >= self.n_input_layers
            && physical < self.n_input_layers.saturating_add(self.n_recurrent_layers);
        if kind == Dory2SubLayerKind::FullAttention
            && is_recurrent
            && self.kv_cache_mode == DoryKvCacheMode::LastLoop
        {
            Ok(physical)
        } else {
            Ok(virtual_idx)
        }
    }

    fn count_kind_in_physical_range(
        &self,
        start: u32,
        end: u32,
        target: Dory2SubLayerKind,
    ) -> Result<usize, K3Error> {
        let mut count = 0_usize;
        for p in start..end {
            if self.sublayer_kind(p)? == target {
                count += 1;
            }
        }
        Ok(count)
    }

    /// Compact attention KV slot count across `'*'` layers, honoring `per_loop` vs `last_loop`.
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] if `layer_pattern` is invalid.
    pub fn attention_kv_layer_count(&self) -> Result<usize, K3Error> {
        let rec_start = self.n_input_layers;
        let out_start = rec_start.saturating_add(self.n_recurrent_layers);
        let n_phys = self.physical_layer_count();

        let in_attn =
            self.count_kind_in_physical_range(0, rec_start, Dory2SubLayerKind::FullAttention)?;
        let rec_attn = self.count_kind_in_physical_range(
            rec_start,
            out_start,
            Dory2SubLayerKind::FullAttention,
        )?;
        let out_attn =
            self.count_kind_in_physical_range(out_start, n_phys, Dory2SubLayerKind::FullAttention)?;
        let rec_slots = match self.kv_cache_mode {
            DoryKvCacheMode::PerLoop => rec_attn.saturating_mul(self.n_loops as usize),
            DoryKvCacheMode::LastLoop => rec_attn,
        };
        Ok(in_attn.saturating_add(rec_slots).saturating_add(out_attn))
    }

    /// Compact GDP state slot count across all virtual `'M'` passes (always per-loop, never shared).
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] if `layer_pattern` is invalid.
    pub fn gdp_state_layer_count(&self) -> Result<usize, K3Error> {
        let rec_start = self.n_input_layers;
        let out_start = rec_start.saturating_add(self.n_recurrent_layers);
        let n_phys = self.physical_layer_count();

        let in_m =
            self.count_kind_in_physical_range(0, rec_start, Dory2SubLayerKind::GatedDeltaProduct)?;
        let rec_m = self.count_kind_in_physical_range(
            rec_start,
            out_start,
            Dory2SubLayerKind::GatedDeltaProduct,
        )?;
        let out_m = self.count_kind_in_physical_range(
            out_start,
            n_phys,
            Dory2SubLayerKind::GatedDeltaProduct,
        )?;
        Ok(in_m
            .saturating_add(rec_m.saturating_mul(self.n_loops as usize))
            .saturating_add(out_m))
    }

    /// Maps a virtual layer index to its compact attention KV slot (`0..attention_kv_layer_count()`),
    /// returning `None` for `'M'` and `'-'` layers.
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] if out of bounds or pattern is invalid.
    pub fn virtual_to_attention_kv_slot(&self, virtual_idx: u32) -> Result<Option<usize>, K3Error> {
        let physical = self.virtual_to_physical_layer(virtual_idx)?;
        if !self.sublayer_kind(physical)?.has_kv_cache() {
            return Ok(None);
        }
        let rec_start = self.n_input_layers;
        let out_phys_start = rec_start.saturating_add(self.n_recurrent_layers);
        let in_attn =
            self.count_kind_in_physical_range(0, rec_start, Dory2SubLayerKind::FullAttention)?;
        let rec_attn = self.count_kind_in_physical_range(
            rec_start,
            out_phys_start,
            Dory2SubLayerKind::FullAttention,
        )?;

        if virtual_idx < self.n_input_layers {
            return Ok(Some(self.count_kind_in_physical_range(
                0,
                physical,
                Dory2SubLayerKind::FullAttention,
            )?));
        }
        let rec_span = self.n_recurrent_layers.saturating_mul(self.n_loops);
        let rec_virt_end = self.n_input_layers.saturating_add(rec_span);
        if virtual_idx < rec_virt_end {
            let rec_offset = self.count_kind_in_physical_range(
                rec_start,
                physical,
                Dory2SubLayerKind::FullAttention,
            )?;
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
        let out_offset = self.count_kind_in_physical_range(
            out_phys_start,
            physical,
            Dory2SubLayerKind::FullAttention,
        )?;
        Ok(Some(
            in_attn.saturating_add(rec_slots).saturating_add(out_offset),
        ))
    }

    /// Maps a virtual layer index to its distinct GDP state slot (`0..gdp_state_layer_count()`),
    /// returning `None` for `'*'` and `'-'` layers. Always isolated per virtual pass.
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] if out of bounds or pattern is invalid.
    pub fn virtual_to_gdp_state_slot(&self, virtual_idx: u32) -> Result<Option<usize>, K3Error> {
        let physical = self.virtual_to_physical_layer(virtual_idx)?;
        if !self.sublayer_kind(physical)?.has_gdp_state() {
            return Ok(None);
        }
        let rec_start = self.n_input_layers;
        let out_phys_start = rec_start.saturating_add(self.n_recurrent_layers);
        let in_m =
            self.count_kind_in_physical_range(0, rec_start, Dory2SubLayerKind::GatedDeltaProduct)?;
        let rec_m = self.count_kind_in_physical_range(
            rec_start,
            out_phys_start,
            Dory2SubLayerKind::GatedDeltaProduct,
        )?;

        if virtual_idx < self.n_input_layers {
            return Ok(Some(self.count_kind_in_physical_range(
                0,
                physical,
                Dory2SubLayerKind::GatedDeltaProduct,
            )?));
        }
        let rec_span = self.n_recurrent_layers.saturating_mul(self.n_loops);
        let rec_virt_end = self.n_input_layers.saturating_add(rec_span);
        if virtual_idx < rec_virt_end {
            let loop_idx = ((virtual_idx - self.n_input_layers) / self.n_recurrent_layers) as usize;
            let rec_offset = self.count_kind_in_physical_range(
                rec_start,
                physical,
                Dory2SubLayerKind::GatedDeltaProduct,
            )?;
            return Ok(Some(
                in_m.saturating_add(loop_idx.saturating_mul(rec_m))
                    .saturating_add(rec_offset),
            ));
        }
        let out_offset = self.count_kind_in_physical_range(
            out_phys_start,
            physical,
            Dory2SubLayerKind::GatedDeltaProduct,
        )?;
        Ok(Some(
            in_m.saturating_add(rec_m.saturating_mul(self.n_loops as usize))
                .saturating_add(out_offset),
        ))
    }

    /// Concatenated GDP `conv1d` channel width `cd = m * vd + (m + 1) * hk * sk`.
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] on dimension overflow.
    pub fn gdp_conv_dim(&self) -> Result<usize, K3Error> {
        Ok(self.gdp_conv_dim_checked_u32()? as usize)
    }

    /// Elements per virtual `'M'` pass for `conv1d` history (`(d_conv - 1) * cd`).
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] on dimension overflow.
    pub fn gdp_conv_elems_per_layer(&self) -> Result<usize, K3Error> {
        let cd = self.gdp_conv_dim()?;
        let hist = (self.ssm_conv_kernel - 1) as usize;
        cd.checked_mul(hist)
            .ok_or_else(|| K3Error::CapabilityMismatch {
                architecture: "dory2".to_owned(),
                reason: "dory2 GDP conv history element count overflow".to_owned(),
            })
    }

    /// Elements per virtual `'M'` pass for the `[sk, sv, hv]` recurrent matrix (`sk * vd`).
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] on dimension overflow.
    pub fn gdp_state_elems_per_layer(&self) -> Result<usize, K3Error> {
        Ok(self.gdp_state_elems_checked_u32()? as usize)
    }

    /// Total `f32` elements required for all virtual `'M'` GDP `conv1d` and `[sk, sv, hv]` states.
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] on overflow or invalid pattern.
    pub fn gdp_state_f32_len(&self) -> Result<usize, K3Error> {
        let slots = self.gdp_state_layer_count()?;
        let per_slot = self
            .gdp_conv_elems_per_layer()?
            .checked_add(self.gdp_state_elems_per_layer()?)
            .ok_or_else(|| K3Error::CapabilityMismatch {
                architecture: "dory2".to_owned(),
                reason: "dory2 GDP per-slot state size overflow".to_owned(),
            })?;
        slots
            .checked_mul(per_slot)
            .ok_or_else(|| K3Error::CapabilityMismatch {
                architecture: "dory2".to_owned(),
                reason: "dory2 total GDP state size overflow".to_owned(),
            })
    }

    /// Builds the compact attention-only [`KvGeometry`] covering `'*'` layers for `seq_capacity`.
    ///
    /// # Errors
    /// Returns [`K3Error`] if hyperparameters are invalid, there are zero `'*'` layers, or sizing overflows.
    pub fn kv_geometry(&self, seq_capacity: usize) -> Result<KvGeometry, K3Error> {
        self.validate_hyperparams()?;
        let num_layers = self.attention_kv_layer_count()?;
        if num_layers == 0 {
            return Err(K3Error::CapabilityMismatch {
                architecture: "dory2".to_owned(),
                reason: "dory2 recipe contains zero full-attention ('*') layers for KV geometry"
                    .to_owned(),
            });
        }
        KvGeometry::new(
            num_layers,
            self.num_kv_heads as usize,
            self.head_dim as usize,
            seq_capacity,
            None,
        )
    }

    /// Total `f32` elements for inline attention KV cache plus all virtual `'M'` GDP recurrent
    /// and `conv1d` states.
    ///
    /// Passing a buffer of this length in [`ExecutionContext`] keeps all GDP state inline in the
    /// slot buffer with zero global state cache interaction.
    ///
    /// # Errors
    /// Returns [`K3Error`] on invalid hyperparameters or arithmetic overflow.
    pub fn total_state_f32_len(&self, seq_capacity: usize) -> Result<usize, K3Error> {
        self.validate_hyperparams()?;
        let kv_len = if self.attention_kv_layer_count()? > 0 {
            self.kv_geometry(seq_capacity)?.required_f32_len()?
        } else {
            0
        };
        let gdp_len = self.gdp_state_f32_len()?;
        kv_len
            .checked_add(gdp_len)
            .ok_or_else(|| K3Error::CapabilityMismatch {
                architecture: "dory2".to_owned(),
                reason: "dory2 total KV + GDP state length overflow".to_owned(),
            })
    }

    /// Allocates a zero-initialized [`Dory2RecurrentState`] sized for this recipe.
    ///
    /// # Errors
    /// Returns [`K3Error`] if hyperparameters are invalid or element counts overflow.
    pub fn new_recurrent_state(&self) -> Result<Dory2RecurrentState, K3Error> {
        self.validate_hyperparams()?;
        Dory2RecurrentState::new(
            self.gdp_state_layer_count()?,
            self.gdp_conv_elems_per_layer()?,
            self.gdp_state_elems_per_layer()?,
        )
    }
}

impl ArchRecipe for Dory2Recipe {
    fn architecture_id(&self) -> &'static str {
        "dory2"
    }

    fn recipe_version(&self) -> &'static str {
        "1.0.0"
    }

    fn target_layouts(&self) -> &'static [&'static str] {
        &["native", "ime_tile_8x16"]
    }

    fn requires_kv_cache(&self) -> bool {
        self.attention_kv_layer_count().unwrap_or(0) > 0
            || self.gdp_state_layer_count().unwrap_or(0) > 0
    }

    fn supports_quant(&self, quant: QuantType) -> bool {
        Self::is_supported_quant(quant)
    }

    fn validate_model(
        &self,
        metadata: &ModelMetadata,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        if metadata.architecture() != "dory2" {
            return Err(K3Error::CapabilityMismatch {
                architecture: metadata.architecture().to_owned(),
                reason: format!(
                    "Dory2Recipe cannot validate architecture '{}'",
                    metadata.architecture()
                ),
            });
        }
        self.validate_hyperparams()?;
        for desc in metadata.tensors() {
            if !self.supports_quant(desc.quant()) {
                return Err(K3Error::unsupported_tensor_quant(
                    "dory2",
                    desc.name(),
                    desc.quant(),
                ));
            }
            if weights.tensor_count() > 0
                && let Ok(view) = weights.tensor(desc.name())
                && !self.supports_quant(view.quant())
            {
                return Err(K3Error::unsupported_tensor_quant(
                    "dory2",
                    view.name(),
                    view.quant(),
                ));
            }
        }
        if weights.tensor_count() == 0 {
            return Ok(());
        }
        let _ = get_or_build_dory2_cache(self, weights)?;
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
                architecture: "dory2".to_owned(),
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
                architecture: "dory2".to_owned(),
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

// ============================================================================
// Pure math helpers for conditioning, norms, activations, and adaptive deltas
// ============================================================================

/// Computes numerically stable `softplus(x) = ln(1 + exp(x))`.
#[inline]
#[must_use]
pub fn softplus_f32(x: f32) -> f32 {
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

/// Computes `sigmoid(x) = 1 / (1 + exp(-x))` with overflow-safe saturation.
#[inline]
#[must_use]
pub fn sigmoid_f32(x: f32) -> f32 {
    if x <= -20.0 {
        0.0
    } else if x >= 20.0 {
        1.0
    } else {
        1.0_f32 / (1.0_f32 + (-x).exp())
    }
}

/// Computes `SiLU(x) = x * sigmoid(x)`.
#[inline]
#[must_use]
pub fn silu_f32(x: f32) -> f32 {
    x * sigmoid_f32(x)
}

/// Applies squared-ReLU (`max(0, x)^2`) elementwise in place.
pub fn relu2_in_place(values: &mut [f32]) {
    for v in values {
        let r = v.max(0.0);
        *v = r * r;
    }
}

/// Builds the `n_cond`-length sinusoidal Fourier embedding for a scalar `value`:
/// `[cos(100 * value * freq), sin(100 * value * freq)]` where
/// `freq[i] = exp(-i * ln(100) / (n_cond / 2))`.
///
/// # Errors
/// Returns [`K3Error::CapabilityMismatch`] if `n_cond == 0` or odd.
pub fn sinusoidal_loop_embedding(value: f32, n_cond: usize) -> Result<Vec<f32>, K3Error> {
    if n_cond == 0 || n_cond % 2 != 0 {
        return Err(K3Error::CapabilityMismatch {
            architecture: "dory2".to_owned(),
            reason: format!("loop conditioning dim must be positive and even, got {n_cond}"),
        });
    }
    let half = n_cond / 2;
    let ln100 = 100.0_f32.ln();
    #[expect(clippy::cast_precision_loss, reason = "n_cond fits cleanly in f32")]
    let half_f = half as f32;
    let mut out = vec![0.0_f32; n_cond];
    for i in 0..half {
        #[expect(clippy::cast_precision_loss, reason = "i < n_cond fits cleanly in f32")]
        let freq = (-(i as f32) * ln100 / half_f).exp();
        let angle = 100.0_f32 * value * freq;
        let (sin_a, cos_a) = angle.sin_cos();
        out[i] = cos_a;
        out[half + i] = sin_a;
    }
    Ok(out)
}

/// Applies the `Dory2.0` adaptive-delta recurrent loop state update across `[tokens, dim]`:
/// `beta = sigmoid(state_update_logits) * softplus(state_alpha)`,
/// `new_state = state + beta * (cur - state)`,
/// `gate = exit_gate_raw + (1.0 if loop_idx == 0 else 0.0)`,
/// `state = state + (new_state - state) * gate`.
///
/// # Errors
/// Returns [`K3Error::TensorBoundsError`] on mismatched slice lengths.
pub fn apply_adaptive_delta_state_update(
    state: &mut [f32],
    cur: &[f32],
    state_update_logits: &[f32],
    state_alpha_raw: &[f32],
    exit_gate_raw: &[f32],
    loop_idx: u32,
) -> Result<(), K3Error> {
    let dim = state_alpha_raw.len();
    if dim == 0
        || exit_gate_raw.len() != dim
        || state.len() != cur.len()
        || state.len() != state_update_logits.len()
        || state.len() % dim != 0
    {
        return Err(K3Error::TensorBoundsError {
            tensor_name: "state_update".to_owned(),
            offset: 0,
            byte_len: state.len(),
            buffer_len: dim,
            reason: format!(
                "adaptive-delta shape mismatch: state={}, cur={}, logits={}, alpha={dim}, exit_gate={}",
                state.len(),
                cur.len(),
                state_update_logits.len(),
                exit_gate_raw.len()
            ),
        });
    }
    let exit_bias = if loop_idx == 0 { 1.0_f32 } else { 0.0_f32 };
    let m = state.len() / dim;
    for t in 0..m {
        let off = t * dim;
        for j in 0..dim {
            let alpha = softplus_f32(state_alpha_raw[j]);
            let beta = sigmoid_f32(state_update_logits[off + j]) * alpha;
            let s = state[off + j];
            let new_s = s + beta * (cur[off + j] - s);
            let gate = exit_gate_raw[j] + exit_bias;
            state[off + j] = s + (new_s - s) * gate;
        }
    }
    Ok(())
}

/// Applies weighted `RMSNorm` rowwise over `[m, dim]`.
pub fn rmsnorm_rows(out: &mut [f32], inp: &[f32], weight: &[f32], m: usize, dim: usize, eps: f32) {
    #[expect(clippy::cast_precision_loss, reason = "dim fits cleanly in f32")]
    let dim_f = dim as f32;
    #[cfg(feature = "with-kernels")]
    let kernel = BaselineKernel::new();
    for t in 0..m {
        let src = &inp[t * dim..(t + 1) * dim];
        let dst = &mut out[t * dim..(t + 1) * dim];
        #[cfg(feature = "with-kernels")]
        let sq = kernel.dot_product_f32(src, src);
        #[cfg(not(feature = "with-kernels"))]
        let sq: f32 = src.iter().map(|&v| v * v).sum();
        let inv = 1.0_f32 / (sq / dim_f + eps).sqrt();
        let mut d_chunks = dst.chunks_exact_mut(4);
        let mut s_chunks = src.chunks_exact(4);
        let mut w_chunks = weight.chunks_exact(4);
        for ((dc, sc), wc) in (&mut d_chunks).zip(&mut s_chunks).zip(&mut w_chunks) {
            dc[0] = sc[0] * inv * wc[0];
            dc[1] = sc[1] * inv * wc[1];
            dc[2] = sc[2] * inv * wc[2];
            dc[3] = sc[3] * inv * wc[3];
        }
        for ((d, &x), &w) in d_chunks
            .into_remainder()
            .iter_mut()
            .zip(s_chunks.remainder())
            .zip(w_chunks.remainder())
        {
            *d = x * inv * w;
        }
    }
}

/// Applies grouped `RMSNorm` (`n_groups` independent groups of width `group_dim`) scaled by
/// `weight` (`[n_groups * group_dim]`) across `[m, n_groups * group_dim]`.
pub fn grouped_rmsnorm_rows(
    out: &mut [f32],
    inp: &[f32],
    weight: &[f32],
    m: usize,
    n_groups: usize,
    group_dim: usize,
    eps: f32,
) {
    let total = n_groups * group_dim;
    #[expect(clippy::cast_precision_loss, reason = "group_dim fits cleanly in f32")]
    let group_f = group_dim as f32;
    #[cfg(feature = "with-kernels")]
    let kernel = BaselineKernel::new();
    for t in 0..m {
        let row_in = &inp[t * total..(t + 1) * total];
        let row_out = &mut out[t * total..(t + 1) * total];
        for g in 0..n_groups {
            let start = g * group_dim;
            let end = start + group_dim;
            let src = &row_in[start..end];
            #[cfg(feature = "with-kernels")]
            let sq = kernel.dot_product_f32(src, src);
            #[cfg(not(feature = "with-kernels"))]
            let sq: f32 = src.iter().map(|&v| v * v).sum();
            let inv = 1.0_f32 / (sq / group_f + eps).sqrt();
            let mut d_chunks = row_out[start..end].chunks_exact_mut(4);
            let mut s_chunks = src.chunks_exact(4);
            let mut w_chunks = weight[start..end].chunks_exact(4);
            for ((dc, sc), wc) in (&mut d_chunks).zip(&mut s_chunks).zip(&mut w_chunks) {
                dc[0] = sc[0] * inv * wc[0];
                dc[1] = sc[1] * inv * wc[1];
                dc[2] = sc[2] * inv * wc[2];
                dc[3] = sc[3] * inv * wc[3];
            }
            for ((d, &x), &w) in d_chunks
                .into_remainder()
                .iter_mut()
                .zip(s_chunks.remainder())
                .zip(w_chunks.remainder())
            {
                *d = x * inv * w;
            }
        }
    }
}

// ============================================================================
// Internal weight cache and tensor resolution (GGUF + SafeTensors HF aliases)
// ============================================================================

#[derive(Debug, Clone)]
struct LinearWithBias {
    weight: DoryCachedWeight,
    bias: AlignedF32Vec,
}

#[derive(Debug, Clone)]
struct LayerLoopCondWeights {
    gamma: LinearWithBias,
    beta: LinearWithBias,
    gate: LinearWithBias,
    adapter_gate: Option<LinearWithBias>,
    adapter_up: Option<DoryCachedWeight>,
    adapter_down: Option<DoryCachedWeight>,
}

#[derive(Debug, Clone)]
struct GdpLayerWeights {
    wq: DoryCachedWeight,
    wk: DoryCachedWeight,
    wv: DoryCachedWeight,
    wgate: DoryCachedWeight,
    ssm_alpha: DoryCachedWeight,
    ssm_beta: DoryCachedWeight,
    ssm_a: AlignedF32Vec,
    ssm_dt_bias: AlignedF32Vec,
    /// Row-major `[conv_dim, d_conv]` contiguous taps per channel.
    ssm_conv1d: Vec<f32>,
    ssm_norm: AlignedF32Vec,
    ssm_out: DoryCachedWeight,
}

#[derive(Debug, Clone)]
struct GqaLayerWeights {
    wq: DoryCachedWeight,
    wk: DoryCachedWeight,
    wv: DoryCachedWeight,
    wo: DoryCachedWeight,
    q_norm: Option<AlignedF32Vec>,
    k_norm: Option<AlignedF32Vec>,
}

#[derive(Debug, Clone)]
struct Relu2MlpWeights {
    up: DoryCachedWeight,
    down: DoryCachedWeight,
}

#[derive(Debug, Clone)]
enum Dory2MixerWeights {
    Gdp(Box<GdpLayerWeights>),
    Gqa(Box<GqaLayerWeights>),
    Mlp(Box<Relu2MlpWeights>),
}

#[derive(Debug, Clone)]
struct Dory2LayerCache {
    attn_norm: AlignedF32Vec,
    loop_cond: Option<LayerLoopCondWeights>,
    mixer: Dory2MixerWeights,
}

#[derive(Debug, Clone)]
struct PrecomputedLayerCond {
    one_plus_gamma: Vec<f32>,
    beta: Vec<f32>,
    one_plus_gate: Vec<f32>,
    adapter_gate: Option<Vec<f32>>,
}

#[derive(Debug, Clone)]
struct PrecomputedLoopStep {
    entry_one_plus_gamma: Vec<f32>,
    entry_beta: Vec<f32>,
    entry_mix: Option<Vec<f32>>,
    exit_gate: Vec<f32>,
    layers: Vec<Option<PrecomputedLayerCond>>,
}

#[derive(Debug, Clone)]
struct PrecomputedLoopCond {
    steps: Vec<PrecomputedLoopStep>,
}

type LoopCondCacheVec = Vec<((u32, u32), Arc<PrecomputedLoopCond>)>;

#[derive(Debug, Clone)]
struct Dory2ModelCache {
    token_embd_name: String,
    token_embd_nvfp4_scale: f32,
    output_norm: AlignedF32Vec,
    lm_head: DoryCachedWeight,
    cond_up: LinearWithBias,
    cond_down: LinearWithBias,
    entry_norm: AlignedF32Vec,
    entry_gamma: LinearWithBias,
    entry_beta: LinearWithBias,
    exit_gate: LinearWithBias,
    input_mix: Option<LinearWithBias>,
    state_update: LinearWithBias,
    state_alpha: AlignedF32Vec,
    layers: Vec<Dory2LayerCache>,
    rope_inv_freq: Vec<f32>,
    cond_cache: Arc<Mutex<LoopCondCacheVec>>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Dory2CacheKey {
    lead_ptr: usize,
    lead_len: usize,
    lead_fingerprint: u64,
    tensor_count: usize,
    n_input_layers: u32,
    n_recurrent_layers: u32,
    n_output_layers: u32,
    hidden_dim: u32,
    ffn_dim: u32,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    vocab_size: usize,
    layer_pattern: String,
    loop_cond_hidden_size: u32,
    loop_adapter_rank: u32,
    loop_input_mixing: bool,
    ssm_conv_kernel: u32,
    ssm_d_inner: u32,
    ssm_d_state: u32,
    ssm_dt_rank: u32,
    ssm_n_group: u32,
    ssm_n_householder: u32,
}

type Dory2ModelCacheMap = VecDeque<(Dory2CacheKey, Arc<Dory2ModelCache>)>;

static DORY2_MODEL_CACHE: OnceLock<Mutex<Dory2ModelCacheMap>> = OnceLock::new();

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Dory2StateKey {
    kv_ptr: usize,
    kv_len: usize,
    slot_count: usize,
    conv_elems: usize,
    state_elems: usize,
}

static DORY2_STATE_CACHE: OnceLock<Mutex<VecDeque<(Dory2StateKey, Dory2RecurrentState)>>> =
    OnceLock::new();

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

fn cache_key_for(recipe: &Dory2Recipe, weights: &dyn ModelWeights) -> Dory2CacheKey {
    let lead = find_tensor_any(weights, &["token_embd.weight", "model.embed_tokens.weight"]);
    let (lead_ptr, lead_len, lead_fingerprint) = match lead {
        Some(v) => (
            v.as_bytes().as_ptr().addr(),
            v.as_bytes().len(),
            fingerprint_bytes(v.as_bytes()),
        ),
        None => (0, 0, 0),
    };
    Dory2CacheKey {
        lead_ptr,
        lead_len,
        lead_fingerprint,
        tensor_count: weights.tensor_count(),
        n_input_layers: recipe.n_input_layers,
        n_recurrent_layers: recipe.n_recurrent_layers,
        n_output_layers: recipe.n_output_layers,
        hidden_dim: recipe.hidden_dim,
        ffn_dim: recipe.ffn_dim,
        num_heads: recipe.num_heads,
        num_kv_heads: recipe.num_kv_heads,
        head_dim: recipe.head_dim,
        vocab_size: recipe.vocab_size,
        layer_pattern: recipe.layer_pattern.to_string(),
        loop_cond_hidden_size: recipe.loop_cond_hidden_size,
        loop_adapter_rank: recipe.loop_adapter_rank,
        loop_input_mixing: recipe.loop_input_mixing,
        ssm_conv_kernel: recipe.ssm_conv_kernel,
        ssm_d_inner: recipe.ssm_d_inner,
        ssm_d_state: recipe.ssm_d_state,
        ssm_dt_rank: recipe.ssm_dt_rank,
        ssm_n_group: recipe.ssm_n_group,
        ssm_n_householder: recipe.ssm_n_householder,
    }
}

fn get_or_build_dory2_cache(
    recipe: &Dory2Recipe,
    weights: &dyn ModelWeights,
) -> Result<Arc<Dory2ModelCache>, K3Error> {
    if let Some(ref attached) = recipe.physical_cache {
        return Ok(Arc::clone(attached));
    }
    let key = cache_key_for(recipe, weights);
    let cache_mutex = DORY2_MODEL_CACHE.get_or_init(|| Mutex::new(VecDeque::new()));
    {
        let guard = cache_mutex.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some((_, cached)) = guard.iter().find(|(k, _)| *k == key) {
            return Ok(Arc::clone(cached));
        }
    }
    let built = Arc::new(build_dory2_cache(recipe, weights)?);
    let mut guard = cache_mutex.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(pos) = guard.iter().position(|(k, _)| *k == key) {
        guard.remove(pos);
    }
    while guard.len() >= MAX_DORY2_MODEL_CACHE_ENTRIES {
        guard.pop_front();
    }
    guard.push_back((key, Arc::clone(&built)));
    Ok(built)
}

fn take_fallback_gdp_state(
    key: Dory2StateKey,
    reset: bool,
) -> Result<Dory2RecurrentState, K3Error> {
    let mutex = DORY2_STATE_CACHE.get_or_init(|| Mutex::new(VecDeque::new()));
    let mut state = {
        let mut guard = mutex.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(pos) = guard.iter().position(|(k, _)| *k == key) {
            guard
                .remove(pos)
                .map_or_else(Dory2RecurrentState::default, |(_, v)| v)
        } else {
            Dory2RecurrentState::default()
        }
    };
    state.ensure_geometry(key.slot_count, key.conv_elems, key.state_elems, reset)?;
    Ok(state)
}

fn restore_fallback_gdp_state(key: Dory2StateKey, state: Dory2RecurrentState) {
    let mutex = DORY2_STATE_CACHE.get_or_init(|| Mutex::new(VecDeque::new()));
    let mut guard = mutex.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(pos) = guard.iter().position(|(k, _)| *k == key) {
        guard.remove(pos);
    }
    while guard.len() >= MAX_DORY2_STATE_CACHE_ENTRIES {
        guard.pop_front();
    }
    guard.push_back((key, state));
}

fn find_tensor_any<'a>(weights: &'a dyn ModelWeights, names: &[&str]) -> Option<TensorView<'a>> {
    for &name in names {
        if weights.contains_tensor(name)
            && let Ok(view) = weights.tensor(name)
        {
            return Some(view);
        }
    }
    None
}

fn require_tensor_any<'a>(
    weights: &'a dyn ModelWeights,
    names: &[&str],
) -> Result<TensorView<'a>, K3Error> {
    find_tensor_any(weights, names).ok_or_else(|| K3Error::TensorBoundsError {
        tensor_name: names.first().copied().unwrap_or("").to_owned(),
        offset: 0,
        byte_len: 0,
        buffer_len: 0,
        reason: format!(
            "missing required dory2 tensor (tried: {})",
            names.join(", ")
        ),
    })
}

fn load_cached_matrix(
    weights: &dyn ModelWeights,
    names: &[&str],
    expected_rows: usize,
    expected_cols: usize,
) -> Result<DoryCachedWeight, K3Error> {
    let view = require_tensor_any(weights, names)?;
    if !Dory2Recipe::is_supported_quant(view.quant()) {
        return Err(K3Error::unsupported_tensor_quant(
            "dory2",
            view.name(),
            view.quant(),
        ));
    }
    let global_scale = if view.quant() == QuantType::NVFP4 {
        quant::resolve_nvfp4_global_scale(weights, view.name())?
    } else {
        1.0_f32
    };
    DoryCachedWeight::from_tensor_view_with_scale(&view, expected_rows, expected_cols, global_scale)
}

fn load_1d_cached(
    weights: &dyn ModelWeights,
    names: &[&str],
    expected_len: usize,
) -> Result<AlignedF32Vec, K3Error> {
    let view = require_tensor_any(weights, names)?;
    AlignedF32Vec::decode_view_cached(&view, expected_len)
}

fn load_1d_opt_cached(
    weights: &dyn ModelWeights,
    names: &[&str],
    expected_len: usize,
) -> Result<Option<AlignedF32Vec>, K3Error> {
    let Some(view) = find_tensor_any(weights, names) else {
        return Ok(None);
    };
    Ok(Some(AlignedF32Vec::decode_view_cached(
        &view,
        expected_len,
    )?))
}

fn load_linear_with_bias(
    weights: &dyn ModelWeights,
    weight_names: &[&str],
    bias_names: &[&str],
    out_rows: usize,
    in_cols: usize,
) -> Result<LinearWithBias, K3Error> {
    Ok(LinearWithBias {
        weight: load_cached_matrix(weights, weight_names, out_rows, in_cols)?,
        bias: load_1d_cached(weights, bias_names, out_rows)?,
    })
}

fn load_conv1d_weights(
    view: &TensorView<'_>,
    d_conv: usize,
    conv_dim: usize,
) -> Result<Vec<f32>, K3Error> {
    let mut shape = view.shape();
    while shape.len() > 2 && shape.last() == Some(&1) {
        shape = &shape[..shape.len() - 1];
    }
    let valid_shape = match shape {
        [d0, d1] => (*d0 == d_conv && *d1 == conv_dim) || (*d0 == conv_dim && *d1 == d_conv),
        [d0, d1, d2] => *d0 == conv_dim && *d1 == 1 && *d2 == d_conv,
        _ => false,
    };
    if !valid_shape {
        return Err(K3Error::TensorBoundsError {
            tensor_name: view.name().to_owned(),
            offset: view.offset(),
            byte_len: view.byte_len(),
            buffer_len: view.as_bytes().len(),
            reason: format!(
                "conv1d tensor shape {shape:?} does not match [d_conv={d_conv}, conv_dim={conv_dim}] or [conv_dim, 1, d_conv]"
            ),
        });
    }
    let total = conv_dim
        .checked_mul(d_conv)
        .ok_or_else(|| K3Error::CapabilityMismatch {
            architecture: "dory2".to_owned(),
            reason: "conv1d element count overflow".to_owned(),
        })?;
    let mut out = vec![0.0_f32; total];
    let elem_bytes = match view.quant() {
        QuantType::F32 => 4,
        QuantType::F16 | QuantType::BF16 => 2,
        other => {
            return Err(K3Error::unsupported_tensor_quant(
                "dory2",
                view.name(),
                other,
            ));
        }
    };
    let required = total.saturating_mul(elem_bytes);
    let raw = view.as_bytes();
    if raw.len() < required {
        return Err(K3Error::TensorBoundsError {
            tensor_name: view.name().to_owned(),
            offset: view.offset(),
            byte_len: required,
            buffer_len: raw.len(),
            reason: format!(
                "conv1d byte len {} smaller than required {required}",
                raw.len()
            ),
        });
    }
    match view.quant() {
        QuantType::F32 => {
            for (dst, ch) in out.iter_mut().zip(raw[..required].chunks_exact(4)) {
                let v = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                *dst = if v.is_finite() { v } else { 0.0 };
            }
        }
        QuantType::F16 => {
            for (dst, ch) in out.iter_mut().zip(raw[..required].chunks_exact(2)) {
                *dst = f16_bits_to_f32_finite(u16::from_le_bytes([ch[0], ch[1]]));
            }
        }
        QuantType::BF16 => {
            for (dst, ch) in out.iter_mut().zip(raw[..required].chunks_exact(2)) {
                *dst = quant::bf16_to_f32_finite(u16::from_le_bytes([ch[0], ch[1]]));
            }
        }
        _ => unreachable!("conv1d quant validated above"),
    }
    Ok(out)
}

#[expect(
    clippy::too_many_lines,
    reason = "loads all global and per-physical-layer dory2 weights with GGUF and SafeTensors aliases"
)]
fn build_dory2_cache(
    recipe: &Dory2Recipe,
    weights: &dyn ModelWeights,
) -> Result<Dory2ModelCache, K3Error> {
    let n_embd = recipe.hidden_dim as usize;
    let n_ff = recipe.ffn_dim as usize;
    let n_head = recipe.num_heads as usize;
    let n_kv = recipe.num_kv_heads as usize;
    let head_dim = recipe.head_dim as usize;
    let q_dim = n_head * head_dim;
    let kv_dim = n_kv * head_dim;
    let n_cond = recipe.loop_cond_hidden_size as usize;
    let adapter_rank = recipe.loop_adapter_rank as usize;
    let hv = recipe.ssm_dt_rank as usize;
    let hk = recipe.ssm_n_group as usize;
    let sk = recipe.ssm_d_state as usize;
    let vd = recipe.ssm_d_inner as usize;
    let kd = hk * sk;
    let m_hh = recipe.ssm_n_householder as usize;
    let d_conv = recipe.ssm_conv_kernel as usize;
    let conv_dim = recipe.gdp_conv_dim()?;

    let embd_view =
        require_tensor_any(weights, &["token_embd.weight", "model.embed_tokens.weight"])?;
    if !Dory2Recipe::is_supported_quant(embd_view.quant()) {
        return Err(K3Error::unsupported_tensor_quant(
            "dory2",
            embd_view.name(),
            embd_view.quant(),
        ));
    }
    let (embd_rows, _) = quant::resolve_2d_dims(&embd_view, n_embd)?;
    if embd_rows < recipe.vocab_size {
        return Err(K3Error::TensorBoundsError {
            tensor_name: embd_view.name().to_owned(),
            offset: embd_view.offset(),
            byte_len: embd_view.byte_len(),
            buffer_len: embd_rows,
            reason: format!(
                "token_embd rows ({embd_rows}) smaller than vocab_size ({})",
                recipe.vocab_size
            ),
        });
    }
    let token_embd_name = embd_view.name().to_owned();
    let token_embd_nvfp4_scale = if embd_view.quant() == QuantType::NVFP4 {
        quant::resolve_nvfp4_global_scale(weights, embd_view.name())?
    } else {
        1.0_f32
    };
    let output_norm = load_1d_cached(
        weights,
        &["output_norm.weight", "model.norm.weight"],
        n_embd,
    )?;
    let lm_head_view =
        find_tensor_any(weights, &["output.weight", "lm_head.weight"]).unwrap_or(embd_view);
    if !Dory2Recipe::is_supported_quant(lm_head_view.quant()) {
        return Err(K3Error::unsupported_tensor_quant(
            "dory2",
            lm_head_view.name(),
            lm_head_view.quant(),
        ));
    }
    let lm_head_nvfp4_scale = if lm_head_view.quant() == QuantType::NVFP4 {
        quant::resolve_nvfp4_global_scale(weights, lm_head_view.name())?
    } else {
        1.0_f32
    };
    let lm_head = DoryCachedWeight::from_tensor_view_with_scale(
        &lm_head_view,
        recipe.vocab_size,
        n_embd,
        lm_head_nvfp4_scale,
    )?;

    let cond_up = load_linear_with_bias(
        weights,
        &["loop_cond_up.weight", "model.loop_conditioner.mlp.0.weight"],
        &["loop_cond_up.bias", "model.loop_conditioner.mlp.0.bias"],
        n_cond,
        2 * n_cond,
    )?;
    let cond_down = load_linear_with_bias(
        weights,
        &[
            "loop_cond_down.weight",
            "model.loop_conditioner.mlp.2.weight",
        ],
        &["loop_cond_down.bias", "model.loop_conditioner.mlp.2.bias"],
        n_cond,
        n_cond,
    )?;
    let entry_norm = load_1d_cached(
        weights,
        &[
            "loop_entry_norm.weight",
            "model.loop_seam.entry_norm.weight",
        ],
        n_embd,
    )?;
    let entry_gamma = load_linear_with_bias(
        weights,
        &[
            "loop_entry_gamma.weight",
            "model.loop_seam.entry_gamma.weight",
        ],
        &["loop_entry_gamma.bias", "model.loop_seam.entry_gamma.bias"],
        n_embd,
        n_cond,
    )?;
    let entry_beta = load_linear_with_bias(
        weights,
        &[
            "loop_entry_beta.weight",
            "model.loop_seam.entry_beta.weight",
        ],
        &["loop_entry_beta.bias", "model.loop_seam.entry_beta.bias"],
        n_embd,
        n_cond,
    )?;
    let exit_gate = load_linear_with_bias(
        weights,
        &["loop_exit_gate.weight", "model.loop_seam.exit_gate.weight"],
        &["loop_exit_gate.bias", "model.loop_seam.exit_gate.bias"],
        n_embd,
        n_cond,
    )?;
    let input_mix = if recipe.loop_input_mixing {
        Some(load_linear_with_bias(
            weights,
            &["loop_input_mix.weight", "model.loop_seam.input_mix.weight"],
            &["loop_input_mix.bias", "model.loop_seam.input_mix.bias"],
            n_embd,
            n_cond,
        )?)
    } else {
        None
    };
    let state_update = load_linear_with_bias(
        weights,
        &["state_update.weight", "model.state_update.proj.weight"],
        &["state_update.bias", "model.state_update.proj.bias"],
        n_embd,
        n_embd,
    )?;
    let state_alpha = load_1d_cached(
        weights,
        &[
            "state_alpha.weight",
            "state_alpha",
            "model.state_update.base_alpha_raw",
            "model.state_update.base_alpha_raw.weight",
        ],
        n_embd,
    )?;

    let n_physical = recipe.physical_layer_count();
    let mut layers = Vec::with_capacity(n_physical as usize);
    for p in 0..n_physical {
        let g_attn_norm = format!("blk.{p}.attn_norm.weight");
        let h_attn_norm = format!("model.layers.{p}.input_layernorm.weight");
        let h_attn_norm_alt = format!("model.layers.{p}.norm.weight");
        let attn_norm = load_1d_cached(
            weights,
            &[&g_attn_norm, &h_attn_norm, &h_attn_norm_alt],
            n_embd,
        )?;

        let loop_cond = if p >= recipe.n_input_layers {
            let gamma = load_linear_with_bias(
                weights,
                &[
                    &format!("blk.{p}.loop_gamma.weight"),
                    &format!("model.layers.{p}.loop_conditioning.gamma_head.weight"),
                ],
                &[
                    &format!("blk.{p}.loop_gamma.bias"),
                    &format!("model.layers.{p}.loop_conditioning.gamma_head.bias"),
                ],
                n_embd,
                n_cond,
            )?;
            let beta = load_linear_with_bias(
                weights,
                &[
                    &format!("blk.{p}.loop_beta.weight"),
                    &format!("model.layers.{p}.loop_conditioning.beta_head.weight"),
                ],
                &[
                    &format!("blk.{p}.loop_beta.bias"),
                    &format!("model.layers.{p}.loop_conditioning.beta_head.bias"),
                ],
                n_embd,
                n_cond,
            )?;
            let gate = load_linear_with_bias(
                weights,
                &[
                    &format!("blk.{p}.loop_gate.weight"),
                    &format!("model.layers.{p}.loop_conditioning.gate_head.weight"),
                ],
                &[
                    &format!("blk.{p}.loop_gate.bias"),
                    &format!("model.layers.{p}.loop_conditioning.gate_head.bias"),
                ],
                n_embd,
                n_cond,
            )?;
            let (adapter_gate, adapter_up, adapter_down) = if adapter_rank > 0 {
                (
                    Some(load_linear_with_bias(
                        weights,
                        &[
                            &format!("blk.{p}.loop_adapter_gate.weight"),
                            &format!("model.layers.{p}.loop_conditioning.adapter_gate.weight"),
                        ],
                        &[
                            &format!("blk.{p}.loop_adapter_gate.bias"),
                            &format!("model.layers.{p}.loop_conditioning.adapter_gate.bias"),
                        ],
                        adapter_rank,
                        n_cond,
                    )?),
                    Some(load_cached_matrix(
                        weights,
                        &[
                            &format!("blk.{p}.loop_adapter_up.weight"),
                            &format!("model.layers.{p}.loop_conditioning.up_proj.weight"),
                        ],
                        n_embd,
                        adapter_rank,
                    )?),
                    Some(load_cached_matrix(
                        weights,
                        &[
                            &format!("blk.{p}.loop_adapter_down.weight"),
                            &format!("model.layers.{p}.loop_conditioning.down_proj.weight"),
                        ],
                        adapter_rank,
                        n_embd,
                    )?),
                )
            } else {
                (None, None, None)
            };
            Some(LayerLoopCondWeights {
                gamma,
                beta,
                gate,
                adapter_gate,
                adapter_up,
                adapter_down,
            })
        } else {
            None
        };

        let mixer = match recipe.sublayer_kind(p)? {
            Dory2SubLayerKind::Relu2Mlp => {
                let up = load_cached_matrix(
                    weights,
                    &[
                        &format!("blk.{p}.ffn_up.weight"),
                        &format!("model.layers.{p}.mixer.up_proj.weight"),
                    ],
                    n_ff,
                    n_embd,
                )?;
                let down = load_cached_matrix(
                    weights,
                    &[
                        &format!("blk.{p}.ffn_down.weight"),
                        &format!("model.layers.{p}.mixer.down_proj.weight"),
                    ],
                    n_embd,
                    n_ff,
                )?;
                Dory2MixerWeights::Mlp(Box::new(Relu2MlpWeights { up, down }))
            }
            Dory2SubLayerKind::FullAttention => {
                let wq = load_cached_matrix(
                    weights,
                    &[
                        &format!("blk.{p}.attn_q.weight"),
                        &format!("model.layers.{p}.mixer.q_proj.weight"),
                    ],
                    q_dim,
                    n_embd,
                )?;
                let wk = load_cached_matrix(
                    weights,
                    &[
                        &format!("blk.{p}.attn_k.weight"),
                        &format!("model.layers.{p}.mixer.k_proj.weight"),
                    ],
                    kv_dim,
                    n_embd,
                )?;
                let wv = load_cached_matrix(
                    weights,
                    &[
                        &format!("blk.{p}.attn_v.weight"),
                        &format!("model.layers.{p}.mixer.v_proj.weight"),
                    ],
                    kv_dim,
                    n_embd,
                )?;
                let wo = load_cached_matrix(
                    weights,
                    &[
                        &format!("blk.{p}.attn_output.weight"),
                        &format!("model.layers.{p}.mixer.o_proj.weight"),
                    ],
                    n_embd,
                    q_dim,
                )?;
                let q_norm = load_1d_opt_cached(
                    weights,
                    &[
                        &format!("blk.{p}.attn_q_norm.weight"),
                        &format!("model.layers.{p}.mixer.q_norm.weight"),
                    ],
                    head_dim,
                )?;
                let k_norm = load_1d_opt_cached(
                    weights,
                    &[
                        &format!("blk.{p}.attn_k_norm.weight"),
                        &format!("model.layers.{p}.mixer.k_norm.weight"),
                    ],
                    head_dim,
                )?;
                Dory2MixerWeights::Gqa(Box::new(GqaLayerWeights {
                    wq,
                    wk,
                    wv,
                    wo,
                    q_norm,
                    k_norm,
                }))
            }
            Dory2SubLayerKind::GatedDeltaProduct => {
                let wq = load_cached_matrix(
                    weights,
                    &[
                        &format!("blk.{p}.attn_q.weight"),
                        &format!("model.layers.{p}.mixer.q_proj.weight"),
                    ],
                    kd,
                    n_embd,
                )?;
                let wk = load_cached_matrix(
                    weights,
                    &[
                        &format!("blk.{p}.attn_k.weight"),
                        &format!("model.layers.{p}.mixer.k_proj.weight"),
                    ],
                    m_hh * kd,
                    n_embd,
                )?;
                let wv = load_cached_matrix(
                    weights,
                    &[
                        &format!("blk.{p}.attn_v.weight"),
                        &format!("model.layers.{p}.mixer.v_proj.weight"),
                    ],
                    m_hh * vd,
                    n_embd,
                )?;
                let wgate = load_cached_matrix(
                    weights,
                    &[
                        &format!("blk.{p}.attn_gate.weight"),
                        &format!("model.layers.{p}.mixer.z_proj.weight"),
                    ],
                    vd,
                    n_embd,
                )?;
                let ssm_alpha = load_cached_matrix(
                    weights,
                    &[
                        &format!("blk.{p}.ssm_alpha.weight"),
                        &format!("model.layers.{p}.mixer.a_proj.weight"),
                    ],
                    hv,
                    n_embd,
                )?;
                let ssm_beta = load_cached_matrix(
                    weights,
                    &[
                        &format!("blk.{p}.ssm_beta.weight"),
                        &format!("model.layers.{p}.mixer.b_proj.weight"),
                    ],
                    m_hh * hv,
                    n_embd,
                )?;
                let ssm_a_view = require_tensor_any(
                    weights,
                    &[
                        &format!("blk.{p}.ssm_a"),
                        &format!("blk.{p}.ssm_a.weight"),
                        &format!("model.layers.{p}.mixer.A_log"),
                    ],
                )?;
                let ssm_a_raw = AlignedF32Vec::decode_view_cached(&ssm_a_view, hv)?;
                let ssm_a = if ssm_a_view.name().ends_with(".A_log") {
                    let negated: Vec<f32> =
                        ssm_a_raw.as_slice().iter().map(|&v| -v.exp()).collect();
                    AlignedF32Vec::from_slice(&negated)
                } else {
                    ssm_a_raw
                };
                let ssm_dt_bias = load_1d_cached(
                    weights,
                    &[
                        &format!("blk.{p}.ssm_dt.bias"),
                        &format!("model.layers.{p}.mixer.dt_bias"),
                        &format!("model.layers.{p}.mixer.dt_bias.bias"),
                    ],
                    hv,
                )?;
                let conv_view = require_tensor_any(
                    weights,
                    &[
                        &format!("blk.{p}.ssm_conv1d.weight"),
                        &format!("model.layers.{p}.mixer.conv1d.weight"),
                    ],
                )?;
                let ssm_conv1d = load_conv1d_weights(&conv_view, d_conv, conv_dim)?;
                let ssm_norm = load_1d_cached(
                    weights,
                    &[
                        &format!("blk.{p}.ssm_norm.weight"),
                        &format!("model.layers.{p}.mixer.norm.weight"),
                    ],
                    vd,
                )?;
                let ssm_out = load_cached_matrix(
                    weights,
                    &[
                        &format!("blk.{p}.ssm_out.weight"),
                        &format!("model.layers.{p}.mixer.out_proj.weight"),
                    ],
                    n_embd,
                    vd,
                )?;
                Dory2MixerWeights::Gdp(Box::new(GdpLayerWeights {
                    wq,
                    wk,
                    wv,
                    wgate,
                    ssm_alpha,
                    ssm_beta,
                    ssm_a,
                    ssm_dt_bias,
                    ssm_conv1d,
                    ssm_norm,
                    ssm_out,
                }))
            }
        };

        layers.push(Dory2LayerCache {
            attn_norm,
            loop_cond,
            mixer,
        });
    }

    let head_dim = recipe.head_dim as usize;
    let half_head = head_dim / 2;
    let mut rope_inv_freq = Vec::with_capacity(half_head);
    #[expect(clippy::cast_precision_loss, reason = "head_dim fits cleanly in f32")]
    let head_dim_f = head_dim as f32;
    for i in 0..half_head {
        #[expect(
            clippy::cast_precision_loss,
            reason = "i < head_dim fits cleanly in f32"
        )]
        let exp = (2 * i) as f32 / head_dim_f;
        rope_inv_freq.push(1.0_f32 / recipe.rope_theta.powf(exp));
    }

    Ok(Dory2ModelCache {
        token_embd_name,
        token_embd_nvfp4_scale,
        output_norm,
        lm_head,
        cond_up,
        cond_down,
        entry_norm,
        entry_gamma,
        entry_beta,
        exit_gate,
        input_mix,
        state_update,
        state_alpha,
        layers,
        rope_inv_freq,
        cond_cache: Arc::new(Mutex::new(Vec::new())),
    })
}

// ============================================================================
// Forward pass execution
// ============================================================================

#[derive(Default)]
struct ProjScratch {
    batch_act: DoryBatchAct,
    #[cfg(feature = "with-kernels")]
    prequant: PreQuantizedInput,
}

#[derive(Default)]
struct Dory2Scratch {
    proj: ProjScratch,
    normed_in: Vec<f32>,
    sub_out: Vec<f32>,
    ad_buf: Vec<f32>,
    ad_out: Vec<f32>,
    // GDP mixer scratch
    q_proj: Vec<f32>,
    k_proj: Vec<f32>,
    v_proj: Vec<f32>,
    z_proj: Vec<f32>,
    a_proj: Vec<f32>,
    b_proj: Vec<f32>,
    mixed_t: Vec<f32>,
    conv_t: Vec<f32>,
    out_raw: Vec<f32>,
    gdp_normed: Vec<f32>,
    // GQA mixer scratch
    gqa_q: Vec<f32>,
    gqa_k: Vec<f32>,
    gqa_v: Vec<f32>,
    gqa_q_normed: Vec<f32>,
    gqa_k_normed: Vec<f32>,
    attn_heads_out: Vec<f32>,
    scores_scratch: Vec<f32>,
    // MLP scratch
    mlp_up: Vec<f32>,
    // Loop / output scratch
    input_h: Vec<f32>,
    state: Vec<f32>,
    loop_input: Vec<f32>,
    loop_cur: Vec<f32>,
    entry_normed: Vec<f32>,
    update_logits: Vec<f32>,
    last_normed: Vec<f32>,
    #[cfg(all(feature = "with-kernels", not(miri)))]
    q8k_buf: Vec<jero_kernels_rvv::quant_q8::BlockQ8K>,
    #[cfg(all(feature = "with-kernels", not(miri)))]
    q8_0_buf: Vec<jero_kernels_rvv::quant_q8::BlockQ8_0>,
}

fn ensure_len(buf: &mut Vec<f32>, need: usize) {
    if buf.len() < need {
        buf.resize(need, 0.0_f32);
    }
}

#[cfg(all(feature = "with-kernels", not(miri)))]
fn project_siblings_m1_dory2(
    inp: &[f32],
    pairs: &mut [(&mut [f32], &DoryCachedWeight)],
    q8k_buf: &mut Vec<jero_kernels_rvv::quant_q8::BlockQ8K>,
    q8_0_buf: &mut Vec<jero_kernels_rvv::quant_q8::BlockQ8_0>,
) -> Result<(), K3Error> {
    let k = inp.len();
    let mut q8k_indices = [0_usize; 8];
    let mut q8k_len = 0_usize;
    let mut q8_0_indices = [0_usize; 8];
    let mut q8_0_len = 0_usize;
    let mut handled = [false; 8];

    if pairs.len() <= 8 {
        for (i, (_, w)) in pairs.iter().enumerate() {
            if w.is_raw_iq() {
                let q = w.quant();
                if matches!(q, QuantType::Q4_K_M | QuantType::Q5_K | QuantType::Q6_K)
                    && k % 256 == 0
                {
                    q8k_indices[q8k_len] = i;
                    q8k_len += 1;
                    handled[i] = true;
                } else if q == QuantType::Q8_0 && k % 32 == 0 {
                    q8_0_indices[q8_0_len] = i;
                    q8_0_len += 1;
                    handled[i] = true;
                }
            }
        }
    }

    if q8k_len >= 2 {
        let n_blk = k / 256;
        if q8k_buf.len() < n_blk {
            q8k_buf.resize(n_blk, jero_kernels_rvv::quant_q8::BlockQ8K::ZERO);
        }
        quantize_row_q8_k(inp, &mut q8k_buf[..n_blk])?;
        let mut start = 0_usize;
        while start < q8k_len {
            let chunk_end = (start + 4).min(q8k_len);
            let mut specs: Vec<(&mut [f32], &[u8], usize, QuantType)> =
                Vec::with_capacity(chunk_end - start);
            // SAFETY: Indices in `q8k_indices[start..chunk_end]` are distinct and `< pairs.len()`.
            for &idx in &q8k_indices[start..chunk_end] {
                let (out_ptr, out_len, w_ptr) = {
                    let (out, w) = &mut pairs[idx];
                    (
                        out.as_mut_ptr(),
                        out.len(),
                        core::ptr::from_ref::<DoryCachedWeight>(*w),
                    )
                };
                // SAFETY: Distinct indices guarantee non-aliasing mutable `out` slices; `w` is immutable.
                let (out_slice, w_ref) =
                    unsafe { (core::slice::from_raw_parts_mut(out_ptr, out_len), &*w_ptr) };
                let raw_mat = w_ref.as_raw_matrix();
                specs.push((out_slice, raw_mat.raw, raw_mat.total_rows, raw_mat.quant));
            }
            gemv_prequant_group_q8k(&mut specs, &q8k_buf[..n_blk])?;
            start = chunk_end;
        }
    } else if q8k_len == 1 {
        handled[q8k_indices[0]] = false;
    }

    if q8_0_len >= 2 {
        let n_blk = k / 32;
        if q8_0_buf.len() < n_blk {
            q8_0_buf.resize(n_blk, jero_kernels_rvv::quant_q8::BlockQ8_0::ZERO);
        }
        quantize_row_q8_0(inp, &mut q8_0_buf[..n_blk])?;
        let mut start = 0_usize;
        while start < q8_0_len {
            let chunk_end = (start + 4).min(q8_0_len);
            let mut specs: Vec<(&mut [f32], &[u8], usize)> = Vec::with_capacity(chunk_end - start);
            for &idx in &q8_0_indices[start..chunk_end] {
                let (out_ptr, out_len, w_ptr) = {
                    let (out, w) = &mut pairs[idx];
                    (
                        out.as_mut_ptr(),
                        out.len(),
                        core::ptr::from_ref::<DoryCachedWeight>(*w),
                    )
                };
                // SAFETY: Distinct indices guarantee non-aliasing mutable `out` slices; `w` is immutable.
                let (out_slice, w_ref) =
                    unsafe { (core::slice::from_raw_parts_mut(out_ptr, out_len), &*w_ptr) };
                let raw_mat = w_ref.as_raw_matrix();
                specs.push((out_slice, raw_mat.raw, raw_mat.total_rows));
            }
            gemv_prequant_group_q8_0(&mut specs, QuantType::Q8_0, &q8_0_buf[..n_blk])?;
            start = chunk_end;
        }
    } else if q8_0_len == 1 {
        handled[q8_0_indices[0]] = false;
    }

    for (i, (out, w)) in pairs.iter_mut().enumerate() {
        if i >= 8 || !handled[i] {
            w.project_f32(out, inp)?;
        }
    }
    Ok(())
}

fn apply_neox_rope_cached(
    q: &mut [f32],
    k: &mut [f32],
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    pos: usize,
    inv_freq: &[f32],
) {
    let half = head_dim / 2;
    if half == 0 {
        return;
    }
    #[expect(clippy::cast_precision_loss, reason = "position fits in f32")]
    let pos_f = pos as f32;
    let mut cos_stack = [0.0_f32; 128];
    let mut sin_stack = [0.0_f32; 128];
    let mut cos_heap = Vec::new();
    let mut sin_heap = Vec::new();
    let (cos_buf, sin_buf) = if half <= cos_stack.len() {
        (&mut cos_stack[..half], &mut sin_stack[..half])
    } else {
        cos_heap.resize(half, 0.0_f32);
        sin_heap.resize(half, 0.0_f32);
        (&mut cos_heap[..half], &mut sin_heap[..half])
    };
    for i in 0..half {
        let (s, c) = (pos_f * inv_freq[i]).sin_cos();
        sin_buf[i] = s;
        cos_buf[i] = c;
    }
    for h in 0..num_heads {
        let head = &mut q[h * head_dim..(h + 1) * head_dim];
        for i in 0..half {
            let x0 = head[i];
            let x1 = head[i + half];
            head[i] = x0 * cos_buf[i] - x1 * sin_buf[i];
            head[i + half] = x0 * sin_buf[i] + x1 * cos_buf[i];
        }
    }
    for h in 0..num_kv_heads {
        let head = &mut k[h * head_dim..(h + 1) * head_dim];
        for i in 0..half {
            let x0 = head[i];
            let x1 = head[i + half];
            head[i] = x0 * cos_buf[i] - x1 * sin_buf[i];
            head[i + half] = x0 * sin_buf[i] + x1 * cos_buf[i];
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

fn eval_linear_with_bias(
    layer: &LinearWithBias,
    inp: &[f32],
    m: usize,
    proj: &mut ProjScratch,
) -> Result<Vec<f32>, K3Error> {
    let out_dim = layer.weight.rows();
    let mut out = vec![0.0_f32; m * out_dim];
    eval_linear_with_bias_into(layer, &mut out, inp, m, proj)?;
    Ok(out)
}

fn eval_linear_with_bias_into(
    layer: &LinearWithBias,
    out: &mut [f32],
    inp: &[f32],
    m: usize,
    proj: &mut ProjScratch,
) -> Result<(), K3Error> {
    let out_dim = layer.weight.rows();
    project_cached(&layer.weight, out, inp, m, proj, false)?;
    let bias = layer.bias.as_slice();
    for t in 0..m {
        let row = &mut out[t * out_dim..(t + 1) * out_dim];
        for (dst, &b) in row.iter_mut().zip(bias) {
            *dst += b;
        }
    }
    Ok(())
}

fn get_or_build_loop_conds(
    recipe: &Dory2Recipe,
    cache: &Dory2ModelCache,
    proj: &mut ProjScratch,
) -> Result<Arc<PrecomputedLoopCond>, K3Error> {
    let key = (recipe.n_loops, recipe.loop_cond_max_loops);
    {
        let guard = cache
            .cond_cache
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some((_, found)) = guard.iter().find(|(k, _)| *k == key) {
            return Ok(Arc::clone(found));
        }
    }

    let n_cond = recipe.loop_cond_hidden_size as usize;
    let clamped_loops = recipe.n_loops.min(recipe.loop_cond_max_loops);
    #[expect(clippy::cast_precision_loss, reason = "loop counts are bounded <= 4")]
    let budget = (clamped_loops as f32) / (recipe.loop_cond_max_loops as f32);
    let budget_emb = sinusoidal_loop_embedding(budget, n_cond)?;

    let mut steps = Vec::with_capacity(recipe.n_loops as usize);
    let mut raw = vec![0.0_f32; 2 * n_cond];
    for k in 0..recipe.n_loops {
        #[expect(clippy::cast_precision_loss, reason = "loop counts are bounded <= 4")]
        let progress = ((k + 1) as f32) / (recipe.n_loops as f32);
        let prog_emb = sinusoidal_loop_embedding(progress, n_cond)?;
        raw[..n_cond].copy_from_slice(&prog_emb);
        raw[n_cond..].copy_from_slice(&budget_emb);
        let mut h = eval_linear_with_bias(&cache.cond_up, &raw, 1, proj)?;
        for v in &mut h {
            *v = silu_f32(*v);
        }
        let c_k = eval_linear_with_bias(&cache.cond_down, &h, 1, proj)?;

        let (entry_one_plus_gamma, entry_beta, entry_mix) = if k > 0 {
            let mut eg = eval_linear_with_bias(&cache.entry_gamma, &c_k, 1, proj)?;
            for v in &mut eg {
                *v += 1.0_f32;
            }
            let eb = eval_linear_with_bias(&cache.entry_beta, &c_k, 1, proj)?;
            let em = match cache.input_mix {
                Some(ref mix_lin) => Some(eval_linear_with_bias(mix_lin, &c_k, 1, proj)?),
                None => None,
            };
            (eg, eb, em)
        } else {
            (Vec::new(), Vec::new(), None)
        };
        let exit_gate = eval_linear_with_bias(&cache.exit_gate, &c_k, 1, proj)?;

        let mut layers = Vec::with_capacity(cache.layers.len());
        for layer in &cache.layers {
            if let Some(ref lc) = layer.loop_cond {
                let mut one_plus_gamma = eval_linear_with_bias(&lc.gamma, &c_k, 1, proj)?;
                for v in &mut one_plus_gamma {
                    *v += 1.0_f32;
                }
                let beta = eval_linear_with_bias(&lc.beta, &c_k, 1, proj)?;
                let mut one_plus_gate = eval_linear_with_bias(&lc.gate, &c_k, 1, proj)?;
                for g in &mut one_plus_gate {
                    *g += 1.0_f32;
                }
                let adapter_gate = match lc.adapter_gate {
                    Some(ref lin) => Some(eval_linear_with_bias(lin, &c_k, 1, proj)?),
                    None => None,
                };
                layers.push(Some(PrecomputedLayerCond {
                    one_plus_gamma,
                    beta,
                    one_plus_gate,
                    adapter_gate,
                }));
            } else {
                layers.push(None);
            }
        }

        steps.push(PrecomputedLoopStep {
            entry_one_plus_gamma,
            entry_beta,
            entry_mix,
            exit_gate,
            layers,
        });
    }

    let built = Arc::new(PrecomputedLoopCond { steps });
    let mut guard = cache
        .cond_cache
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    if !guard.iter().any(|(k, _)| *k == key) {
        guard.push((key, Arc::clone(&built)));
    }
    Ok(built)
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "runs rectangular multi-Householder GDP over [m_tok, n_embd] updating per-virtual-layer state"
)]
fn run_gdp_mixer(
    recipe: &Dory2Recipe,
    gdp: &GdpLayerWeights,
    cur: &[f32],
    m_tok: usize,
    conv_hist: &mut [f32],
    ssm_state: &mut [f32],
    out_buf: &mut [f32],
    scratch: &mut Dory2Scratch,
) -> Result<(), K3Error> {
    let hv = recipe.ssm_dt_rank as usize;
    let hk = recipe.ssm_n_group as usize;
    let sk = recipe.ssm_d_state as usize;
    let vd = recipe.ssm_d_inner as usize;
    let sv = vd / hv;
    let kd = hk * sk;
    let m_hh = recipe.ssm_n_householder as usize;
    let d_conv = recipe.ssm_conv_kernel as usize;
    let hist_len = d_conv - 1;
    let cd = m_hh * vd + (m_hh + 1) * kd;
    let head_repeat = hv / hk;
    #[expect(clippy::cast_precision_loss, reason = "sk fits cleanly in f32")]
    let q_scale = 1.0_f32 / (sk as f32).sqrt();

    ensure_len(&mut scratch.q_proj, m_tok * kd);
    ensure_len(&mut scratch.k_proj, m_tok * m_hh * kd);
    ensure_len(&mut scratch.v_proj, m_tok * m_hh * vd);
    ensure_len(&mut scratch.z_proj, m_tok * vd);
    ensure_len(&mut scratch.a_proj, m_tok * hv);
    ensure_len(&mut scratch.b_proj, m_tok * m_hh * hv);
    ensure_len(&mut scratch.mixed_t, cd);
    ensure_len(&mut scratch.conv_t, cd);
    ensure_len(&mut scratch.out_raw, m_tok * vd);
    ensure_len(&mut scratch.gdp_normed, m_tok * vd);

    let q_proj = &mut scratch.q_proj[..m_tok * kd];
    let k_proj = &mut scratch.k_proj[..m_tok * m_hh * kd];
    let v_proj = &mut scratch.v_proj[..m_tok * m_hh * vd];
    let z_proj = &mut scratch.z_proj[..m_tok * vd];
    let a_proj = &mut scratch.a_proj[..m_tok * hv];
    let b_proj = &mut scratch.b_proj[..m_tok * m_hh * hv];

    #[cfg(all(feature = "with-kernels", not(miri)))]
    if m_tok == 1 {
        project_siblings_m1_dory2(
            cur,
            &mut [
                (q_proj, &gdp.wq),
                (k_proj, &gdp.wk),
                (v_proj, &gdp.wv),
                (z_proj, &gdp.wgate),
                (a_proj, &gdp.ssm_alpha),
                (b_proj, &gdp.ssm_beta),
            ],
            &mut scratch.q8k_buf,
            &mut scratch.q8_0_buf,
        )?;
    } else {
        project_cached(&gdp.wq, q_proj, cur, m_tok, &mut scratch.proj, false)?;
        project_cached(&gdp.wk, k_proj, cur, m_tok, &mut scratch.proj, true)?;
        project_cached(&gdp.wv, v_proj, cur, m_tok, &mut scratch.proj, true)?;
        project_cached(&gdp.wgate, z_proj, cur, m_tok, &mut scratch.proj, true)?;
        project_cached(&gdp.ssm_alpha, a_proj, cur, m_tok, &mut scratch.proj, true)?;
        project_cached(&gdp.ssm_beta, b_proj, cur, m_tok, &mut scratch.proj, true)?;
    }
    #[cfg(any(not(feature = "with-kernels"), miri))]
    {
        project_cached(&gdp.wq, q_proj, cur, m_tok, &mut scratch.proj, false)?;
        project_cached(&gdp.wk, k_proj, cur, m_tok, &mut scratch.proj, true)?;
        project_cached(&gdp.wv, v_proj, cur, m_tok, &mut scratch.proj, true)?;
        project_cached(&gdp.wgate, z_proj, cur, m_tok, &mut scratch.proj, true)?;
        project_cached(&gdp.ssm_alpha, a_proj, cur, m_tok, &mut scratch.proj, true)?;
        project_cached(&gdp.ssm_beta, b_proj, cur, m_tok, &mut scratch.proj, true)?;
    }

    let mixed_t = &mut scratch.mixed_t[..cd];
    let conv_t = &mut scratch.conv_t[..cd];
    let out_raw = &mut scratch.out_raw[..m_tok * vd];
    let ssm_a = gdp.ssm_a.as_slice();
    let ssm_dt_bias = gdp.ssm_dt_bias.as_slice();

    for t in 0..m_tok {
        let v_src = &v_proj[t * m_hh * vd..(t + 1) * m_hh * vd];
        let k_src = &k_proj[t * m_hh * kd..(t + 1) * m_hh * kd];
        let q_src = &q_proj[t * kd..(t + 1) * kd];
        mixed_t[..m_hh * vd].copy_from_slice(v_src);
        mixed_t[m_hh * vd..m_hh * vd + m_hh * kd].copy_from_slice(k_src);
        mixed_t[m_hh * (vd + kd)..].copy_from_slice(q_src);

        for ch in 0..cd {
            let w_base = ch * d_conv;
            let mut acc = 0.0_f32;
            for lag in 0..hist_len {
                acc += conv_hist[lag * cd + ch] * gdp.ssm_conv1d[w_base + lag];
            }
            acc += mixed_t[ch] * gdp.ssm_conv1d[w_base + hist_len];
            conv_t[ch] = silu_f32(acc);
        }
        if hist_len > 1 {
            conv_hist.copy_within(cd..hist_len * cd, 0);
        }
        conv_hist[(hist_len - 1) * cd..hist_len * cd].copy_from_slice(mixed_t);

        let (v_conv, key_query_conv) = conv_t.split_at_mut(m_hh * vd);
        let (k_conv, q_conv) = key_query_conv.split_at_mut(m_hh * kd);
        for step in 0..m_hh {
            for h_k in 0..hk {
                let off = step * kd + h_k * sk;
                l2_normalize_in_place(&mut k_conv[off..off + sk], DORY2_L2_EPS);
            }
        }
        for h_k in 0..hk {
            let off = h_k * sk;
            l2_normalize_in_place(&mut q_conv[off..off + sk], DORY2_L2_EPS);
        }

        let a_row = &a_proj[t * hv..(t + 1) * hv];
        let b_row = &b_proj[t * m_hh * hv..(t + 1) * m_hh * hv];
        let tok_out = &mut out_raw[t * vd..(t + 1) * vd];

        let update_head = |h_v: usize, state_h: &mut [f32], dst_h: &mut [f32]| {
            let h_k = h_v / head_repeat;
            let g0 = softplus_f32(a_row[h_v] + ssm_dt_bias[h_v]) * ssm_a[h_v];
            let decay0 = g0.exp();
            let mut kv_stack = [0.0_f32; 64];
            let mut kv_heap = Vec::new();
            let kv_mem = if sv <= kv_stack.len() {
                &mut kv_stack[..sv]
            } else {
                kv_heap.resize(sv, 0.0_f32);
                &mut kv_heap[..]
            };

            for step in 0..m_hh {
                if step == 0 {
                    for s in state_h.iter_mut() {
                        *s *= decay0;
                    }
                }
                let k_slice = &k_conv[step * kd + h_k * sk..step * kd + (h_k + 1) * sk];
                let v_slice = &v_conv[step * vd + h_v * sv..step * vd + (h_v + 1) * sv];
                let beta = sigmoid_f32(b_row[step * hv + h_v]);

                kv_mem.fill(0.0);
                for (ki, &kv) in k_slice.iter().enumerate() {
                    let row = &state_h[ki * sv..(ki + 1) * sv];
                    for (acc, &s_val) in kv_mem.iter_mut().zip(row) {
                        *acc += s_val * kv;
                    }
                }
                for (ki, &kv) in k_slice.iter().enumerate() {
                    let row = &mut state_h[ki * sv..(ki + 1) * sv];
                    for vi in 0..sv {
                        let delta = (v_slice[vi] - kv_mem[vi]) * beta;
                        row[vi] += kv * delta;
                    }
                }
            }

            let q_slice = &q_conv[h_k * sk..(h_k + 1) * sk];
            dst_h.fill(0.0);
            for (ki, &qv) in q_slice.iter().enumerate() {
                let q_s = qv * q_scale;
                let row = &state_h[ki * sv..(ki + 1) * sv];
                for (dst, &s_val) in dst_h.iter_mut().zip(row) {
                    *dst += s_val * q_s;
                }
            }
        };

        #[cfg(not(miri))]
        if hv >= 8 && rayon::current_num_threads() > 1 {
            use rayon::prelude::*;
            ssm_state
                .par_chunks_mut(sk * sv)
                .zip(tok_out.par_chunks_mut(sv))
                .enumerate()
                .for_each(|(h_v, (state_h, dst_h))| update_head(h_v, state_h, dst_h));
        } else {
            for (h_v, (state_h, dst_h)) in ssm_state
                .chunks_exact_mut(sk * sv)
                .zip(tok_out.chunks_exact_mut(sv))
                .enumerate()
            {
                update_head(h_v, state_h, dst_h);
            }
        }
        #[cfg(miri)]
        for (h_v, (state_h, dst_h)) in ssm_state
            .chunks_exact_mut(sk * sv)
            .zip(tok_out.chunks_exact_mut(sv))
            .enumerate()
        {
            update_head(h_v, state_h, dst_h);
        }
    }

    for (o, &z) in out_raw.iter_mut().zip(&*z_proj) {
        *o *= silu_f32(z);
    }
    let normed = &mut scratch.gdp_normed[..m_tok * vd];
    grouped_rmsnorm_rows(
        normed,
        out_raw,
        gdp.ssm_norm.as_slice(),
        m_tok,
        hk,
        vd / hk,
        recipe.rms_norm_eps,
    );
    project_cached(
        &gdp.ssm_out,
        out_buf,
        normed,
        m_tok,
        &mut scratch.proj,
        false,
    )
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "runs causal GQA attention with optional QK-norm and NeoX RoPE against a shared or per-loop KV slot"
)]
fn run_gqa_mixer(
    recipe: &Dory2Recipe,
    gqa: &GqaLayerWeights,
    rope_inv_freq: &[f32],
    cur: &[f32],
    m_tok: usize,
    start_pos: usize,
    kv_slot: usize,
    kv_view: &mut KvCacheView<'_>,
    out_buf: &mut [f32],
    scratch: &mut Dory2Scratch,
) -> Result<(), K3Error> {
    let num_heads = recipe.num_heads as usize;
    let num_kv_heads = recipe.num_kv_heads as usize;
    let head_dim = recipe.head_dim as usize;
    let q_dim = num_heads * head_dim;
    let kv_dim = num_kv_heads * head_dim;

    ensure_len(&mut scratch.gqa_q, m_tok * q_dim);
    ensure_len(&mut scratch.gqa_k, m_tok * kv_dim);
    ensure_len(&mut scratch.gqa_v, m_tok * kv_dim);
    ensure_len(&mut scratch.attn_heads_out, m_tok * q_dim);

    let q_raw = &mut scratch.gqa_q[..m_tok * q_dim];
    let k_raw = &mut scratch.gqa_k[..m_tok * kv_dim];
    let v_raw = &mut scratch.gqa_v[..m_tok * kv_dim];

    #[cfg(all(feature = "with-kernels", not(miri)))]
    if m_tok == 1 {
        project_siblings_m1_dory2(
            cur,
            &mut [(q_raw, &gqa.wq), (k_raw, &gqa.wk), (v_raw, &gqa.wv)],
            &mut scratch.q8k_buf,
            &mut scratch.q8_0_buf,
        )?;
    } else {
        project_cached(&gqa.wq, q_raw, cur, m_tok, &mut scratch.proj, false)?;
        project_cached(&gqa.wk, k_raw, cur, m_tok, &mut scratch.proj, true)?;
        project_cached(&gqa.wv, v_raw, cur, m_tok, &mut scratch.proj, true)?;
    }
    #[cfg(any(not(feature = "with-kernels"), miri))]
    {
        project_cached(&gqa.wq, q_raw, cur, m_tok, &mut scratch.proj, false)?;
        project_cached(&gqa.wk, k_raw, cur, m_tok, &mut scratch.proj, true)?;
        project_cached(&gqa.wv, v_raw, cur, m_tok, &mut scratch.proj, true)?;
    }

    let q_buf = if let Some(ref qn) = gqa.q_norm {
        ensure_len(&mut scratch.gqa_q_normed, q_raw.len());
        let qn_buf = &mut scratch.gqa_q_normed[..q_raw.len()];
        rmsnorm_rows(
            qn_buf,
            q_raw,
            qn.as_slice(),
            m_tok * num_heads,
            head_dim,
            recipe.rms_norm_eps,
        );
        qn_buf
    } else {
        q_raw
    };
    let k_buf = if let Some(ref kn) = gqa.k_norm {
        ensure_len(&mut scratch.gqa_k_normed, k_raw.len());
        let kn_buf = &mut scratch.gqa_k_normed[..k_raw.len()];
        rmsnorm_rows(
            kn_buf,
            k_raw,
            kn.as_slice(),
            m_tok * num_kv_heads,
            head_dim,
            recipe.rms_norm_eps,
        );
        kn_buf
    } else {
        k_raw
    };

    for t in 0..m_tok {
        apply_neox_rope_cached(
            &mut q_buf[t * q_dim..(t + 1) * q_dim],
            &mut k_buf[t * kv_dim..(t + 1) * kv_dim],
            num_heads,
            num_kv_heads,
            head_dim,
            start_pos + t,
            rope_inv_freq,
        );
    }

    {
        let (k_plane_mut, v_plane_mut) = kv_view.layer_kv_mut(kv_slot)?;
        for t in 0..m_tok {
            let dst_off = (start_pos + t) * kv_dim;
            let src_off = t * kv_dim;
            k_plane_mut[dst_off..dst_off + kv_dim]
                .copy_from_slice(&k_buf[src_off..src_off + kv_dim]);
            v_plane_mut[dst_off..dst_off + kv_dim]
                .copy_from_slice(&v_raw[src_off..src_off + kv_dim]);
        }
    }

    #[expect(clippy::cast_precision_loss, reason = "head_dim fits cleanly in f32")]
    let attn_scale = 1.0_f32 / (head_dim as f32).sqrt();
    let end_pos = start_pos + m_tok;
    let (k_plane, v_plane) = kv_view.layer_kv(kv_slot)?;
    let attn_heads_out = &mut scratch.attn_heads_out[..m_tok * q_dim];

    #[cfg(feature = "with-kernels")]
    {
        let prefix_len = end_pos * kv_dim;
        let mask_cfg = AttentionMaskConfig::causal(start_pos, attn_scale);
        ensure_len(&mut scratch.scores_scratch, num_heads * end_pos);
        let scores_scratch = &mut scratch.scores_scratch[..num_heads * end_pos];
        gqa_causal_attention_prefill_f32(
            attn_heads_out,
            q_buf,
            &k_plane[..prefix_len],
            &v_plane[..prefix_len],
            m_tok,
            num_heads,
            num_kv_heads,
            head_dim,
            end_pos,
            mask_cfg,
            scores_scratch,
        )?;
    }
    #[cfg(not(feature = "with-kernels"))]
    {
        let kv_group = num_heads / num_kv_heads;
        ensure_len(&mut scratch.scores_scratch, end_pos);
        let scores = &mut scratch.scores_scratch[..end_pos];
        for t in 0..m_tok {
            let cur_pos = start_pos + t;
            let q_row = &q_buf[t * q_dim..(t + 1) * q_dim];
            let out_row = &mut attn_heads_out[t * q_dim..(t + 1) * q_dim];
            for h in 0..num_heads {
                let h_kv = h / kv_group;
                let q_h = &q_row[h * head_dim..(h + 1) * head_dim];
                let mut max_s = f32::NEG_INFINITY;
                for (p, s_slot) in scores[..=cur_pos].iter_mut().enumerate() {
                    let k_p =
                        &k_plane[p * kv_dim + h_kv * head_dim..p * kv_dim + (h_kv + 1) * head_dim];
                    let dot: f32 =
                        q_h.iter().zip(k_p).map(|(&a, &b)| a * b).sum::<f32>() * attn_scale;
                    *s_slot = dot;
                    max_s = max_s.max(dot);
                }
                let mut sum_e = 0.0_f32;
                for s_slot in &mut scores[..=cur_pos] {
                    *s_slot = (*s_slot - max_s).exp();
                    sum_e += *s_slot;
                }
                let inv_sum = if sum_e > 0.0 {
                    1.0_f32 / sum_e
                } else {
                    0.0_f32
                };
                let dst_h = &mut out_row[h * head_dim..(h + 1) * head_dim];
                dst_h.fill(0.0);
                for (p, &prob_raw) in scores[..=cur_pos].iter().enumerate() {
                    let attn_weight = prob_raw * inv_sum;
                    let v_p =
                        &v_plane[p * kv_dim + h_kv * head_dim..p * kv_dim + (h_kv + 1) * head_dim];
                    for (dst, &vv) in dst_h.iter_mut().zip(v_p) {
                        *dst += attn_weight * vv;
                    }
                }
            }
        }
    }

    project_cached(
        &gqa.wo,
        out_buf,
        attn_heads_out,
        m_tok,
        &mut scratch.proj,
        false,
    )
}

fn run_relu2_mlp(
    recipe: &Dory2Recipe,
    mlp: &Relu2MlpWeights,
    cur: &[f32],
    m_tok: usize,
    out_buf: &mut [f32],
    scratch: &mut Dory2Scratch,
) -> Result<(), K3Error> {
    let n_ff = recipe.ffn_dim as usize;
    ensure_len(&mut scratch.mlp_up, m_tok * n_ff);
    let up = &mut scratch.mlp_up[..m_tok * n_ff];
    project_cached(&mlp.up, up, cur, m_tok, &mut scratch.proj, false)?;
    relu2_in_place(up);
    project_cached(&mlp.down, out_buf, up, m_tok, &mut scratch.proj, false)
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "executes one conditioned or unconditioned Dory 2.0 virtual sub-layer"
)]
fn run_layer(
    recipe: &Dory2Recipe,
    layer: &Dory2LayerCache,
    rope_inv_freq: &[f32],
    input: &mut [f32],
    m_tok: usize,
    start_pos: usize,
    virtual_idx: u32,
    layer_cond: Option<&PrecomputedLayerCond>,
    kv_view: Option<&mut KvCacheView<'_>>,
    gdp_state: &mut GdpStateRef<'_>,
    scratch: &mut Dory2Scratch,
) -> Result<(), K3Error> {
    let n_embd = recipe.hidden_dim as usize;
    let total = m_tok * n_embd;
    ensure_len(&mut scratch.normed_in, total);
    ensure_len(&mut scratch.sub_out, total);
    let cur = &mut scratch.normed_in[..total];
    rmsnorm_rows(
        cur,
        input,
        layer.attn_norm.as_slice(),
        m_tok,
        n_embd,
        recipe.rms_norm_eps,
    );

    if let Some(cond) = layer_cond {
        let lc = layer
            .loop_cond
            .as_ref()
            .ok_or_else(|| K3Error::CapabilityMismatch {
                architecture: "dory2".to_owned(),
                reason: format!(
                    "missing loop conditioning weights for virtual layer {virtual_idx}"
                ),
            })?;
        for t in 0..m_tok {
            let row = &mut cur[t * n_embd..(t + 1) * n_embd];
            for ((x, &g), &b) in row.iter_mut().zip(&cond.one_plus_gamma).zip(&cond.beta) {
                *x = *x * g + b;
            }
        }

        if let (Some(ad_gate), Some(ad_up), Some(ad_down)) =
            (&cond.adapter_gate, &lc.adapter_up, &lc.adapter_down)
        {
            let rank = recipe.loop_adapter_rank as usize;
            ensure_len(&mut scratch.ad_buf, m_tok * rank);
            ensure_len(&mut scratch.ad_out, total);
            let ad = &mut scratch.ad_buf[..m_tok * rank];
            let ad_out = &mut scratch.ad_out[..total];
            project_cached(ad_down, ad, cur, m_tok, &mut scratch.proj, false)?;
            for t in 0..m_tok {
                let row = &mut ad[t * rank..(t + 1) * rank];
                for (d, &g) in row.iter_mut().zip(ad_gate) {
                    *d *= g;
                }
            }
            project_cached(ad_up, ad_out, ad, m_tok, &mut scratch.proj, false)?;
            for (dst, &add) in cur.iter_mut().zip(&*ad_out) {
                *dst += add;
            }
        }
    }

    let sub_out_ptr = scratch.sub_out.as_mut_ptr();
    let cur_ptr = scratch.normed_in.as_ptr();
    // SAFETY: `scratch.normed_in` and `scratch.sub_out` are distinct `Vec`s and are not resized
    // during mixer execution (each mixer resizes only its own dedicated fields).
    let (cur_ref, sub_out_ref) = unsafe {
        (
            core::slice::from_raw_parts(cur_ptr, total),
            core::slice::from_raw_parts_mut(sub_out_ptr, total),
        )
    };

    match &layer.mixer {
        Dory2MixerWeights::Mlp(mlp) => {
            run_relu2_mlp(recipe, mlp, cur_ref, m_tok, sub_out_ref, scratch)?;
        }
        Dory2MixerWeights::Gqa(gqa) => {
            let kv_slot = recipe
                .virtual_to_attention_kv_slot(virtual_idx)?
                .ok_or_else(|| K3Error::CapabilityMismatch {
                    architecture: "dory2".to_owned(),
                    reason: format!("virtual layer {virtual_idx} missing attention KV slot"),
                })?;
            let view = kv_view.ok_or_else(|| K3Error::CapabilityMismatch {
                architecture: "dory2".to_owned(),
                reason: "KV cache view required for Dory 2.0 full-attention ('*') layer".to_owned(),
            })?;
            run_gqa_mixer(
                recipe,
                gqa,
                rope_inv_freq,
                cur_ref,
                m_tok,
                start_pos,
                kv_slot,
                view,
                sub_out_ref,
                scratch,
            )?;
        }
        Dory2MixerWeights::Gdp(gdp) => {
            let gdp_slot = recipe
                .virtual_to_gdp_state_slot(virtual_idx)?
                .ok_or_else(|| K3Error::CapabilityMismatch {
                    architecture: "dory2".to_owned(),
                    reason: format!("virtual layer {virtual_idx} missing GDP state slot"),
                })?;
            let (conv_hist, ssm_state) = gdp_state.slot_pair_mut(gdp_slot)?;
            run_gdp_mixer(
                recipe,
                gdp,
                cur_ref,
                m_tok,
                conv_hist,
                ssm_state,
                sub_out_ref,
                scratch,
            )?;
        }
    }

    let sub_out = &scratch.sub_out[..total];
    if let Some(cond) = layer_cond {
        let gate = &cond.one_plus_gate;
        for t in 0..m_tok {
            let dst_row = &mut input[t * n_embd..(t + 1) * n_embd];
            let src_row = &sub_out[t * n_embd..(t + 1) * n_embd];
            for ((d, &s), &g) in dst_row.iter_mut().zip(src_row).zip(gate) {
                *d += s * g;
            }
        }
    } else {
        for (d, &s) in input.iter_mut().zip(sub_out) {
            *d += s;
        }
    }
    Ok(())
}

impl Dory2Recipe {
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "executes full 3-segment Dory 2.0 prefill/decode forward pass with inline or cached GDP state"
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
        let m_tok = tokens.len();
        if compute_logits && logits_out.len() < self.vocab_size {
            return Err(K3Error::TensorBoundsError {
                tensor_name: "logits".to_owned(),
                offset: 0,
                byte_len: logits_out.len(),
                buffer_len: self.vocab_size,
                reason: format!(
                    "logits buffer len {} < vocab_size {}",
                    logits_out.len(),
                    self.vocab_size
                ),
            });
        }
        for &tok in tokens {
            if usize::try_from(tok).unwrap_or(usize::MAX) >= self.vocab_size {
                return Err(K3Error::TensorBoundsError {
                    tensor_name: "token_embd.weight".to_owned(),
                    offset: tok as usize,
                    byte_len: 1,
                    buffer_len: self.vocab_size,
                    reason: format!("token id {tok} out of bounds for vocab {}", self.vocab_size),
                });
            }
        }

        if weights.tensor_count() == 0 {
            if compute_logits {
                let last_tok = tokens[m_tok - 1];
                #[expect(clippy::cast_precision_loss, reason = "loop count and pos fit in f32")]
                let base = (self.n_loops as f32) * 0.1 + (start_pos as f32) * 0.01;
                for (i, slot) in logits_out[..self.vocab_size].iter_mut().enumerate() {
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

        let cache = get_or_build_dory2_cache(self, weights)?;
        let n_embd = self.hidden_dim as usize;
        let total = m_tok * n_embd;
        let attn_slots = self.attention_kv_layer_count()?;
        let gdp_slots = self.gdp_state_layer_count()?;
        let conv_elems = self.gdp_conv_elems_per_layer()?;
        let state_elems = self.gdp_state_elems_per_layer()?;
        let gdp_total_len = self.gdp_state_f32_len()?;

        let kv_required = if attn_slots > 0 {
            self.kv_geometry(n_ctx)?.required_f32_len()?
        } else {
            0
        };
        if kv_cache.len() < kv_required {
            return Err(K3Error::TensorBoundsError {
                tensor_name: "kv_cache".to_owned(),
                offset: 0,
                byte_len: kv_required.saturating_mul(size_of::<f32>()),
                buffer_len: size_of_val(kv_cache),
                reason: format!(
                    "kv_cache len {} smaller than required attention KV len {kv_required}",
                    kv_cache.len()
                ),
            });
        }

        let inline_gdp = kv_cache.len() >= kv_required.saturating_add(gdp_total_len);
        let (kv_buf, gdp_tail) = kv_cache.split_at_mut(kv_required);
        let kv_ptr = kv_buf.as_ptr().addr();
        let mut kv_view = if attn_slots > 0 {
            Some(KvCacheView::new(kv_buf, self.kv_geometry(n_ctx)?)?)
        } else {
            None
        };

        let fallback_key = Dory2StateKey {
            kv_ptr,
            kv_len: kv_required,
            slot_count: gdp_slots,
            conv_elems,
            state_elems,
        };
        let mut owned_gdp = if inline_gdp {
            if start_pos == 0 && gdp_total_len > 0 {
                gdp_tail[..gdp_total_len].fill(0.0);
            }
            None
        } else {
            Some(take_fallback_gdp_state(fallback_key, start_pos == 0)?)
        };
        let mut gdp_state = if let Some(ref mut st) = owned_gdp {
            GdpStateRef::Owned(st)
        } else {
            let conv_total = gdp_slots * conv_elems;
            let state_total = gdp_slots * state_elems;
            let (conv, ssm) = gdp_tail[..conv_total + state_total].split_at_mut(conv_total);
            GdpStateRef::Inline {
                conv,
                ssm,
                conv_elems,
                state_elems,
            }
        };

        let mut scratch = Dory2Scratch::default();
        ensure_len(&mut scratch.input_h, total);
        ensure_len(&mut scratch.state, total);
        ensure_len(&mut scratch.loop_input, total);
        ensure_len(&mut scratch.loop_cur, total);
        ensure_len(&mut scratch.entry_normed, total);
        ensure_len(&mut scratch.update_logits, total);
        ensure_len(&mut scratch.last_normed, n_embd);

        let embd_view = weights.tensor(&cache.token_embd_name)?;
        let mut state_vec = std::mem::take(&mut scratch.state);
        for (t, &tok) in tokens.iter().enumerate() {
            quant::dequantize_row_to_f32_scaled(
                &embd_view,
                tok as usize,
                n_embd,
                &mut state_vec[t * n_embd..(t + 1) * n_embd],
                cache.token_embd_nvfp4_scale,
            )?;
        }

        let conds = get_or_build_loop_conds(self, &cache, &mut scratch.proj)?;

        // Segment 1: input layers (unconditioned).
        let mut il = 0_u32;
        for _ in 0..self.n_input_layers {
            let p = self.virtual_to_physical_layer(il)? as usize;
            run_layer(
                self,
                &cache.layers[p],
                &cache.rope_inv_freq,
                &mut state_vec[..total],
                m_tok,
                start_pos,
                il,
                None,
                kv_view.as_mut(),
                &mut gdp_state,
                &mut scratch,
            )?;
            il += 1;
        }

        // Segment 2: recurrent layers executed n_loops times with precomputed conditioning & adaptive delta.
        scratch.input_h[..total].copy_from_slice(&state_vec[..total]);
        let mut loop_cur_vec = std::mem::take(&mut scratch.loop_cur);
        for k in 0..self.n_loops {
            let step_cond = &conds.steps[k as usize];
            {
                let input_h = &scratch.input_h[..total];
                let loop_input = &mut scratch.loop_input[..total];
                for ((dst, &s), &h) in loop_input.iter_mut().zip(&state_vec[..total]).zip(input_h) {
                    *dst = s + h;
                }
            }

            if k > 0 {
                rmsnorm_rows(
                    &mut scratch.entry_normed[..total],
                    &scratch.loop_input[..total],
                    cache.entry_norm.as_slice(),
                    m_tok,
                    n_embd,
                    self.rms_norm_eps,
                );
                let eg = &step_cond.entry_one_plus_gamma;
                let eb = &step_cond.entry_beta;
                let input_h = &scratch.input_h[..total];
                let normed = &scratch.entry_normed[..total];
                for t in 0..m_tok {
                    let off = t * n_embd;
                    if let Some(ref mix) = step_cond.entry_mix {
                        for j in 0..n_embd {
                            loop_cur_vec[off + j] =
                                normed[off + j] * eg[j] + eb[j] + input_h[off + j] * mix[j];
                        }
                    } else {
                        for j in 0..n_embd {
                            loop_cur_vec[off + j] = normed[off + j] * eg[j] + eb[j];
                        }
                    }
                }
            } else {
                loop_cur_vec[..total].copy_from_slice(&scratch.loop_input[..total]);
            }

            for _ in 0..self.n_recurrent_layers {
                let p = self.virtual_to_physical_layer(il)? as usize;
                let l_cond = step_cond.layers[p].as_ref();
                run_layer(
                    self,
                    &cache.layers[p],
                    &cache.rope_inv_freq,
                    &mut loop_cur_vec[..total],
                    m_tok,
                    start_pos,
                    il,
                    l_cond,
                    kv_view.as_mut(),
                    &mut gdp_state,
                    &mut scratch,
                )?;
                il += 1;
            }

            eval_linear_with_bias_into(
                &cache.state_update,
                &mut scratch.update_logits[..total],
                &scratch.loop_input[..total],
                m_tok,
                &mut scratch.proj,
            )?;
            apply_adaptive_delta_state_update(
                &mut state_vec[..total],
                &loop_cur_vec[..total],
                &scratch.update_logits[..total],
                cache.state_alpha.as_slice(),
                &step_cond.exit_gate,
                k,
            )?;
        }

        // Segment 3: output layers conditioned with step_{n_loops - 1}.
        let last_step = conds
            .steps
            .last()
            .ok_or_else(|| K3Error::CapabilityMismatch {
                architecture: "dory2".to_owned(),
                reason: "dory2 missing final loop conditioning vector".to_owned(),
            })?;
        for _ in 0..self.n_output_layers {
            let p = self.virtual_to_physical_layer(il)? as usize;
            let l_cond = last_step.layers[p].as_ref();
            run_layer(
                self,
                &cache.layers[p],
                &cache.rope_inv_freq,
                &mut state_vec[..total],
                m_tok,
                start_pos,
                il,
                l_cond,
                kv_view.as_mut(),
                &mut gdp_state,
                &mut scratch,
            )?;
            il += 1;
        }

        let _ = gdp_state;
        if let Some(st) = owned_gdp {
            restore_fallback_gdp_state(fallback_key, st);
        }

        if compute_logits {
            let last_hidden = &state_vec[(m_tok - 1) * n_embd..total];
            rmsnorm_rows(
                &mut scratch.last_normed[..n_embd],
                last_hidden,
                cache.output_norm.as_slice(),
                1,
                n_embd,
                self.rms_norm_eps,
            );
            cache.lm_head.project_f32(
                &mut logits_out[..self.vocab_size],
                &scratch.last_normed[..n_embd],
            )?;
        }

        Ok(())
    }
}

// ============================================================================
// Metadata parsing helpers (GGUF, flat SafeTensors metadata, zero-dep JSON)
// ============================================================================

fn read_gguf_u32(gguf: &GgufFile<'_>, key: &str) -> Result<Option<u32>, K3Error> {
    let Some(val) = gguf.metadata_value(key) else {
        return Ok(None);
    };
    val.as_u32()
        .map(Some)
        .ok_or_else(|| K3Error::CapabilityMismatch {
            architecture: "dory2".to_owned(),
            reason: format!("GGUF key '{key}' must be a non-negative integer fitting u32"),
        })
}

fn read_gguf_f32(gguf: &GgufFile<'_>, key: &str) -> Result<Option<f32>, K3Error> {
    let Some(val) = gguf.metadata_value(key) else {
        return Ok(None);
    };
    val.as_f32()
        .map(Some)
        .ok_or_else(|| K3Error::CapabilityMismatch {
            architecture: "dory2".to_owned(),
            reason: format!("GGUF key '{key}' must be a float"),
        })
}

fn read_gguf_str<'a>(gguf: &'a GgufFile<'a>, key: &str) -> Result<Option<&'a str>, K3Error> {
    let Some(val) = gguf.metadata_value(key) else {
        return Ok(None);
    };
    val.as_str()
        .map(Some)
        .ok_or_else(|| K3Error::CapabilityMismatch {
            architecture: "dory2".to_owned(),
            reason: format!("GGUF key '{key}' must be a string"),
        })
}

fn read_gguf_bool(gguf: &GgufFile<'_>, key: &str) -> Result<Option<bool>, K3Error> {
    let Some(val) = gguf.metadata_value(key) else {
        return Ok(None);
    };
    match val {
        GgufValue::Bool(b) => Ok(Some(*b)),
        _ => Err(K3Error::CapabilityMismatch {
            architecture: "dory2".to_owned(),
            reason: format!("GGUF key '{key}' must be a bool"),
        }),
    }
}

fn meta_parse_u32(meta: &BTreeMap<String, String>, keys: &[&str]) -> Result<Option<u32>, K3Error> {
    for &key in keys {
        if let Some(raw) = meta.get(key) {
            let parsed = raw
                .trim()
                .parse::<u32>()
                .map_err(|_| K3Error::CapabilityMismatch {
                    architecture: "dory2".to_owned(),
                    reason: format!("metadata key '{key}' value '{raw}' is not a valid u32"),
                })?;
            return Ok(Some(parsed));
        }
    }
    Ok(None)
}

fn meta_parse_bool(
    meta: &BTreeMap<String, String>,
    keys: &[&str],
) -> Result<Option<bool>, K3Error> {
    for &key in keys {
        if let Some(raw) = meta.get(key) {
            let parsed = match raw.trim() {
                "true" | "1" => true,
                "false" | "0" => false,
                other => {
                    return Err(K3Error::CapabilityMismatch {
                        architecture: "dory2".to_owned(),
                        reason: format!("metadata key '{key}' value '{other}' is not a valid bool"),
                    });
                }
            };
            return Ok(Some(parsed));
        }
    }
    Ok(None)
}

#[derive(Debug, Clone)]
pub(crate) enum JsonValue {
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<JsonValue>),
    Object(BTreeMap<String, JsonValue>),
}

impl JsonValue {
    pub(crate) fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub(crate) fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            Self::Array(items) => Some(items.as_slice()),
            _ => None,
        }
    }
}

fn json_err(msg: impl Into<String>) -> K3Error {
    K3Error::CapabilityMismatch {
        architecture: "dory2".to_owned(),
        reason: msg.into(),
    }
}

pub(crate) fn json_opt_str<'a>(
    obj: &'a BTreeMap<String, JsonValue>,
    key: &str,
) -> Result<Option<&'a str>, K3Error> {
    match obj.get(key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(JsonValue::String(s)) => Ok(Some(s.as_str())),
        Some(_) => Err(json_err(format!("config.json '{key}' must be a string"))),
    }
}

pub(crate) fn json_opt_bool(
    obj: &BTreeMap<String, JsonValue>,
    key: &str,
) -> Result<Option<bool>, K3Error> {
    match obj.get(key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(JsonValue::Bool(b)) => Ok(Some(*b)),
        Some(_) => Err(json_err(format!("config.json '{key}' must be a boolean"))),
    }
}

pub(crate) fn json_opt_u32(
    obj: &BTreeMap<String, JsonValue>,
    key: &str,
) -> Result<Option<u32>, K3Error> {
    match obj.get(key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(JsonValue::Number(n)) => {
            if !n.is_finite() || *n < 0.0 || n.fract() != 0.0 || *n > f64::from(u32::MAX) {
                return Err(json_err(format!(
                    "config.json '{key}' ({n}) is not a valid u32"
                )));
            }
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "range and integer-ness validated immediately above"
            )]
            Ok(Some(*n as u32))
        }
        Some(_) => Err(json_err(format!("config.json '{key}' must be an integer"))),
    }
}

pub(crate) fn json_opt_f32(
    obj: &BTreeMap<String, JsonValue>,
    key: &str,
) -> Result<Option<f32>, K3Error> {
    match obj.get(key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(JsonValue::Number(n)) => {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "JSON numeric hyperparam to f32"
            )]
            let v = *n as f32;
            if !v.is_finite() {
                return Err(json_err(format!(
                    "config.json '{key}' must be a finite number"
                )));
            }
            Ok(Some(v))
        }
        Some(_) => Err(json_err(format!("config.json '{key}' must be a number"))),
    }
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    const fn new(input: &'a str) -> Self {
        Self {
            bytes: input.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn expect_byte(&mut self, expected: u8) -> Result<(), K3Error> {
        if self.peek() == Some(expected) {
            self.pos += 1;
            Ok(())
        } else {
            Err(json_err(format!(
                "config.json expected '{}' at byte {}",
                expected as char, self.pos
            )))
        }
    }

    fn parse_value(&mut self) -> Result<JsonValue, K3Error> {
        self.skip_ws();
        match self.peek() {
            Some(b'{') => self.parse_object().map(JsonValue::Object),
            Some(b'[') => self.parse_array().map(JsonValue::Array),
            Some(b'"') => self.parse_string().map(JsonValue::String),
            Some(b't') => {
                self.expect_lit(b"true")?;
                Ok(JsonValue::Bool(true))
            }
            Some(b'f') => {
                self.expect_lit(b"false")?;
                Ok(JsonValue::Bool(false))
            }
            Some(b'n') => {
                self.expect_lit(b"null")?;
                Ok(JsonValue::Null)
            }
            Some(b'-' | b'0'..=b'9') => self.parse_number().map(JsonValue::Number),
            _ => Err(json_err(format!(
                "config.json unexpected token at byte {}",
                self.pos
            ))),
        }
    }

    fn expect_lit(&mut self, lit: &[u8]) -> Result<(), K3Error> {
        if self.bytes.get(self.pos..self.pos + lit.len()) == Some(lit) {
            self.pos += lit.len();
            Ok(())
        } else {
            Err(json_err(format!(
                "config.json invalid literal at byte {}",
                self.pos
            )))
        }
    }

    fn parse_object(&mut self) -> Result<BTreeMap<String, JsonValue>, K3Error> {
        self.expect_byte(b'{')?;
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(map);
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            self.expect_byte(b':')?;
            let val = self.parse_value()?;
            map.insert(key, val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(map);
                }
                _ => {
                    return Err(json_err(format!(
                        "config.json expected ',' or '}}' at byte {}",
                        self.pos
                    )));
                }
            }
        }
    }

    fn parse_array(&mut self) -> Result<Vec<JsonValue>, K3Error> {
        self.expect_byte(b'[')?;
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(items);
        }
        loop {
            let val = self.parse_value()?;
            items.push(val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(items);
                }
                _ => {
                    return Err(json_err(format!(
                        "config.json expected ',' or ']' at byte {}",
                        self.pos
                    )));
                }
            }
        }
    }

    fn parse_string(&mut self) -> Result<String, K3Error> {
        self.expect_byte(b'"')?;
        let mut out = String::new();
        while let Some(b) = self.peek() {
            self.pos += 1;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    let esc = self
                        .peek()
                        .ok_or_else(|| json_err("config.json truncated escape sequence"))?;
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000C}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let hex = self
                                .bytes
                                .get(self.pos..self.pos + 4)
                                .ok_or_else(|| json_err("config.json truncated \\u escape"))?;
                            let s = core::str::from_utf8(hex)
                                .map_err(|_| json_err("config.json invalid \\u escape"))?;
                            let code = u32::from_str_radix(s, 16)
                                .map_err(|_| json_err("config.json invalid \\u hex"))?;
                            self.pos += 4;
                            let ch = char::from_u32(code)
                                .ok_or_else(|| json_err("config.json invalid unicode scalar"))?;
                            out.push(ch);
                        }
                        _ => return Err(json_err("config.json unsupported escape sequence")),
                    }
                }
                other => {
                    // Preserve UTF-8 sequences cleanly by slicing back one byte.
                    self.pos -= 1;
                    let rest = core::str::from_utf8(&self.bytes[self.pos..])
                        .map_err(|_| json_err("config.json invalid UTF-8 string"))?;
                    let ch = rest
                        .chars()
                        .next()
                        .ok_or_else(|| json_err("config.json unterminated string"))?;
                    if other < 0x20 {
                        return Err(json_err("config.json unescaped control character"));
                    }
                    out.push(ch);
                    self.pos += ch.len_utf8();
                }
            }
        }
        Err(json_err("config.json unterminated string"))
    }

    fn parse_number(&mut self) -> Result<f64, K3Error> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        while matches!(self.peek(), Some(b'0'..=b'9')) {
            self.pos += 1;
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let slice = core::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| json_err("config.json invalid number utf8"))?;
        slice
            .parse::<f64>()
            .map_err(|_| json_err(format!("config.json invalid number '{slice}'")))
    }
}

pub(crate) fn parse_json_object(input: &str) -> Result<BTreeMap<String, JsonValue>, K3Error> {
    let mut parser = JsonParser::new(input);
    let val = parser.parse_value()?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(json_err(format!(
            "config.json trailing bytes starting at {}",
            parser.pos
        )));
    }
    match val {
        JsonValue::Object(map) => Ok(map),
        _ => Err(json_err("config.json root value must be a JSON object")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use jero_core::gguf::test_helpers::create_synthetic_gguf_v3_with_kvs;
    use jero_core::safetensors::test_helpers::create_synthetic_safetensors;
    use std::collections::HashMap;

    struct OwnedDory2Weights {
        tensors: HashMap<String, (QuantType, Vec<usize>, Vec<u8>)>,
    }

    impl OwnedDory2Weights {
        fn new() -> Self {
            Self {
                tensors: HashMap::new(),
            }
        }

        fn insert_f32(&mut self, name: impl Into<String>, shape: Vec<usize>, vals: &[f32]) {
            let mut bytes = Vec::with_capacity(vals.len() * 4);
            for &v in vals {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            self.tensors
                .insert(name.into(), (QuantType::F32, shape, bytes));
        }

        fn insert_f32_fn(
            &mut self,
            name: impl Into<String>,
            shape: Vec<usize>,
            seed: usize,
            scale: f32,
        ) {
            let n: usize = shape.iter().product();
            let mut vals = Vec::with_capacity(n);
            for i in 0..n {
                #[expect(
                    clippy::cast_precision_loss,
                    reason = "small deterministic test fixture indices"
                )]
                let raw = (((i.wrapping_mul(37).wrapping_add(seed.wrapping_mul(13))) % 19) as f32
                    - 9.0)
                    * scale;
                vals.push(raw);
            }
            self.insert_f32(name, shape, &vals);
        }

        #[expect(
            clippy::too_many_lines,
            reason = "test fixture populating all GGUF or HF tensor names for compact Dory 2.0 graphs"
        )]
        fn build_for_recipe(recipe: &Dory2Recipe, hf_names: bool, with_qk_norm: bool) -> Self {
            let mut w = Self::new();
            let n_embd = recipe.hidden_dim as usize;
            let n_ff = recipe.ffn_dim as usize;
            let n_head = recipe.num_heads as usize;
            let n_kv = recipe.num_kv_heads as usize;
            let hd = recipe.head_dim as usize;
            let q_dim = n_head * hd;
            let kv_dim = n_kv * hd;
            let vocab = recipe.vocab_size;
            let n_cond = recipe.loop_cond_hidden_size as usize;
            let rank = recipe.loop_adapter_rank as usize;
            let hv = recipe.ssm_dt_rank as usize;
            let hk = recipe.ssm_n_group as usize;
            let sk = recipe.ssm_d_state as usize;
            let vd = recipe.ssm_d_inner as usize;
            let kd = hk * sk;
            let m_hh = recipe.ssm_n_householder as usize;
            let d_conv = recipe.ssm_conv_kernel as usize;
            let cd = recipe.gdp_conv_dim().unwrap();

            let mut seed = 1_usize;
            let next = |s: &mut usize| -> usize {
                *s += 1;
                *s
            };
            let name_pair = |gguf: &str, hf: &str| -> String {
                if hf_names {
                    hf.to_owned()
                } else {
                    gguf.to_owned()
                }
            };

            w.insert_f32_fn(
                name_pair("token_embd.weight", "model.embed_tokens.weight"),
                vec![n_embd, vocab],
                next(&mut seed),
                0.08,
            );
            w.insert_f32(
                name_pair("output_norm.weight", "model.norm.weight"),
                vec![n_embd],
                &vec![1.0_f32; n_embd],
            );
            w.insert_f32_fn(
                name_pair("output.weight", "lm_head.weight"),
                vec![n_embd, vocab],
                next(&mut seed),
                0.06,
            );

            w.insert_f32_fn(
                name_pair("loop_cond_up.weight", "model.loop_conditioner.mlp.0.weight"),
                vec![2 * n_cond, n_cond],
                next(&mut seed),
                0.05,
            );
            w.insert_f32_fn(
                name_pair("loop_cond_up.bias", "model.loop_conditioner.mlp.0.bias"),
                vec![n_cond],
                next(&mut seed),
                0.02,
            );
            w.insert_f32_fn(
                name_pair(
                    "loop_cond_down.weight",
                    "model.loop_conditioner.mlp.2.weight",
                ),
                vec![n_cond, n_cond],
                next(&mut seed),
                0.05,
            );
            w.insert_f32_fn(
                name_pair("loop_cond_down.bias", "model.loop_conditioner.mlp.2.bias"),
                vec![n_cond],
                next(&mut seed),
                0.02,
            );
            w.insert_f32(
                name_pair(
                    "loop_entry_norm.weight",
                    "model.loop_seam.entry_norm.weight",
                ),
                vec![n_embd],
                &vec![1.0_f32; n_embd],
            );
            w.insert_f32_fn(
                name_pair(
                    "loop_entry_gamma.weight",
                    "model.loop_seam.entry_gamma.weight",
                ),
                vec![n_cond, n_embd],
                next(&mut seed),
                0.03,
            );
            w.insert_f32_fn(
                name_pair("loop_entry_gamma.bias", "model.loop_seam.entry_gamma.bias"),
                vec![n_embd],
                next(&mut seed),
                0.01,
            );
            w.insert_f32_fn(
                name_pair(
                    "loop_entry_beta.weight",
                    "model.loop_seam.entry_beta.weight",
                ),
                vec![n_cond, n_embd],
                next(&mut seed),
                0.03,
            );
            w.insert_f32_fn(
                name_pair("loop_entry_beta.bias", "model.loop_seam.entry_beta.bias"),
                vec![n_embd],
                next(&mut seed),
                0.01,
            );
            w.insert_f32_fn(
                name_pair("loop_exit_gate.weight", "model.loop_seam.exit_gate.weight"),
                vec![n_cond, n_embd],
                next(&mut seed),
                0.03,
            );
            w.insert_f32_fn(
                name_pair("loop_exit_gate.bias", "model.loop_seam.exit_gate.bias"),
                vec![n_embd],
                next(&mut seed),
                0.01,
            );
            if recipe.loop_input_mixing {
                w.insert_f32_fn(
                    name_pair("loop_input_mix.weight", "model.loop_seam.input_mix.weight"),
                    vec![n_cond, n_embd],
                    next(&mut seed),
                    0.03,
                );
                w.insert_f32_fn(
                    name_pair("loop_input_mix.bias", "model.loop_seam.input_mix.bias"),
                    vec![n_embd],
                    next(&mut seed),
                    0.01,
                );
            }
            w.insert_f32_fn(
                name_pair("state_update.weight", "model.state_update.proj.weight"),
                vec![n_embd, n_embd],
                next(&mut seed),
                0.04,
            );
            w.insert_f32_fn(
                name_pair("state_update.bias", "model.state_update.proj.bias"),
                vec![n_embd],
                next(&mut seed),
                0.01,
            );
            w.insert_f32(
                name_pair("state_alpha.weight", "model.state_update.base_alpha_raw"),
                vec![n_embd],
                &vec![-0.2_f32; n_embd],
            );

            for p in 0..recipe.physical_layer_count() {
                w.insert_f32(
                    name_pair(
                        &format!("blk.{p}.attn_norm.weight"),
                        &format!("model.layers.{p}.input_layernorm.weight"),
                    ),
                    vec![n_embd],
                    &vec![1.0_f32; n_embd],
                );
                if p >= recipe.n_input_layers {
                    w.insert_f32_fn(
                        name_pair(
                            &format!("blk.{p}.loop_gamma.weight"),
                            &format!("model.layers.{p}.loop_conditioning.gamma_head.weight"),
                        ),
                        vec![n_cond, n_embd],
                        next(&mut seed),
                        0.03,
                    );
                    w.insert_f32_fn(
                        name_pair(
                            &format!("blk.{p}.loop_gamma.bias"),
                            &format!("model.layers.{p}.loop_conditioning.gamma_head.bias"),
                        ),
                        vec![n_embd],
                        next(&mut seed),
                        0.01,
                    );
                    w.insert_f32_fn(
                        name_pair(
                            &format!("blk.{p}.loop_beta.weight"),
                            &format!("model.layers.{p}.loop_conditioning.beta_head.weight"),
                        ),
                        vec![n_cond, n_embd],
                        next(&mut seed),
                        0.03,
                    );
                    w.insert_f32_fn(
                        name_pair(
                            &format!("blk.{p}.loop_beta.bias"),
                            &format!("model.layers.{p}.loop_conditioning.beta_head.bias"),
                        ),
                        vec![n_embd],
                        next(&mut seed),
                        0.01,
                    );
                    w.insert_f32_fn(
                        name_pair(
                            &format!("blk.{p}.loop_gate.weight"),
                            &format!("model.layers.{p}.loop_conditioning.gate_head.weight"),
                        ),
                        vec![n_cond, n_embd],
                        next(&mut seed),
                        0.03,
                    );
                    w.insert_f32_fn(
                        name_pair(
                            &format!("blk.{p}.loop_gate.bias"),
                            &format!("model.layers.{p}.loop_conditioning.gate_head.bias"),
                        ),
                        vec![n_embd],
                        next(&mut seed),
                        0.01,
                    );
                    if rank > 0 {
                        w.insert_f32_fn(
                            name_pair(
                                &format!("blk.{p}.loop_adapter_gate.weight"),
                                &format!("model.layers.{p}.loop_conditioning.adapter_gate.weight"),
                            ),
                            vec![n_cond, rank],
                            next(&mut seed),
                            0.04,
                        );
                        w.insert_f32_fn(
                            name_pair(
                                &format!("blk.{p}.loop_adapter_gate.bias"),
                                &format!("model.layers.{p}.loop_conditioning.adapter_gate.bias"),
                            ),
                            vec![rank],
                            next(&mut seed),
                            0.01,
                        );
                        w.insert_f32_fn(
                            name_pair(
                                &format!("blk.{p}.loop_adapter_up.weight"),
                                &format!("model.layers.{p}.loop_conditioning.up_proj.weight"),
                            ),
                            vec![rank, n_embd],
                            next(&mut seed),
                            0.04,
                        );
                        w.insert_f32_fn(
                            name_pair(
                                &format!("blk.{p}.loop_adapter_down.weight"),
                                &format!("model.layers.{p}.loop_conditioning.down_proj.weight"),
                            ),
                            vec![n_embd, rank],
                            next(&mut seed),
                            0.04,
                        );
                    }
                }
                match recipe.sublayer_kind(p).unwrap() {
                    Dory2SubLayerKind::Relu2Mlp => {
                        w.insert_f32_fn(
                            name_pair(
                                &format!("blk.{p}.ffn_up.weight"),
                                &format!("model.layers.{p}.mixer.up_proj.weight"),
                            ),
                            vec![n_embd, n_ff],
                            next(&mut seed),
                            0.05,
                        );
                        w.insert_f32_fn(
                            name_pair(
                                &format!("blk.{p}.ffn_down.weight"),
                                &format!("model.layers.{p}.mixer.down_proj.weight"),
                            ),
                            vec![n_ff, n_embd],
                            next(&mut seed),
                            0.05,
                        );
                    }
                    Dory2SubLayerKind::FullAttention => {
                        w.insert_f32_fn(
                            name_pair(
                                &format!("blk.{p}.attn_q.weight"),
                                &format!("model.layers.{p}.mixer.q_proj.weight"),
                            ),
                            vec![n_embd, q_dim],
                            next(&mut seed),
                            0.05,
                        );
                        w.insert_f32_fn(
                            name_pair(
                                &format!("blk.{p}.attn_k.weight"),
                                &format!("model.layers.{p}.mixer.k_proj.weight"),
                            ),
                            vec![n_embd, kv_dim],
                            next(&mut seed),
                            0.05,
                        );
                        w.insert_f32_fn(
                            name_pair(
                                &format!("blk.{p}.attn_v.weight"),
                                &format!("model.layers.{p}.mixer.v_proj.weight"),
                            ),
                            vec![n_embd, kv_dim],
                            next(&mut seed),
                            0.05,
                        );
                        w.insert_f32_fn(
                            name_pair(
                                &format!("blk.{p}.attn_output.weight"),
                                &format!("model.layers.{p}.mixer.o_proj.weight"),
                            ),
                            vec![q_dim, n_embd],
                            next(&mut seed),
                            0.05,
                        );
                        if with_qk_norm {
                            w.insert_f32(
                                name_pair(
                                    &format!("blk.{p}.attn_q_norm.weight"),
                                    &format!("model.layers.{p}.mixer.q_norm.weight"),
                                ),
                                vec![hd],
                                &vec![1.0_f32; hd],
                            );
                            w.insert_f32(
                                name_pair(
                                    &format!("blk.{p}.attn_k_norm.weight"),
                                    &format!("model.layers.{p}.mixer.k_norm.weight"),
                                ),
                                vec![hd],
                                &vec![1.0_f32; hd],
                            );
                        }
                    }
                    Dory2SubLayerKind::GatedDeltaProduct => {
                        w.insert_f32_fn(
                            name_pair(
                                &format!("blk.{p}.attn_q.weight"),
                                &format!("model.layers.{p}.mixer.q_proj.weight"),
                            ),
                            vec![n_embd, kd],
                            next(&mut seed),
                            0.05,
                        );
                        w.insert_f32_fn(
                            name_pair(
                                &format!("blk.{p}.attn_k.weight"),
                                &format!("model.layers.{p}.mixer.k_proj.weight"),
                            ),
                            vec![n_embd, m_hh * kd],
                            next(&mut seed),
                            0.05,
                        );
                        w.insert_f32_fn(
                            name_pair(
                                &format!("blk.{p}.attn_v.weight"),
                                &format!("model.layers.{p}.mixer.v_proj.weight"),
                            ),
                            vec![n_embd, m_hh * vd],
                            next(&mut seed),
                            0.05,
                        );
                        w.insert_f32_fn(
                            name_pair(
                                &format!("blk.{p}.attn_gate.weight"),
                                &format!("model.layers.{p}.mixer.z_proj.weight"),
                            ),
                            vec![n_embd, vd],
                            next(&mut seed),
                            0.05,
                        );
                        w.insert_f32_fn(
                            name_pair(
                                &format!("blk.{p}.ssm_alpha.weight"),
                                &format!("model.layers.{p}.mixer.a_proj.weight"),
                            ),
                            vec![n_embd, hv],
                            next(&mut seed),
                            0.05,
                        );
                        w.insert_f32_fn(
                            name_pair(
                                &format!("blk.{p}.ssm_beta.weight"),
                                &format!("model.layers.{p}.mixer.b_proj.weight"),
                            ),
                            vec![n_embd, m_hh * hv],
                            next(&mut seed),
                            0.05,
                        );
                        if hf_names {
                            w.insert_f32(
                                format!("model.layers.{p}.mixer.A_log"),
                                vec![hv],
                                &vec![-0.5_f32; hv],
                            );
                        } else {
                            w.insert_f32(
                                format!("blk.{p}.ssm_a"),
                                vec![hv],
                                &vec![-(-0.5_f32).exp(); hv],
                            );
                        }
                        w.insert_f32(
                            name_pair(
                                &format!("blk.{p}.ssm_dt.bias"),
                                &format!("model.layers.{p}.mixer.dt_bias"),
                            ),
                            vec![hv],
                            &vec![0.1_f32; hv],
                        );
                        w.insert_f32_fn(
                            name_pair(
                                &format!("blk.{p}.ssm_conv1d.weight"),
                                &format!("model.layers.{p}.mixer.conv1d.weight"),
                            ),
                            if hf_names {
                                vec![cd, 1, d_conv]
                            } else {
                                vec![d_conv, cd]
                            },
                            next(&mut seed),
                            0.08,
                        );
                        w.insert_f32(
                            name_pair(
                                &format!("blk.{p}.ssm_norm.weight"),
                                &format!("model.layers.{p}.mixer.norm.weight"),
                            ),
                            vec![vd],
                            &vec![1.0_f32; vd],
                        );
                        w.insert_f32_fn(
                            name_pair(
                                &format!("blk.{p}.ssm_out.weight"),
                                &format!("model.layers.{p}.mixer.out_proj.weight"),
                            ),
                            vec![vd, n_embd],
                            next(&mut seed),
                            0.05,
                        );
                    }
                }
            }
            w
        }
    }

    impl ModelWeights for OwnedDory2Weights {
        fn tensor(&self, name: &str) -> Result<TensorView<'_>, K3Error> {
            let (stored_name, (q, shape, bytes)) =
                self.tensors
                    .get_key_value(name)
                    .ok_or_else(|| K3Error::TensorBoundsError {
                        tensor_name: name.to_owned(),
                        offset: 0,
                        byte_len: 0,
                        buffer_len: 0,
                        reason: "tensor not found in test fixture".to_owned(),
                    })?;
            TensorView::from_bytes(stored_name.as_str(), *q, shape, 0, bytes)
        }

        fn contains_tensor(&self, name: &str) -> bool {
            self.tensors.contains_key(name)
        }

        fn tensor_count(&self) -> usize {
            self.tensors.len()
        }

        fn total_weight_bytes(&self) -> usize {
            self.tensors.values().map(|(_, _, b)| b.len()).sum()
        }
    }

    fn compact_recipe(
        pattern: &'static str,
        n_in: u32,
        n_rec: u32,
        n_out: u32,
        n_loops: u32,
    ) -> Dory2Recipe {
        Dory2Recipe {
            n_input_layers: n_in,
            n_recurrent_layers: n_rec,
            n_output_layers: n_out,
            n_loops,
            hidden_dim: 8,
            ffn_dim: 16,
            num_heads: 2,
            num_kv_heads: 1,
            head_dim: 4,
            vocab_size: 16,
            rms_norm_eps: 1.0e-5,
            rope_theta: 10_000.0,
            kv_cache_mode: DoryKvCacheMode::PerLoop,
            layer_pattern: Cow::Borrowed(pattern),
            loop_cond_hidden_size: 4,
            loop_cond_max_loops: 4,
            loop_adapter_rank: 2,
            loop_input_mixing: true,
            ssm_conv_kernel: 4,
            ssm_d_inner: 8,
            ssm_d_state: 4,
            ssm_dt_rank: 4,
            ssm_n_group: 2,
            ssm_n_householder: 3,
            physical_cache: None,
            worker_partitions: Some(1),
        }
    }

    #[test]
    fn test_dory2_defaults_tokens_and_loop_bounds() {
        let recipe = Dory2Recipe::new();
        assert_eq!(recipe.architecture_id(), "dory2");
        assert_eq!(recipe.recipe_version(), "1.0.0");
        assert_eq!(recipe.target_layouts(), &["native", "ime_tile_8x16"]);
        assert_eq!(recipe.physical_layer_count(), 52);
        assert_eq!(recipe.hidden_dim, 3072);
        assert_eq!(recipe.ffn_dim, 12_288);
        assert_eq!(recipe.vocab_size, 131_072);
        assert_eq!(recipe.num_heads, 24);
        assert_eq!(recipe.num_kv_heads, 8);
        assert_eq!(recipe.head_dim, 128);
        assert_eq!(recipe.ssm_n_group, 8);
        assert_eq!(recipe.ssm_d_state, 64);
        assert_eq!(recipe.ssm_dt_rank, 96);
        assert_eq!(recipe.ssm_d_inner, 3072);
        assert_eq!(recipe.ssm_n_householder, 3);
        assert_eq!(recipe.ssm_conv_kernel, 4);
        assert_eq!(recipe.gdp_conv_dim().unwrap(), 11_264);
        assert_eq!(recipe.gdp_state_elems_per_layer().unwrap(), 196_608);
        assert_eq!(recipe.kv_cache_mode, DoryKvCacheMode::PerLoop);
        assert!(recipe.validate_hyperparams().is_ok());

        assert_eq!(DORY2_BOS_TOKEN_ID, 1);
        assert_eq!(DORY2_IM_START_TOKEN_ID, 10);
        assert_eq!(DORY2_EOS_TOKEN_ID, 11);
        assert_eq!(DORY2_PAD_TOKEN_ID, 11);
        assert_eq!(DORY2_THINK_OPEN_TOKEN_ID, 12);
        assert_eq!(DORY2_THINK_CLOSE_TOKEN_ID, 13);

        for k in 1..=4 {
            let scaled = Dory2Recipe::new().with_loops(k).unwrap();
            assert_eq!(scaled.virtual_layer_count(), 28 + 24 * k);
            assert!(scaled.validate_hyperparams().is_ok());
        }
        assert!(Dory2Recipe::new().with_loops(0).is_err());
        assert!(Dory2Recipe::new().with_loops(5).is_err());
    }

    #[test]
    fn test_dory2_pattern_parsing_and_kv_vs_gdp_isolation() {
        assert_eq!(
            Dory2SubLayerKind::from_pattern_char('M').unwrap(),
            Dory2SubLayerKind::GatedDeltaProduct
        );
        assert_eq!(
            Dory2SubLayerKind::from_pattern_char('*').unwrap(),
            Dory2SubLayerKind::FullAttention
        );
        assert_eq!(
            Dory2SubLayerKind::from_pattern_char('-').unwrap(),
            Dory2SubLayerKind::Relu2Mlp
        );
        assert!(Dory2SubLayerKind::from_pattern_char('S').is_err());
        assert!(Dory2SubLayerKind::from_pattern_char('X').is_err());

        // Input: "M*-" (0..3), Recurrent: "M*-" (3..6), Output: "M*-" (6..9), loops = 3
        let per_loop = compact_recipe("M*-M*-M*-", 3, 3, 3, 3);
        let last_loop = per_loop
            .clone()
            .with_kv_cache_mode(DoryKvCacheMode::LastLoop);

        // Attention KV slots: PerLoop has 1 + 3*1 + 1 = 5; LastLoop shares recurrent '*' -> 3.
        assert_eq!(per_loop.attention_kv_layer_count().unwrap(), 5);
        assert_eq!(last_loop.attention_kv_layer_count().unwrap(), 3);
        assert_eq!(per_loop.virtual_to_attention_kv_slot(4).unwrap(), Some(1));
        assert_eq!(per_loop.virtual_to_attention_kv_slot(7).unwrap(), Some(2));
        assert_eq!(per_loop.virtual_to_attention_kv_slot(10).unwrap(), Some(3));
        assert_eq!(last_loop.virtual_to_attention_kv_slot(4).unwrap(), Some(1));
        assert_eq!(last_loop.virtual_to_attention_kv_slot(7).unwrap(), Some(1));
        assert_eq!(last_loop.virtual_to_attention_kv_slot(10).unwrap(), Some(1));
        assert_eq!(last_loop.virtual_to_cache_layer(7).unwrap(), 4);
        assert_eq!(last_loop.virtual_to_cache_layer(6).unwrap(), 6); // 'M' never shared!

        // GDP state slots remain strictly distinct per virtual 'M' pass even under LastLoop.
        assert_eq!(per_loop.gdp_state_layer_count().unwrap(), 5);
        assert_eq!(last_loop.gdp_state_layer_count().unwrap(), 5);
        assert_eq!(last_loop.virtual_to_gdp_state_slot(0).unwrap(), Some(0));
        assert_eq!(last_loop.virtual_to_gdp_state_slot(3).unwrap(), Some(1));
        assert_eq!(last_loop.virtual_to_gdp_state_slot(6).unwrap(), Some(2));
        assert_eq!(last_loop.virtual_to_gdp_state_slot(9).unwrap(), Some(3));
        assert_eq!(last_loop.virtual_to_gdp_state_slot(12).unwrap(), Some(4));
        assert_eq!(last_loop.virtual_to_gdp_state_slot(5).unwrap(), None);
        assert_eq!(last_loop.virtual_to_attention_kv_slot(3).unwrap(), None);
    }

    #[test]
    fn test_dory2_fail_closed_validation() {
        let base = compact_recipe("M*-", 1, 1, 1, 1);
        assert!(base.validate_hyperparams().is_ok());

        let mut bad_pat = base.clone();
        bad_pat.layer_pattern = Cow::Borrowed("M*");
        assert!(bad_pat.validate_hyperparams().is_err());

        let mut odd_cond = base.clone();
        odd_cond.loop_cond_hidden_size = 3;
        assert!(odd_cond.validate_hyperparams().is_err());

        let mut bad_m0 = base.clone();
        bad_m0.ssm_n_householder = 0;
        assert!(bad_m0.validate_hyperparams().is_err());

        let mut bad_m17 = base.clone();
        bad_m17.ssm_n_householder = 17;
        assert!(bad_m17.validate_hyperparams().is_err());

        let mut bad_conv = base.clone();
        bad_conv.ssm_conv_kernel = 1;
        assert!(bad_conv.validate_hyperparams().is_err());

        let mut overflow_conv = base.clone();
        overflow_conv.ssm_d_inner = u32::MAX / 2;
        overflow_conv.ssm_dt_rank = 1;
        overflow_conv.ssm_n_householder = 4;
        assert!(overflow_conv.validate_hyperparams().is_err());

        let mut bad_rank = base.clone();
        bad_rank.loop_adapter_rank = base.hidden_dim + 1;
        assert!(bad_rank.validate_hyperparams().is_err());

        assert!(Dory2Recipe::parse_kv_cache_mode("invalid").is_err());
    }

    #[test]
    fn test_dory2_gguf_and_safetensors_hydration() {
        let kvs = [
            ("dory2.input_layer_count", GgufValue::Uint32(1)),
            ("dory2.recurrent_layer_count", GgufValue::Uint32(3)),
            ("dory2.output_layer_count", GgufValue::Uint32(1)),
            ("dory2.block_count", GgufValue::Uint32(5)),
            ("dory2.num_loops", GgufValue::Uint32(3)),
            ("dory2.layer_pattern", GgufValue::String("MM*--")),
            (
                "dory2.recurrent_kv_cache_mode",
                GgufValue::String("last_loop"),
            ),
            ("dory2.loop_conditioning.hidden_size", GgufValue::Uint32(4)),
            ("dory2.loop_conditioning.max_loops", GgufValue::Uint32(4)),
            ("dory2.loop_adapter_rank", GgufValue::Uint32(2)),
            ("dory2.loop_input_mixing", GgufValue::Bool(false)),
            (
                "dory2.attention.layer_norm_rms_epsilon",
                GgufValue::Float32(1.0e-5),
            ),
            ("dory2.attention.head_count", GgufValue::Uint32(2)),
            ("dory2.attention.head_count_kv", GgufValue::Uint32(1)),
            ("dory2.attention.key_length", GgufValue::Uint32(4)),
            ("dory2.attention.value_length", GgufValue::Uint32(4)),
            ("dory2.feed_forward_length", GgufValue::Uint32(16)),
            ("dory2.vocab_size", GgufValue::Uint32(32)),
            ("dory2.ssm.conv_kernel", GgufValue::Uint32(4)),
            ("dory2.ssm.inner_size", GgufValue::Uint32(8)),
            ("dory2.ssm.state_size", GgufValue::Uint32(4)),
            ("dory2.ssm.time_step_rank", GgufValue::Uint32(4)),
            ("dory2.ssm.group_count", GgufValue::Uint32(2)),
            ("dory2.ssm.householder_count", GgufValue::Uint32(3)),
        ];
        let bytes = create_synthetic_gguf_v3_with_kvs(
            "dory2",
            8,
            &kvs,
            &[("blk.0.attn_q.weight", QuantType::F32, &[8, 8])],
        );
        let gguf = GgufFile::parse(&bytes).unwrap();
        let hydrated = Dory2Recipe::from_gguf(&gguf).unwrap();
        assert_eq!(hydrated.n_loops, 3);
        assert_eq!(hydrated.kv_cache_mode, DoryKvCacheMode::LastLoop);
        assert_eq!(hydrated.layer_pattern, "MM*--");
        assert!(!hydrated.loop_input_mixing);
        assert_eq!(hydrated.vocab_size, 32);

        let cfg = r#"{
            "model_type": "dory2",
            "hidden_act": "relu2",
            "n_input_layers": 1,
            "n_recurrent_layers": 3,
            "n_output_layers": 1,
            "n_recurrent_loops": 2,
            "layer_types": ["linear_attention", "linear_attention", "full_attention", "mlp", "mlp"],
            "recurrent_kv_cache_mode": "last_loop",
            "hidden_size": 8,
            "intermediate_size": 16,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 4,
            "vocab_size": 32,
            "rms_norm_eps": 1e-5,
            "loop_conditioning_hidden_size": 4,
            "loop_conditioning_max_loops": 4,
            "loop_adapter_rank": 2,
            "loop_input_mixing": true,
            "linear_conv_kernel_dim": 4,
            "linear_num_value_heads": 4,
            "linear_value_head_dim": 2,
            "linear_num_key_heads": 2,
            "linear_key_head_dim": 4,
            "linear_num_householder": 3
        }"#;
        let from_cfg = Dory2Recipe::from_safetensors_config_json(cfg).unwrap();
        assert_eq!(from_cfg.layer_pattern, "MM*--");
        assert_eq!(from_cfg.ssm_d_inner, 8);
        assert_eq!(from_cfg.n_loops, 2);
        assert_eq!(from_cfg.kv_cache_mode, DoryKvCacheMode::LastLoop);

        // Reject wrong hidden_act.
        let bad_act = cfg.replace("\"relu2\"", "\"silu\"");
        assert!(Dory2Recipe::from_safetensors_config_json(&bad_act).is_err());

        // SafeTensors file hydration via embedded __metadata__ config_json.
        let mut norm_bytes = Vec::with_capacity(8 * 4);
        for _ in 0..8 {
            norm_bytes.extend_from_slice(&1.0_f32.to_le_bytes());
        }
        let sf_bytes = create_synthetic_safetensors(
            &[("model_type", "dory2"), ("config_json", cfg)],
            &[("model.norm.weight", QuantType::F32, &[8], &norm_bytes)],
        );
        let sf = SafeTensorsFile::parse(&sf_bytes).unwrap();
        let from_sf = Dory2Recipe::from_safetensors(&sf).unwrap();
        assert_eq!(from_sf, from_cfg);
    }

    #[test]
    fn test_sinusoidal_conditioning_and_adaptive_delta() {
        let e0 = sinusoidal_loop_embedding(0.5, 4).unwrap();
        let e1 = sinusoidal_loop_embedding(1.0, 4).unwrap();
        assert_eq!(e0.len(), 4);
        assert!((e0[0] * e0[0] + e0[2] * e0[2] - 1.0).abs() < 1.0e-5);
        assert!((e0[0] - e1[0]).abs() > 1.0e-3);
        assert!(sinusoidal_loop_embedding(0.5, 3).is_err());

        let mut state_k0 = vec![1.0_f32, -2.0];
        let cur = vec![3.0_f32, 4.0];
        let logits = vec![0.0_f32, 0.0];
        let alpha_raw = vec![0.0_f32, 0.0];
        let exit_raw = vec![0.0_f32, 0.0];
        apply_adaptive_delta_state_update(&mut state_k0, &cur, &logits, &alpha_raw, &exit_raw, 0)
            .unwrap();
        // On k=0, gate = 0 + 1 = 1 -> state moves by beta = 0.5 * ln(2).
        let beta = 0.5_f32 * 2.0_f32.ln();
        assert!((state_k0[0] - (1.0 + beta * 2.0)).abs() < 1.0e-5);

        // On k=1 with zero exit_gate_raw, gate = 0 -> state remains unchanged.
        let mut state_k1 = vec![1.0_f32, -2.0];
        apply_adaptive_delta_state_update(&mut state_k1, &cur, &logits, &alpha_raw, &exit_raw, 1)
            .unwrap();
        assert_eq!(state_k1, vec![1.0_f32, -2.0]);
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies PerLoop prefill/decode parity, single-token LastLoop equivalence, and GDP/KV slot isolation"
    )]
    fn test_dory2_prefill_vs_decode_parity_and_inline_gdp_isolation() {
        let per_loop = compact_recipe("M*-M*-M*-", 3, 3, 3, 2);
        let last_loop = per_loop
            .clone()
            .with_kv_cache_mode(DoryKvCacheMode::LastLoop);
        let weights = OwnedDory2Weights::build_for_recipe(&per_loop, false, true);
        let n_ctx = 8;
        let tokens = [1_u32, 3, 5];

        // 1. PerLoop: exact prefill-vs-token-by-token decode parity across M*-M*-M*- (n_loops = 2).
        let pl_state_len = per_loop.total_state_f32_len(n_ctx).unwrap();
        let mut pl_prefill_logits = vec![0.0_f32; per_loop.vocab_size];
        let mut pl_prefill_buf = vec![0.0_f32; pl_state_len];
        let mut pl_prefill_ctx =
            ExecutionContext::new(&tokens, n_ctx, &mut pl_prefill_logits, &mut pl_prefill_buf)
                .unwrap();
        per_loop
            .prefill_step(&mut pl_prefill_ctx, &weights)
            .unwrap();
        assert_eq!(pl_prefill_ctx.position(), 3);

        let mut pl_decode_logits = vec![0.0_f32; per_loop.vocab_size];
        let mut pl_decode_buf = vec![0.0_f32; pl_state_len];
        let mut pl_decode_ctx = ExecutionContext::new(
            &tokens[..1],
            n_ctx,
            &mut pl_decode_logits,
            &mut pl_decode_buf,
        )
        .unwrap();
        per_loop.prefill_step(&mut pl_decode_ctx, &weights).unwrap();
        for &tok in &tokens[1..] {
            pl_decode_ctx.prepare_decode(tok).unwrap();
            per_loop.decode_step(&mut pl_decode_ctx, &weights).unwrap();
        }
        assert_eq!(pl_decode_ctx.position(), 3);

        for (i, (&p, &d)) in pl_prefill_logits.iter().zip(&pl_decode_logits).enumerate() {
            assert!(
                p.is_finite() && d.is_finite() && (p - d).abs() < 1.0e-4,
                "PerLoop logit mismatch at {i}: prefill={p}, decode={d}"
            );
        }

        // 2. Single token at pos=0: LastLoop and PerLoop must match exactly.
        let ll_state_len = last_loop.total_state_f32_len(n_ctx).unwrap();
        let mut pl_one_logits = vec![0.0_f32; per_loop.vocab_size];
        let mut pl_one_buf = vec![0.0_f32; pl_state_len];
        let mut pl_one_ctx =
            ExecutionContext::new(&tokens[..1], n_ctx, &mut pl_one_logits, &mut pl_one_buf)
                .unwrap();
        per_loop.prefill_step(&mut pl_one_ctx, &weights).unwrap();

        let mut ll_one_logits = vec![0.0_f32; last_loop.vocab_size];
        let mut ll_one_buf = vec![0.0_f32; ll_state_len];
        let mut ll_one_ctx =
            ExecutionContext::new(&tokens[..1], n_ctx, &mut ll_one_logits, &mut ll_one_buf)
                .unwrap();
        last_loop.prefill_step(&mut ll_one_ctx, &weights).unwrap();
        for (i, (&a, &b)) in pl_one_logits.iter().zip(&ll_one_logits).enumerate() {
            assert!(
                (a - b).abs() < 1.0e-5,
                "single-token PerLoop vs LastLoop mismatch at {i}: {a} vs {b}"
            );
        }

        // 3. LastLoop multi-token prefill: attention KV shares recurrent '*' (3 slots vs 4),
        //    while all 4 virtual 'M' GDP [sk, sv, hv] and conv1d histories stay distinct.
        let kv_only_len = last_loop
            .kv_geometry(n_ctx)
            .unwrap()
            .required_f32_len()
            .unwrap();
        let mut ll_logits = vec![0.0_f32; last_loop.vocab_size];
        let mut ll_buf = vec![0.0_f32; ll_state_len];
        let mut ll_ctx =
            ExecutionContext::new(&tokens, n_ctx, &mut ll_logits, &mut ll_buf).unwrap();
        last_loop.prefill_step(&mut ll_ctx, &weights).unwrap();
        assert!(ll_logits.iter().all(|v| v.is_finite()));

        let conv_elems = last_loop.gdp_conv_elems_per_layer().unwrap();
        let state_elems = last_loop.gdp_state_elems_per_layer().unwrap();
        let gdp_slots = last_loop.gdp_state_layer_count().unwrap();
        assert_eq!(gdp_slots, 4);
        assert_eq!(per_loop.attention_kv_layer_count().unwrap(), 4);
        assert_eq!(last_loop.attention_kv_layer_count().unwrap(), 3);
        let state_base = kv_only_len + gdp_slots * conv_elems;
        let mut conv_slots_seen = Vec::new();
        let mut slots_seen = Vec::new();
        for slot in 0..gdp_slots {
            let conv_slice =
                &ll_buf[kv_only_len + slot * conv_elems..kv_only_len + (slot + 1) * conv_elems];
            assert!(
                conv_slice.iter().any(|&v| v.abs() > 1.0e-6),
                "GDP conv slot {slot} stayed zero"
            );
            conv_slots_seen.push(conv_slice.to_vec());
            let slice =
                &ll_buf[state_base + slot * state_elems..state_base + (slot + 1) * state_elems];
            assert!(
                slice.iter().any(|&v| v.abs() > 1.0e-6),
                "GDP slot {slot} stayed zero"
            );
            slots_seen.push(slice.to_vec());
        }
        // Recurrent virtual 'M' passes (slots 1 and 2) must diverge in both state and conv history.
        assert!(
            slots_seen[1]
                .iter()
                .zip(&slots_seen[2])
                .any(|(&a, &b)| (a - b).abs() > 1.0e-6)
        );
        assert!(
            conv_slots_seen[1]
                .iter()
                .zip(&conv_slots_seen[2])
                .any(|(&a, &b)| (a - b).abs() > 1.0e-6)
        );
        // Confirm LastLoop recurrent '*' slot 1 holds the final loop's KV (matches PerLoop slot 2, not slot 1).
        let per_loop_geom = per_loop.kv_geometry(n_ctx).unwrap();
        let last_loop_geom = last_loop.kv_geometry(n_ctx).unwrap();
        let plane = last_loop_geom.plane_len().unwrap();
        let pl_slot1_k = &pl_prefill_buf[2 * plane..3 * plane];
        let pl_slot2_k = &pl_prefill_buf[4 * plane..5 * plane];
        let ll_slot1_k = &ll_buf[2 * plane..3 * plane];
        assert_eq!(per_loop_geom.num_layers, 4);
        assert_eq!(last_loop_geom.num_layers, 3);
        assert!(
            ll_slot1_k
                .iter()
                .zip(pl_slot2_k)
                .all(|(&a, &b)| (a - b).abs() < 1.0e-5)
        );
        assert!(
            ll_slot1_k
                .iter()
                .zip(pl_slot1_k)
                .any(|(&a, &b)| (a - b).abs() > 1.0e-5)
        );
    }

    #[test]
    fn test_dory2_loop_scaling_divergence_and_hf_vs_gguf_equivalence() {
        let tokens = [2_u32, 4];
        let n_ctx = 6;
        let base_recipe = compact_recipe("M*-", 1, 1, 1, 1);
        let base_weights = OwnedDory2Weights::build_for_recipe(&base_recipe, false, false);
        let hf_weights = OwnedDory2Weights::build_for_recipe(&base_recipe, true, false);
        let mut prev_logits: Option<Vec<f32>> = None;

        for k in 1..=4 {
            let recipe = compact_recipe("M*-", 1, 1, 1, k);
            let mut logits = vec![0.0_f32; recipe.vocab_size];
            let kv_len = recipe
                .kv_geometry(n_ctx)
                .unwrap()
                .required_f32_len()
                .unwrap();
            let mut kv_only = vec![0.0_f32; kv_len];
            let mut ctx = ExecutionContext::new(&tokens, n_ctx, &mut logits, &mut kv_only).unwrap();
            recipe.prefill_step(&mut ctx, &base_weights).unwrap();
            assert!(logits.iter().all(|v| v.is_finite()));
            if let Some(ref prev) = prev_logits {
                assert!(
                    logits
                        .iter()
                        .zip(prev)
                        .any(|(&a, &b)| (a - b).abs() > 1.0e-5),
                    "loop count k={k} produced identical logits to k={}",
                    k - 1
                );
            }
            prev_logits = Some(logits);
        }

        // Verify HF SafeTensors tensor names (A_log -> -exp(A_log), 3D conv1d [cd, 1, d_conv])
        // match GGUF tensor names numerically.
        let r2 = compact_recipe("M*-", 1, 1, 1, 2);
        let st_len = r2.total_state_f32_len(n_ctx).unwrap();
        let mut g_logits = vec![0.0_f32; r2.vocab_size];
        let mut g_buf = vec![0.0_f32; st_len];
        let mut g_ctx = ExecutionContext::new(&tokens, n_ctx, &mut g_logits, &mut g_buf).unwrap();
        r2.prefill_step(&mut g_ctx, &base_weights).unwrap();

        let mut h_logits = vec![0.0_f32; r2.vocab_size];
        let mut h_buf = vec![0.0_f32; st_len];
        let mut h_ctx = ExecutionContext::new(&tokens, n_ctx, &mut h_logits, &mut h_buf).unwrap();
        r2.prefill_step(&mut h_ctx, &hf_weights).unwrap();
        for (i, (&g, &h)) in g_logits.iter().zip(&h_logits).enumerate() {
            assert!(
                (g - h).abs() < 1.0e-5,
                "GGUF vs HF mismatch at {i}: {g} vs {h}"
            );
        }

        // Verify fallback state cache decode parity (kv-only buffer without inline GDP tail).
        let kv_len = r2.kv_geometry(n_ctx).unwrap().required_f32_len().unwrap();
        let mut fb_logits = vec![0.0_f32; r2.vocab_size];
        let mut fb_kv = vec![0.0_f32; kv_len];
        let mut fb_ctx =
            ExecutionContext::new(&tokens[..1], n_ctx, &mut fb_logits, &mut fb_kv).unwrap();
        r2.prefill_step(&mut fb_ctx, &base_weights).unwrap();
        fb_ctx.prepare_decode(tokens[1]).unwrap();
        r2.decode_step(&mut fb_ctx, &base_weights).unwrap();
        for (i, (&p, &d)) in g_logits.iter().zip(&fb_logits).enumerate() {
            assert!(
                (p - d).abs() < 1.0e-4,
                "inline vs fallback mismatch at {i}: {p} vs {d}"
            );
        }

        // Verify tied embedding fallback when output.weight is absent, and explicit physical cache.
        let mut tied = OwnedDory2Weights::build_for_recipe(&base_recipe, false, false);
        tied.tensors.remove("output.weight");
        let attached = r2.build_physical_cache(&tied).unwrap();
        assert_eq!(attached.physical_layer_count(), 3);
        let tied_recipe = r2.with_physical_cache(attached);
        let mut t_logits = vec![0.0_f32; tied_recipe.vocab_size];
        let mut t_buf = vec![0.0_f32; st_len];
        let mut t_ctx = ExecutionContext::new(&tokens, n_ctx, &mut t_logits, &mut t_buf).unwrap();
        tied_recipe.prefill_step(&mut t_ctx, &tied).unwrap();
        assert!(t_logits.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn test_dory2_q8_0_direct_streaming_and_per_loop_vs_last_loop_kv() {
        let mut recipe = compact_recipe("M*-", 1, 1, 1, 2);
        recipe.hidden_dim = 32;
        recipe.ffn_dim = 32;
        recipe.num_heads = 2;
        recipe.num_kv_heads = 1;
        recipe.head_dim = 16;
        recipe.loop_cond_hidden_size = 4;
        recipe.loop_adapter_rank = 4;
        recipe.ssm_d_inner = 32;
        recipe.ssm_d_state = 4;
        recipe.ssm_dt_rank = 8;
        recipe.ssm_n_group = 2;
        recipe.ssm_n_householder = 2;

        // Encode 2D weight matrix as Q8_0 (34 bytes per 32-element block) to verify streaming path.
        let mut w = OwnedDory2Weights::build_for_recipe(&recipe, false, false);
        let q8_block_bytes = 34_usize;
        let q8_bytes = q8_block_bytes * 32;
        let mut raw = vec![0_u8; q8_bytes];
        for row in 0..32 {
            let off = row * q8_block_bytes;
            // f16 scale = 0.0625 (0x2C00)
            raw[off..off + 2].copy_from_slice(&0x2C00_u16.to_le_bytes());
            for j in 0..32 {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "modulo 15 fits safely in i8"
                )]
                let q = (((row * 7 + j * 3) % 15) as i8) - 7;
                raw[off + 2 + j] = q.to_le_bytes()[0];
            }
        }
        w.tensors.insert(
            "blk.2.ffn_up.weight".to_owned(),
            (QuantType::Q8_0, vec![32, 32], raw),
        );

        let tokens = [1_u32, 2];
        let n_ctx = 4;
        let mut logits = vec![0.0_f32; recipe.vocab_size];
        let mut state = vec![0.0_f32; recipe.total_state_f32_len(n_ctx).unwrap()];
        let mut ctx = ExecutionContext::new(&tokens, n_ctx, &mut logits, &mut state).unwrap();
        recipe.prefill_step(&mut ctx, &w).unwrap();
        assert!(logits.iter().all(|v| v.is_finite()));
        assert!(logits.iter().any(|&v| v.abs() > 1.0e-6));

        // Verify PerLoop allocates distinct attention KV slots vs LastLoop sharing them.
        let per_loop = compact_recipe("M*-M*-M*-", 3, 3, 3, 2);
        let last_loop = per_loop
            .clone()
            .with_kv_cache_mode(DoryKvCacheMode::LastLoop);
        assert!(
            per_loop
                .kv_geometry(n_ctx)
                .unwrap()
                .required_f32_len()
                .unwrap()
                > last_loop
                    .kv_geometry(n_ctx)
                    .unwrap()
                    .required_f32_len()
                    .unwrap()
        );
        assert_eq!(
            per_loop.gdp_state_f32_len().unwrap(),
            last_loop.gdp_state_f32_len().unwrap()
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies Dory2Recipe NVFP4/MXFP8 prefill/decode parity, global_scale effect, and fail-closed rejection"
    )]
    fn test_dory2_nvfp4_mxfp8_streaming_and_non_finite_scale_rejection() {
        assert!(Dory2Recipe::is_supported_quant(QuantType::NVFP4));
        assert!(Dory2Recipe::is_supported_quant(QuantType::MXFP8));
        assert!(!Dory2Recipe::is_supported_quant(QuantType::MXFP4));

        let mut recipe = compact_recipe("M*-", 1, 1, 1, 2);
        recipe.hidden_dim = 32;
        recipe.ffn_dim = 32;
        recipe.num_heads = 2;
        recipe.num_kv_heads = 1;
        recipe.head_dim = 16;
        recipe.loop_cond_hidden_size = 4;
        recipe.loop_adapter_rank = 4;
        recipe.ssm_d_inner = 32;
        recipe.ssm_d_state = 4;
        recipe.ssm_dt_rank = 8;
        recipe.ssm_n_group = 2;
        recipe.ssm_n_householder = 2;

        let make_nvfp4 = |rows: usize, cols: usize, scale: u8| -> Vec<u8> {
            let mut raw = Vec::with_capacity(rows * (cols / 16) * 9);
            for r in 0..rows {
                for b in 0..(cols / 16) {
                    raw.push(scale);
                    for i in 0..8 {
                        let lo = u8::try_from((r + b + i + 1) % 7).expect("fits u8");
                        let hi = u8::try_from((r * 2 + b + i + 2) % 15).expect("fits u8");
                        raw.push(lo | (hi << 4));
                    }
                }
            }
            raw
        };
        let make_mxfp8 = |rows: usize, cols: usize| -> Vec<u8> {
            let mut raw = Vec::with_capacity(rows * (cols / 32) * 33);
            for r in 0..rows {
                for b in 0..(cols / 32) {
                    raw.push(126_u8);
                    for i in 0..32 {
                        raw.push(u8::try_from((r * 3 + b + i) % 30).expect("fits u8") | 0x10);
                    }
                }
            }
            raw
        };

        let mut w = OwnedDory2Weights::build_for_recipe(&recipe, false, false);
        w.tensors.insert(
            "token_embd.weight".to_owned(),
            (
                QuantType::NVFP4,
                vec![32, recipe.vocab_size],
                make_nvfp4(recipe.vocab_size, 32, 0x38),
            ),
        );
        w.tensors.insert(
            "token_embd.weight.weight_scale_2".to_owned(),
            (QuantType::F32, vec![1], 0.5_f32.to_le_bytes().to_vec()),
        );
        w.tensors.insert(
            "output.weight".to_owned(),
            (
                QuantType::MXFP8,
                vec![32, recipe.vocab_size],
                make_mxfp8(recipe.vocab_size, 32),
            ),
        );
        w.tensors.insert(
            "blk.2.ffn_up.weight".to_owned(),
            (QuantType::NVFP4, vec![32, 32], make_nvfp4(32, 32, 0x38)),
        );
        w.tensors.insert(
            "blk.2.ffn_up.weight_scale_2".to_owned(),
            (QuantType::F32, vec![1], 0.25_f32.to_le_bytes().to_vec()),
        );
        w.tensors.insert(
            "blk.2.ffn_down.weight".to_owned(),
            (QuantType::MXFP8, vec![32, 32], make_mxfp8(32, 32)),
        );

        let cache = recipe.build_physical_cache(&w).unwrap();
        let cached_recipe = recipe.clone().with_physical_cache(cache);
        let n_ctx = 4;
        let state_len = cached_recipe.total_state_f32_len(n_ctx).unwrap();

        let mut logits_pf = vec![0.0_f32; cached_recipe.vocab_size];
        let mut state_pf = vec![0.0_f32; state_len];
        let mut ctx_pf =
            ExecutionContext::new(&[1, 2], n_ctx, &mut logits_pf, &mut state_pf).unwrap();
        cached_recipe.prefill_step(&mut ctx_pf, &w).unwrap();

        let mut logits_dc = vec![0.0_f32; cached_recipe.vocab_size];
        let mut state_dc = vec![0.0_f32; state_len];
        let mut ctx_dc = ExecutionContext::new(&[1], n_ctx, &mut logits_dc, &mut state_dc).unwrap();
        cached_recipe.prefill_step(&mut ctx_dc, &w).unwrap();
        ctx_dc.prepare_decode(2).unwrap();
        cached_recipe.decode_step(&mut ctx_dc, &w).unwrap();

        assert!(logits_pf.iter().any(|&v| v.abs() > 1.0e-6));
        for (a, b) in logits_pf.iter().zip(&logits_dc) {
            assert!(a.is_finite() && b.is_finite());
            assert!(
                (a - b).abs() < 1.0e-4,
                "dory2 NVFP4/MXFP8 prefill vs decode mismatch: {a} vs {b}"
            );
        }

        // Verify global_scale actually influences logits (vs scale 1.0).
        let mut w_unscaled = w;
        w_unscaled.tensors.remove("blk.2.ffn_up.weight_scale_2");
        let cache_u = recipe.build_physical_cache(&w_unscaled).unwrap();
        let recipe_u = recipe.clone().with_physical_cache(cache_u);
        let mut logits_u = vec![0.0_f32; recipe_u.vocab_size];
        let mut state_u = vec![0.0_f32; state_len];
        let mut ctx_u = ExecutionContext::new(&[1, 2], n_ctx, &mut logits_u, &mut state_u).unwrap();
        recipe_u.prefill_step(&mut ctx_u, &w_unscaled).unwrap();
        assert_ne!(logits_pf, logits_u);

        // Non-finite weight_scale_2 fails closed during cache build / validation.
        w_unscaled.tensors.insert(
            "blk.2.ffn_up.weight_scale_2".to_owned(),
            (QuantType::F32, vec![1], f32::NAN.to_le_bytes().to_vec()),
        );
        assert!(recipe.build_physical_cache(&w_unscaled).is_err());
    }

    #[test]
    fn test_dory2_4d_singleton_shapes_and_inline_gdp_reset() {
        let bytes_2d = vec![0_u8; 8 * 4 * 4];
        let tv_4d = TensorView::from_bytes(
            "token_embd.weight",
            QuantType::F32,
            &[4, 8, 1, 1],
            0,
            &bytes_2d,
        )
        .unwrap();
        assert_eq!(quant::resolve_2d_dims(&tv_4d, 4).unwrap(), (8, 4));
        quant::validate_2d_dims(&tv_4d, 8, 4).unwrap();

        let bad_bytes = vec![0_u8; 4 * 8 * 2 * 4];
        let tv_bad = TensorView::from_bytes(
            "token_embd.weight",
            QuantType::F32,
            &[4, 8, 2, 1],
            0,
            &bad_bytes,
        )
        .unwrap();
        assert!(quant::resolve_2d_dims(&tv_bad, 4).is_err());

        let conv_bytes = vec![0_u8; 4 * 16 * 4];
        let conv_4d = TensorView::from_bytes(
            "blk.0.ssm_conv1d.weight",
            QuantType::F32,
            &[4, 16, 1, 1],
            0,
            &conv_bytes,
        )
        .unwrap();
        assert_eq!(load_conv1d_weights(&conv_4d, 4, 16).unwrap().len(), 64);

        let conv_bad_bytes = vec![0_u8; 4 * 16 * 2 * 4];
        let conv_bad = TensorView::from_bytes(
            "blk.0.ssm_conv1d.weight",
            QuantType::F32,
            &[4, 16, 2, 1],
            0,
            &conv_bad_bytes,
        )
        .unwrap();
        assert!(load_conv1d_weights(&conv_bad, 4, 16).is_err());

        // Verify start_pos == 0 resets inline GDP tail instead of leaking prior state.
        let recipe = compact_recipe("M*-", 1, 1, 1, 2);
        let w = OwnedDory2Weights::build_for_recipe(&recipe, false, false);
        let cache = recipe.build_physical_cache(&w).unwrap();
        let cached = recipe.with_physical_cache(cache);
        let n_ctx = 4;
        let kv_req = cached
            .kv_geometry(n_ctx)
            .unwrap()
            .required_f32_len()
            .unwrap();
        let state_len = cached.total_state_f32_len(n_ctx).unwrap();

        let mut logits_clean = vec![0.0_f32; cached.vocab_size];
        let mut state_clean = vec![0.0_f32; state_len];
        let mut ctx_clean =
            ExecutionContext::new(&[1], n_ctx, &mut logits_clean, &mut state_clean).unwrap();
        cached.prefill_step(&mut ctx_clean, &w).unwrap();

        let mut logits_dirty = vec![0.0_f32; cached.vocab_size];
        let mut state_dirty = vec![0.0_f32; state_len];
        state_dirty[kv_req..].fill(99.0_f32);
        let mut ctx_dirty =
            ExecutionContext::new(&[1], n_ctx, &mut logits_dirty, &mut state_dirty).unwrap();
        cached.prefill_step(&mut ctx_dirty, &w).unwrap();

        // Under Miri, transcendental ops introduce ~1e-7 deterministic jitter per call.
        for (a, b) in logits_clean.iter().zip(&logits_dirty) {
            assert!(
                (a - b).abs() < 1.0e-4,
                "inline GDP reset leaked prior state: {a} vs {b}"
            );
        }
        for (a, b) in state_clean.iter().zip(&state_dirty) {
            assert!(
                (a - b).abs() < 1.0e-4,
                "inline GDP state mismatch after reset: {a} vs {b}"
            );
        }
    }
}
