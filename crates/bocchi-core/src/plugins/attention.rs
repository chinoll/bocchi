use std::collections::HashMap;

use crate::{Backend, DType, Result, Shape};

/// Trait for pluggable attention implementations.
///
/// Different hardware targets and model architectures benefit from
/// specialised attention kernels (e.g. Flash-Attention, PagedAttention,
/// ring attention). Implementations of this trait encapsulate a single
/// strategy and can be registered by name in [`AttentionRegistry`].
pub trait AttentionImpl<B: Backend>: Send + Sync {
    /// Human-readable name for this implementation (e.g. `"flash_v2"`).
    fn name(&self) -> &str;

    /// The set of data types this implementation supports.
    fn supported_dtypes(&self) -> &[DType];

    /// Execute the attention forward pass.
    ///
    /// # Arguments
    /// * `q`, `q_shape` – query tensor storage and shape
    /// * `k`, `k_shape` – key tensor storage and shape
    /// * `v`, `v_shape` – value tensor storage and shape
    /// * `mask`         – optional attention mask storage
    /// * `scale`        – scaling factor (typically `1 / sqrt(d_k)`)
    /// * `backend`      – the active backend reference
    fn forward(
        &self,
        q: &B::Storage,
        q_shape: &Shape,
        k: &B::Storage,
        k_shape: &Shape,
        v: &B::Storage,
        v_shape: &Shape,
        mask: Option<&B::Storage>,
        scale: f32,
        backend: &B,
    ) -> Result<B::Storage>;
}

/// A named registry of [`AttentionImpl`] instances.
///
/// Allows runtime selection of the attention strategy by name, and
/// supports a configurable default.
pub struct AttentionRegistry<B: Backend> {
    impls: HashMap<String, Box<dyn AttentionImpl<B>>>,
    default: Option<String>,
}

impl<B: Backend> AttentionRegistry<B> {
    /// Create an empty registry with no default.
    pub fn new() -> Self {
        Self {
            impls: HashMap::new(),
            default: None,
        }
    }

    /// Register an attention implementation under its [`AttentionImpl::name`].
    pub fn register(&mut self, imp: Box<dyn AttentionImpl<B>>) {
        let name = imp.name().to_string();
        self.impls.insert(name, imp);
    }

    /// Look up an implementation by name.
    pub fn get(&self, name: &str) -> Option<&dyn AttentionImpl<B>> {
        self.impls.get(name).map(|b| b.as_ref())
    }

    /// Return the current default implementation, if one has been set.
    pub fn get_default(&self) -> Option<&dyn AttentionImpl<B>> {
        self.default
            .as_deref()
            .and_then(|name| self.get(name))
    }

    /// Set the default implementation by name.
    ///
    /// The name must correspond to an already-registered implementation;
    /// otherwise it is silently stored and `get_default` will return `None`
    /// until a matching implementation is registered.
    pub fn set_default(&mut self, name: impl Into<String>) {
        self.default = Some(name.into());
    }
}

impl<B: Backend> Default for AttentionRegistry<B> {
    fn default() -> Self {
        Self::new()
    }
}
