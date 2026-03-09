use crate::tensor::Tensor;
use crate::{Backend, Result};

/// Decision returned by [`CacheStrategy::should_compute`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CacheDecision {
    /// No cached results available — compute from scratch.
    Compute,
    /// All layers can be served from cache.
    ReuseAll,
    /// Only the specified layers need re-computation; the rest are cached.
    ReusePartial {
        /// Indices of layers that must be recomputed.
        layers: Vec<usize>,
    },
}

/// Strategy trait for KV-cache (or any intermediate-result cache).
///
/// Implementations decide when to reuse previously computed tensors and
/// manage the underlying storage.
pub trait CacheStrategy<B: Backend>: Send + Sync {
    /// Human-readable name for this caching strategy.
    fn name(&self) -> &str;

    /// Determine whether cached results can be reused for the current step.
    fn should_compute(&self, step: usize) -> CacheDecision;

    /// Store a tensor into the cache at the given layer index.
    fn store(&mut self, layer: usize, key: &str, tensor: &Tensor<B>) -> Result<()>;

    /// Load a previously stored tensor from the cache.
    fn load(&self, layer: usize, key: &str) -> Result<Option<Tensor<B>>>;

    /// Clear all cached data.
    fn reset(&mut self);
}

/// A no-op cache that always requests full computation.
///
/// This is the default used when no caching strategy is configured.
pub struct NoCache;

impl<B: Backend> CacheStrategy<B> for NoCache {
    fn name(&self) -> &str {
        "none"
    }

    fn should_compute(&self, _step: usize) -> CacheDecision {
        CacheDecision::Compute
    }

    fn store(&mut self, _layer: usize, _key: &str, _tensor: &Tensor<B>) -> Result<()> {
        Ok(())
    }

    fn load(&self, _layer: usize, _key: &str) -> Result<Option<Tensor<B>>> {
        Ok(None)
    }

    fn reset(&mut self) {}
}
