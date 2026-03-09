use crate::tensor::Tensor;
use crate::Backend;

/// Decision returned by [`CacheStrategy::should_compute`].
#[derive(Debug, Clone, PartialEq)]
pub enum CacheDecision {
    /// No cached results available -- compute from scratch.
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
    fn should_compute(&mut self, timestep: usize, total_steps: usize) -> CacheDecision;

    /// Store a tensor into the cache under the given key.
    fn store(&mut self, key: &str, tensor: Tensor<B>);

    /// Load a previously stored tensor from the cache.
    fn load(&self, key: &str) -> Option<&Tensor<B>>;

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

    fn should_compute(&mut self, _timestep: usize, _total_steps: usize) -> CacheDecision {
        CacheDecision::Compute
    }

    fn store(&mut self, _key: &str, _tensor: Tensor<B>) {
        // no-op
    }

    fn load(&self, _key: &str) -> Option<&Tensor<B>> {
        None
    }

    fn reset(&mut self) {
        // no-op
    }
}
