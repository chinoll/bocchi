pub mod attention;
pub mod cache;
pub mod graph;
pub mod quantization;

pub use attention::{AttentionImpl, AttentionRegistry};
pub use cache::{CacheDecision, CacheStrategy};
pub use graph::{ComputeGraph, OptimizationPass, PassRegistry};
pub use quantization::{QuantScheme, QuantizedTensor, Quantizer};

use crate::Backend;

/// Central registry that aggregates all plugin subsystems.
///
/// Every inference pipeline holds a `PluginRegistry` which can be
/// populated with custom attention kernels, caching strategies,
/// graph-optimization passes, and quantisation engines.
pub struct PluginRegistry<B: Backend> {
    pub attention: AttentionRegistry<B>,
    pub cache: Box<dyn CacheStrategy<B>>,
    pub graph_passes: PassRegistry<B>,
    pub quantizer: Option<Box<dyn Quantizer<B>>>,
}

impl<B: Backend> PluginRegistry<B> {
    /// Create a registry with no plugins enabled (sensible no-op defaults).
    pub fn none() -> Self {
        Self {
            attention: AttentionRegistry::new(),
            cache: Box::new(cache::NoCache),
            graph_passes: PassRegistry::new(),
            quantizer: None,
        }
    }
}
