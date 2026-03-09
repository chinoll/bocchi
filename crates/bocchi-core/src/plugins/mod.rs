pub mod attention;
pub mod cache;
pub mod graph;
pub mod quantization;

pub use attention::AttentionImpl;
pub use cache::{CacheDecision, CacheStrategy, NoCache};
pub use graph::OptimizationPass;
pub use quantization::{QuantScheme, Quantizer};

use crate::Backend;

/// Central registry that aggregates all plugin subsystems.
///
/// Every inference pipeline holds a `PluginRegistry` which can be
/// populated with custom attention kernels, caching strategies,
/// graph-optimization passes, and quantisation engines.
pub struct PluginRegistry<B: Backend> {
    pub attention: Vec<Box<dyn AttentionImpl<B>>>,
    pub cache: Box<dyn CacheStrategy<B>>,
    pub graph_passes: Vec<Box<dyn OptimizationPass>>,
    pub quantizer: Option<Box<dyn Quantizer<B>>>,
}

impl<B: Backend> PluginRegistry<B> {
    /// Create a registry with no plugins enabled (sensible no-op defaults).
    pub fn new() -> Self {
        Self {
            attention: Vec::new(),
            cache: Box::new(NoCache),
            graph_passes: Vec::new(),
            quantizer: None,
        }
    }
}
