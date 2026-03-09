use std::marker::PhantomData;

use crate::{Backend, Result};

/// Placeholder for a compute-graph IR.
///
/// Future work will flesh this out with nodes, edges, and execution
/// semantics. For now it exists so that [`OptimizationPass`] has a
/// concrete type to operate on.
pub struct ComputeGraph<B: Backend> {
    _marker: PhantomData<B>,
}

impl<B: Backend> ComputeGraph<B> {
    /// Create an empty compute graph.
    pub fn new() -> Self {
        Self {
            _marker: PhantomData,
        }
    }
}

impl<B: Backend> Default for ComputeGraph<B> {
    fn default() -> Self {
        Self::new()
    }
}

/// A single optimization pass that rewrites a [`ComputeGraph`] in place.
pub trait OptimizationPass<B: Backend>: Send + Sync {
    /// Human-readable name for the pass (e.g. `"fuse_gelu"`).
    fn name(&self) -> &str;

    /// Apply the optimization to `graph`, mutating it in place.
    fn apply(&self, graph: &mut ComputeGraph<B>) -> Result<()>;
}

/// An ordered collection of [`OptimizationPass`] instances.
///
/// Passes are applied in registration order via [`PassRegistry::apply_all`].
pub struct PassRegistry<B: Backend> {
    passes: Vec<Box<dyn OptimizationPass<B>>>,
}

impl<B: Backend> PassRegistry<B> {
    /// Create an empty pass registry.
    pub fn new() -> Self {
        Self { passes: Vec::new() }
    }

    /// Append an optimization pass to the end of the pipeline.
    pub fn register(&mut self, pass: Box<dyn OptimizationPass<B>>) {
        self.passes.push(pass);
    }

    /// Apply every registered pass in order to the given graph.
    pub fn apply_all(&self, graph: &mut ComputeGraph<B>) -> Result<()> {
        for pass in &self.passes {
            pass.apply(graph)?;
        }
        Ok(())
    }
}

impl<B: Backend> Default for PassRegistry<B> {
    fn default() -> Self {
        Self::new()
    }
}
