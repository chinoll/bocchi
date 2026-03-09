/// A single optimization pass that rewrites a compute graph.
///
/// Implementations represent specific optimizations such as operator
/// fusion, constant folding, or layout transformations.
pub trait OptimizationPass: Send + Sync {
    /// Human-readable name for the pass (e.g. `"fuse_gelu"`).
    fn name(&self) -> &str;

    /// A brief description of what this pass does.
    fn description(&self) -> &str;
}
