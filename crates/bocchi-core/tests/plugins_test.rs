use bocchi_core::plugins::{CacheDecision, CacheStrategy, NoCache, PluginRegistry};
use bocchi_core::CpuBackend;

#[test]
fn test_nocache_name() {
    let cache = NoCache;
    let cache: &dyn CacheStrategy<CpuBackend> = &cache;
    assert_eq!(cache.name(), "none");
}

#[test]
fn test_nocache_should_compute() {
    let mut cache = NoCache;
    let decision = CacheStrategy::<CpuBackend>::should_compute(&mut cache, 0, 10);
    assert_eq!(decision, CacheDecision::Compute);

    let decision = CacheStrategy::<CpuBackend>::should_compute(&mut cache, 5, 10);
    assert_eq!(decision, CacheDecision::Compute);
}

#[test]
fn test_nocache_load_returns_none() {
    let cache = NoCache;
    let result = CacheStrategy::<CpuBackend>::load(&cache, "layer_0_k");
    assert!(result.is_none());
}

#[test]
fn test_nocache_reset_is_noop() {
    let mut cache = NoCache;
    CacheStrategy::<CpuBackend>::reset(&mut cache);
    // Should not panic -- just a no-op.
}

#[test]
fn test_plugin_registry_new() {
    let registry = PluginRegistry::<CpuBackend>::new();
    assert!(registry.attention.is_empty());
    assert!(registry.graph_passes.is_empty());
    assert!(registry.quantizer.is_none());
    // The default cache should be NoCache.
    assert_eq!(registry.cache.name(), "none");
}

#[test]
fn test_cache_decision_compute() {
    let decision = CacheDecision::Compute;
    assert_eq!(decision, CacheDecision::Compute);
    assert_ne!(decision, CacheDecision::ReuseAll);
}

#[test]
fn test_cache_decision_reuse_all() {
    let decision = CacheDecision::ReuseAll;
    assert_eq!(decision, CacheDecision::ReuseAll);
    assert_ne!(decision, CacheDecision::Compute);
}

#[test]
fn test_cache_decision_reuse_partial() {
    let decision = CacheDecision::ReusePartial {
        layers: vec![0, 2, 5],
    };
    assert_eq!(
        decision,
        CacheDecision::ReusePartial {
            layers: vec![0, 2, 5]
        }
    );
    assert_ne!(
        decision,
        CacheDecision::ReusePartial {
            layers: vec![1, 3]
        }
    );
    assert_ne!(decision, CacheDecision::Compute);
}

#[test]
fn test_cache_decision_clone() {
    let original = CacheDecision::ReusePartial {
        layers: vec![1, 2, 3],
    };
    let cloned = original.clone();
    assert_eq!(original, cloned);
}

#[test]
fn test_cache_decision_debug() {
    let decision = CacheDecision::Compute;
    let debug_str = format!("{:?}", decision);
    assert_eq!(debug_str, "Compute");
}
