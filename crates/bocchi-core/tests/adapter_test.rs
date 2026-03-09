use bocchi_core::adapter::*;
use bocchi_core::CpuBackend;
use std::path::PathBuf;

#[test]
fn test_adapter_manager_new() {
    let manager = AdapterManager::<CpuBackend>::new();
    assert!(manager.list_adapters().is_empty());
}

#[test]
fn test_adapter_load_unload() {
    let backend = CpuBackend;
    let mut manager = AdapterManager::new();
    let config = AdapterConfig {
        adapter_type: AdapterType::LoRA,
        path: PathBuf::from("test_lora.safetensors"),
        scale: 1.0,
        dtype: None,
    };
    let id = manager.load_adapter(config, &backend).unwrap();
    assert_eq!(manager.list_adapters().len(), 1);

    manager.unload_adapter(id).unwrap();
    assert!(manager.list_adapters().is_empty());
}

#[test]
fn test_adapter_set_scale() {
    let backend = CpuBackend;
    let mut manager = AdapterManager::new();
    let config = AdapterConfig {
        adapter_type: AdapterType::LoRA,
        path: PathBuf::from("test.safetensors"),
        scale: 1.0,
        dtype: None,
    };
    let id = manager.load_adapter(config, &backend).unwrap();
    manager.set_adapter_scale(id, 0.5).unwrap();

    let adapters = manager.list_adapters();
    assert!((adapters[0].1.scale - 0.5).abs() < f32::EPSILON);
}

#[test]
fn test_adapter_multiple() {
    let backend = CpuBackend;
    let mut manager = AdapterManager::new();

    let id1 = manager
        .load_adapter(
            AdapterConfig {
                adapter_type: AdapterType::LoRA,
                path: PathBuf::from("lora1.safetensors"),
                scale: 1.0,
                dtype: None,
            },
            &backend,
        )
        .unwrap();

    let id2 = manager
        .load_adapter(
            AdapterConfig {
                adapter_type: AdapterType::LoHA,
                path: PathBuf::from("loha1.safetensors"),
                scale: 0.8,
                dtype: None,
            },
            &backend,
        )
        .unwrap();

    assert_eq!(manager.list_adapters().len(), 2);
    assert_ne!(id1, id2);
}

#[test]
fn test_adapter_unload_nonexistent() {
    let mut manager = AdapterManager::<CpuBackend>::new();
    assert!(manager.unload_adapter(AdapterId(999)).is_err());
}

#[test]
fn test_lora_weight_delta() {
    use bocchi_core::{Shape, Tensor};
    let backend = CpuBackend;

    // Create a simple LoRA weight: down=[2,3], up=[4,2], alpha=2.0, rank=2
    let down = Tensor::from_vec(vec![1.0; 6], Shape::new(vec![2, 3]), &backend).unwrap();
    let up = Tensor::from_vec(vec![1.0; 8], Shape::new(vec![4, 2]), &backend).unwrap();
    let lora = LoRAWeight {
        down,
        up,
        alpha: 2.0,
        rank: 2,
    };

    let delta = lora.compute_delta().unwrap();
    assert_eq!(delta.shape().dims(), &[4, 3]);
    // alpha/rank = 1.0, up@down = all 2.0 (each element = 1*1 + 1*1), delta = 2.0
    let vals = delta.to_vec_f32().unwrap();
    for v in &vals {
        assert!((v - 2.0).abs() < 1e-5);
    }
}

#[test]
fn test_adapter_info_name_extraction() {
    let backend = CpuBackend;
    let mut manager = AdapterManager::new();
    let config = AdapterConfig {
        adapter_type: AdapterType::LoKr,
        path: PathBuf::from("/some/path/my_adapter.safetensors"),
        scale: 0.7,
        dtype: None,
    };
    let id = manager.load_adapter(config, &backend).unwrap();
    let adapter = manager.get_adapter(id).unwrap();
    assert_eq!(adapter.info.name, "my_adapter");
    assert_eq!(adapter.info.scale, 0.7);
    assert_eq!(adapter.info.adapter_type, AdapterType::LoKr);
}

#[test]
fn test_apply_adapters_no_adapters() {
    use bocchi_core::{Shape, Tensor};
    let backend = CpuBackend;
    let manager = AdapterManager::<CpuBackend>::new();

    // With no adapters loaded, apply_adapters should return the base weight unchanged.
    let base = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], Shape::new(vec![2, 2]), &backend)
        .unwrap();
    let result = manager.apply_adapters(&base, "some_layer").unwrap();
    let vals = result.to_vec_f32().unwrap();
    assert_eq!(vals, vec![1.0, 2.0, 3.0, 4.0]);
}

#[test]
fn test_adapter_default() {
    let manager = AdapterManager::<CpuBackend>::default();
    assert!(manager.list_adapters().is_empty());
}
