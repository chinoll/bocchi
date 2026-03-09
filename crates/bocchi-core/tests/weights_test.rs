use bocchi_core::weights::SafeTensorsLoader;
use bocchi_core::{CpuBackend, DType};

#[test]
fn test_load_tensor_names() {
    use safetensors::tensor::{serialize, Dtype as StDtype, TensorView};
    use std::collections::HashMap;

    let data = vec![0u8; 24]; // 6 f32 values = 2*3*4 bytes
    let mut tensors = HashMap::new();
    tensors.insert(
        "weight".to_string(),
        TensorView::new(StDtype::F32, vec![2, 3], &data).unwrap(),
    );

    let bytes = serialize(
        tensors.iter().map(|(k, v)| (k.as_str(), v)),
        &None,
    )
    .unwrap();

    let tmp = std::env::temp_dir().join("test_weights.safetensors");
    std::fs::write(&tmp, &bytes).unwrap();

    let loader = SafeTensorsLoader::open(&tmp).unwrap();
    let names = loader.tensor_names();
    assert!(names.contains(&"weight".to_string()));

    let backend = CpuBackend;
    let (_storage, shape, dtype) = loader.load_tensor("weight", &backend).unwrap();
    assert_eq!(shape.dims(), &[2, 3]);
    assert_eq!(dtype, DType::F32);

    std::fs::remove_file(&tmp).ok();
}

#[test]
fn test_load_nonexistent_tensor() {
    use safetensors::tensor::{serialize, Dtype as StDtype, TensorView};
    use std::collections::HashMap;

    let data = vec![0u8; 12]; // 3 f32 values
    let mut tensors = HashMap::new();
    tensors.insert(
        "bias".to_string(),
        TensorView::new(StDtype::F32, vec![3], &data).unwrap(),
    );

    let bytes = serialize(
        tensors.iter().map(|(k, v)| (k.as_str(), v)),
        &None,
    )
    .unwrap();

    let tmp = std::env::temp_dir().join("test_weights_missing.safetensors");
    std::fs::write(&tmp, &bytes).unwrap();

    let loader = SafeTensorsLoader::open(&tmp).unwrap();
    let backend = CpuBackend;
    let result = loader.load_tensor("nonexistent", &backend);
    assert!(result.is_err());

    std::fs::remove_file(&tmp).ok();
}

#[test]
fn test_open_invalid_file() {
    let tmp = std::env::temp_dir().join("test_weights_invalid.safetensors");
    std::fs::write(&tmp, b"not a valid safetensors file").unwrap();

    let result = SafeTensorsLoader::open(&tmp);
    assert!(result.is_err());

    std::fs::remove_file(&tmp).ok();
}
