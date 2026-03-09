use bocchi_core::{CpuBackend, DType, Shape, Tensor};

#[test]
fn test_tensor_from_vec() {
    let backend = CpuBackend;
    let t = Tensor::from_vec(
        vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0],
        Shape::new(vec![2, 3]),
        &backend,
    )
    .unwrap();
    assert_eq!(t.shape().dims(), &[2, 3]);
    assert_eq!(t.dtype(), DType::F32);
    assert_eq!(t.rank(), 2);
    assert_eq!(t.num_elements(), 6);
}

#[test]
fn test_tensor_add() {
    let backend = CpuBackend;
    let a = Tensor::from_vec(vec![1.0f32, 2.0, 3.0], Shape::new(vec![3]), &backend).unwrap();
    let b = Tensor::from_vec(vec![4.0f32, 5.0, 6.0], Shape::new(vec![3]), &backend).unwrap();
    let c = (&a + &b).unwrap();
    let result = c.to_vec_f32().unwrap();
    assert_eq!(result, vec![5.0, 7.0, 9.0]);
}

#[test]
fn test_tensor_matmul() {
    let backend = CpuBackend;
    let a = Tensor::from_vec(
        vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0],
        Shape::new(vec![2, 3]),
        &backend,
    )
    .unwrap();
    let b = Tensor::from_vec(
        vec![7.0f32, 8.0, 9.0, 10.0, 11.0, 12.0],
        Shape::new(vec![3, 2]),
        &backend,
    )
    .unwrap();
    let c = a.matmul(&b).unwrap();
    assert_eq!(c.shape().dims(), &[2, 2]);
    let result = c.to_vec_f32().unwrap();
    assert_eq!(result, vec![58.0, 64.0, 139.0, 154.0]);
}

#[test]
fn test_tensor_mul_scalar() {
    let backend = CpuBackend;
    let a = Tensor::from_vec(vec![1.0f32, 2.0, 3.0], Shape::new(vec![3]), &backend).unwrap();
    let b = a.mul_scalar(2.0).unwrap();
    let result = b.to_vec_f32().unwrap();
    assert_eq!(result, vec![2.0, 4.0, 6.0]);
}
