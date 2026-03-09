use bocchi_core::nn::{Linear, Module, GELU, SiLU};
use bocchi_core::{CpuBackend, Shape, Tensor};

#[test]
fn test_linear_forward() {
    let backend = CpuBackend;
    let weight = Tensor::from_vec(
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        Shape::new(vec![2, 3]),
        &backend,
    )
    .unwrap();
    let linear = Linear::new(weight, None);
    let input = Tensor::from_vec(vec![1.0, 1.0, 1.0], Shape::new(vec![1, 3]), &backend).unwrap();
    let output = linear.forward(&input).unwrap();
    assert_eq!(output.shape().dims(), &[1, 2]);
    let result = output.to_vec_f32().unwrap();
    assert_eq!(result, vec![6.0, 15.0]);
}

#[test]
fn test_linear_with_bias() {
    let backend = CpuBackend;
    let weight = Tensor::from_vec(
        vec![1.0, 0.0, 0.0, 1.0],
        Shape::new(vec![2, 2]),
        &backend,
    )
    .unwrap();
    let bias =
        Tensor::from_vec(vec![10.0, 20.0], Shape::new(vec![2]), &backend).unwrap();
    let linear = Linear::new(weight, Some(bias));
    let input = Tensor::from_vec(vec![3.0, 4.0], Shape::new(vec![1, 2]), &backend).unwrap();
    let output = linear.forward(&input).unwrap();
    let result = output.to_vec_f32().unwrap();
    assert_eq!(result, vec![13.0, 24.0]);
}

#[test]
fn test_linear_batch() {
    let backend = CpuBackend;
    // weight [2, 3]: two output features, three input features
    let weight = Tensor::from_vec(
        vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        Shape::new(vec![2, 3]),
        &backend,
    )
    .unwrap();
    let bias =
        Tensor::from_vec(vec![1.0, 2.0], Shape::new(vec![2]), &backend).unwrap();
    let linear = Linear::new(weight, Some(bias));

    // batch of 2
    let input = Tensor::from_vec(
        vec![10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
        Shape::new(vec![2, 3]),
        &backend,
    )
    .unwrap();
    let output = linear.forward(&input).unwrap();
    assert_eq!(output.shape().dims(), &[2, 2]);
    let result = output.to_vec_f32().unwrap();
    // row0: [10*1+20*0+30*0+1, 10*0+20*1+30*0+2] = [11, 22]
    // row1: [40*1+50*0+60*0+1, 40*0+50*1+60*0+2] = [41, 52]
    assert_eq!(result, vec![11.0, 22.0, 41.0, 52.0]);
}

#[test]
fn test_silu_activation() {
    let backend = CpuBackend;
    let input =
        Tensor::from_vec(vec![0.0, 1.0, -1.0], Shape::new(vec![1, 3]), &backend).unwrap();
    let silu = SiLU;
    let output = silu.forward(&input).unwrap();
    let result = output.to_vec_f32().unwrap();
    // silu(0) = 0, silu(1) = 1 * sigmoid(1), silu(-1) = -1 * sigmoid(-1)
    let expected_1 = 1.0 / (1.0 + (-1.0f32).exp());
    let expected_neg1 = -1.0 / (1.0 + 1.0f32.exp());
    assert!((result[0] - 0.0).abs() < 1e-6);
    assert!((result[1] - expected_1).abs() < 1e-6);
    assert!((result[2] - expected_neg1).abs() < 1e-6);
}

#[test]
fn test_gelu_activation() {
    let backend = CpuBackend;
    let input =
        Tensor::from_vec(vec![0.0, 1.0, -1.0], Shape::new(vec![1, 3]), &backend).unwrap();
    let gelu = GELU;
    let output = gelu.forward(&input).unwrap();
    let result = output.to_vec_f32().unwrap();
    // gelu(0) = 0
    assert!((result[0] - 0.0).abs() < 1e-6);
    // gelu(1) ≈ 0.8412
    assert!((result[1] - 0.8412).abs() < 0.01);
    // gelu(-1) ≈ -0.1588
    assert!((result[2] - (-0.1588)).abs() < 0.01);
}
