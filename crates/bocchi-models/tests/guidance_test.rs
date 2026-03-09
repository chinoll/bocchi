use bocchi_core::{CpuBackend, Shape, Tensor};
use bocchi_models::guidance::GuidanceConfig;

/// Helper: create a 1-D f32 tensor on the CPU backend.
fn tensor(data: &[f32]) -> Tensor<CpuBackend> {
    let backend = CpuBackend;
    Tensor::from_vec(data.to_vec(), Shape::new(vec![data.len()]), &backend).unwrap()
}

/// Helper: assert all elements of a tensor are approximately equal to expected values.
fn assert_tensor_eq(t: &Tensor<CpuBackend>, expected: &[f32], tol: f32) {
    let actual = t.to_vec_f32().unwrap();
    assert_eq!(
        actual.len(),
        expected.len(),
        "tensor length mismatch: got {}, expected {}",
        actual.len(),
        expected.len()
    );
    for (i, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(
            (a - e).abs() <= tol,
            "element [{}]: got {}, expected {} (tol={})",
            i,
            a,
            e,
            tol
        );
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[test]
fn test_cfg_none() {
    let cond = tensor(&[1.0, 2.0, 3.0]);
    let guidance = GuidanceConfig::None;

    let result = guidance.apply(&cond, Option::<&Tensor<CpuBackend>>::None, 0.5).unwrap();
    assert_tensor_eq(&result, &[1.0, 2.0, 3.0], 1e-6);
}

#[test]
fn test_cfg_classifier_free() {
    // cond = [2, 2], uncond = [1, 1], scale = 7.5
    // diff = [1, 1], scaled = [7.5, 7.5], result = [1, 1] + [7.5, 7.5] = [8.5, 8.5]
    let cond = tensor(&[2.0, 2.0]);
    let uncond = tensor(&[1.0, 1.0]);
    let guidance = GuidanceConfig::ClassifierFree { scale: 7.5 };

    let result = guidance.apply(&cond, Some(&uncond), 0.5).unwrap();
    assert_tensor_eq(&result, &[8.5, 8.5], 1e-5);
}

#[test]
fn test_cfg_classifier_free_identity() {
    // With scale=1.0, output should equal the conditional prediction.
    // output = uncond + 1.0 * (cond - uncond) = cond
    let cond = tensor(&[3.0, 5.0, 7.0]);
    let uncond = tensor(&[1.0, 2.0, 3.0]);
    let guidance = GuidanceConfig::ClassifierFree { scale: 1.0 };

    let result = guidance.apply(&cond, Some(&uncond), 0.0).unwrap();
    assert_tensor_eq(&result, &[3.0, 5.0, 7.0], 1e-6);
}

#[test]
fn test_cfg_dynamic() {
    // scale_fn returns 2.0 for timestep < 0.5, and 10.0 otherwise
    let cond = tensor(&[2.0, 2.0]);
    let uncond = tensor(&[1.0, 1.0]);
    let guidance = GuidanceConfig::Dynamic {
        scale_fn: Box::new(|t| if t < 0.5 { 2.0 } else { 10.0 }),
    };

    // timestep = 0.3 => scale = 2.0
    // diff = [1, 1], scaled = [2, 2], result = [1, 1] + [2, 2] = [3, 3]
    let result_low = guidance.apply(&cond, Some(&uncond), 0.3).unwrap();
    assert_tensor_eq(&result_low, &[3.0, 3.0], 1e-6);

    // timestep = 0.7 => scale = 10.0
    // diff = [1, 1], scaled = [10, 10], result = [1, 1] + [10, 10] = [11, 11]
    let result_high = guidance.apply(&cond, Some(&uncond), 0.7).unwrap();
    assert_tensor_eq(&result_high, &[11.0, 11.0], 1e-6);
}

#[test]
fn test_cfg_rescaled() {
    // cond = [4, 4], uncond = [2, 2], scale = 3.0, rescale_factor = 0.5
    // diff = [2, 2]
    // cfg_result = [2, 2] + 3.0 * [2, 2] = [2, 2] + [6, 6] = [8, 8]
    // output = 0.5 * [4, 4] + 0.5 * [8, 8] = [2, 2] + [4, 4] = [6, 6]
    let cond = tensor(&[4.0, 4.0]);
    let uncond = tensor(&[2.0, 2.0]);
    let guidance = GuidanceConfig::Rescaled {
        scale: 3.0,
        rescale_factor: 0.5,
    };

    let result = guidance.apply(&cond, Some(&uncond), 0.5).unwrap();
    assert_tensor_eq(&result, &[6.0, 6.0], 1e-5);
}

#[test]
fn test_cfg_rescaled_zero_factor() {
    // rescale_factor = 0.0 should behave exactly like standard CFG
    let cond = tensor(&[2.0, 2.0]);
    let uncond = tensor(&[1.0, 1.0]);

    let standard = GuidanceConfig::ClassifierFree { scale: 7.5 };
    let rescaled = GuidanceConfig::Rescaled {
        scale: 7.5,
        rescale_factor: 0.0,
    };

    let result_std = standard.apply(&cond, Some(&uncond), 0.0).unwrap();
    let result_rsc = rescaled.apply(&cond, Some(&uncond), 0.0).unwrap();

    let v_std = result_std.to_vec_f32().unwrap();
    let v_rsc = result_rsc.to_vec_f32().unwrap();
    for (a, b) in v_std.iter().zip(v_rsc.iter()) {
        assert!((a - b).abs() < 1e-5, "rescale_factor=0 should match standard CFG");
    }
}

#[test]
fn test_cfg_perp_neg() {
    // cond = [3, 3], uncond = [1, 1], scale = 2.0, neg_scale = 0.5
    // diff = [2, 2]
    // cfg_result = [1, 1] + 2.0 * [2, 2] = [1, 1] + [4, 4] = [5, 5]
    // neg_component = 0.5 * [1, 1] = [0.5, 0.5]
    // result = [5, 5] - [0.5, 0.5] = [4.5, 4.5]
    let cond = tensor(&[3.0, 3.0]);
    let uncond = tensor(&[1.0, 1.0]);
    let guidance = GuidanceConfig::PerpNeg {
        scale: 2.0,
        neg_scale: 0.5,
    };

    let result = guidance.apply(&cond, Some(&uncond), 0.5).unwrap();
    assert_tensor_eq(&result, &[4.5, 4.5], 1e-5);
}

#[test]
fn test_cfg_needs_uncond() {
    assert!(!GuidanceConfig::None.needs_uncond());

    assert!(GuidanceConfig::ClassifierFree { scale: 7.5 }.needs_uncond());

    assert!(
        GuidanceConfig::Dynamic {
            scale_fn: Box::new(|_| 1.0),
        }
        .needs_uncond()
    );

    assert!(
        GuidanceConfig::Rescaled {
            scale: 7.5,
            rescale_factor: 0.7,
        }
        .needs_uncond()
    );

    assert!(
        GuidanceConfig::PerpNeg {
            scale: 7.5,
            neg_scale: 1.0,
        }
        .needs_uncond()
    );
}
