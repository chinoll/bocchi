use bocchi_core::{CpuBackend, Shape};
use bocchi_core::tensor::Tensor;

#[test]
fn save_tensor_as_png() {
    let backend = CpuBackend;
    let shape = Shape::new(vec![1, 3, 2, 3]);
    let num_pixels = 2 * 3;
    let mut data = Vec::with_capacity(3 * num_pixels);
    data.extend(std::iter::repeat(1.0f32).take(num_pixels));
    data.extend(std::iter::repeat(-1.0f32).take(num_pixels));
    data.extend(std::iter::repeat(0.0f32).take(num_pixels));
    let tensor = Tensor::from_vec(data, shape, &backend).unwrap();

    let dir = std::env::temp_dir().join("bocchi_image_utils_test");
    std::fs::create_dir_all(&dir).unwrap();
    let png_path = dir.join("test_output.png");

    bocchi_models::pipeline::image_utils::save_tensor_as_image(&tensor, &png_path).unwrap();

    assert!(png_path.exists());
    let img = image::open(&png_path).unwrap().to_rgb8();
    assert_eq!(img.width(), 3);
    assert_eq!(img.height(), 2);

    let pixel = img.get_pixel(0, 0);
    assert_eq!(pixel[0], 255);
    assert_eq!(pixel[1], 0);
    assert!((pixel[2] as i32 - 128).unsigned_abs() <= 1);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn save_tensor_as_jpeg() {
    let backend = CpuBackend;
    let shape = Shape::new(vec![1, 3, 4, 4]);
    let data = vec![0.5f32; 3 * 16];
    let tensor = Tensor::from_vec(data, shape, &backend).unwrap();

    let dir = std::env::temp_dir().join("bocchi_image_utils_test_jpg");
    std::fs::create_dir_all(&dir).unwrap();
    let jpg_path = dir.join("test_output.jpg");

    bocchi_models::pipeline::image_utils::save_tensor_as_image(&tensor, &jpg_path).unwrap();
    assert!(jpg_path.exists());
    assert!(std::fs::metadata(&jpg_path).unwrap().len() > 0);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn save_tensor_wrong_shape() {
    let backend = CpuBackend;
    let shape = Shape::new(vec![3, 4]);
    let data = vec![0.0f32; 12];
    let tensor = Tensor::from_vec(data, shape, &backend).unwrap();

    let dir = std::env::temp_dir().join("bocchi_image_utils_test_err");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("should_fail.png");

    let result = bocchi_models::pipeline::image_utils::save_tensor_as_image(&tensor, &path);
    assert!(result.is_err());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn save_tensor_wrong_channels() {
    let backend = CpuBackend;
    let shape = Shape::new(vec![1, 4, 2, 2]);
    let data = vec![0.0f32; 16];
    let tensor = Tensor::from_vec(data, shape, &backend).unwrap();

    let dir = std::env::temp_dir().join("bocchi_image_utils_test_ch");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("should_fail.png");

    let result = bocchi_models::pipeline::image_utils::save_tensor_as_image(&tensor, &path);
    assert!(result.is_err());

    let _ = std::fs::remove_dir_all(&dir);
}
