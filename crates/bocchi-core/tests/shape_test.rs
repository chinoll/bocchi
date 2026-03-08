use bocchi_core::Shape;

#[test]
fn test_shape_new() {
    let s = Shape::new(vec![2, 3, 4]);
    assert_eq!(s.dims(), &[2, 3, 4]);
    assert_eq!(s.rank(), 3);
    assert_eq!(s.num_elements(), 24);
}

#[test]
fn test_shape_strides() {
    let s = Shape::new(vec![2, 3, 4]);
    assert_eq!(s.strides(), &[12, 4, 1]);
}

#[test]
fn test_shape_broadcast_compatible() {
    let a = Shape::new(vec![2, 3, 4]);
    let b = Shape::new(vec![1, 3, 4]);
    assert!(a.broadcast_compatible(&b));

    let c = Shape::new(vec![2, 5, 4]);
    assert!(!a.broadcast_compatible(&c));
}

#[test]
fn test_shape_scalar() {
    let s = Shape::scalar();
    assert_eq!(s.rank(), 0);
    assert_eq!(s.num_elements(), 1);
}
