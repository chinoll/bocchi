use bocchi_core::graph::{GraphRecorder, NodeId, OpType, ComputeNode};

#[test]
fn test_graph_recorder_new() {
    let recorder = GraphRecorder::new();
    assert!(!recorder.is_recording());
    assert!(recorder.is_empty());
    assert_eq!(recorder.len(), 0);
}

#[test]
fn test_graph_recorder_start_stop() {
    let mut recorder = GraphRecorder::new();
    recorder.start_recording();
    assert!(recorder.is_recording());
    recorder.stop_recording();
    assert!(!recorder.is_recording());
}

#[test]
fn test_graph_recorder_record_ops() {
    let mut recorder = GraphRecorder::new();
    recorder.start_recording();

    let alloc_id = recorder.record(
        OpType::Alloc { shape: vec![1, 4, 64, 64], dtype: "f32".to_string() },
        vec![],
        vec![1, 4, 64, 64],
    );

    let alloc_id2 = recorder.record(
        OpType::Alloc { shape: vec![1, 4, 64, 64], dtype: "f32".to_string() },
        vec![],
        vec![1, 4, 64, 64],
    );

    let add_id = recorder.record(
        OpType::Add,
        vec![alloc_id, alloc_id2],
        vec![1, 4, 64, 64],
    );

    assert_eq!(recorder.len(), 3);

    let add_node = recorder.get_node(add_id).unwrap();
    assert_eq!(add_node.inputs.len(), 2);
    assert_eq!(add_node.op, OpType::Add);
}

#[test]
fn test_graph_recorder_clear() {
    let mut recorder = GraphRecorder::new();
    recorder.start_recording();
    recorder.record(OpType::Add, vec![], vec![1]);
    assert_eq!(recorder.len(), 1);
    recorder.clear();
    assert!(recorder.is_empty());
}

#[test]
fn test_compute_node_creation() {
    let node = ComputeNode::new(
        NodeId(0),
        OpType::MatMul,
        vec![NodeId(1), NodeId(2)],
        vec![4, 4],
    );
    assert_eq!(node.id, NodeId(0));
    assert_eq!(node.inputs.len(), 2);
    assert_eq!(node.output_shape, vec![4, 4]);
}

#[test]
fn test_op_types() {
    let ops = vec![
        OpType::Add,
        OpType::Sub,
        OpType::Mul,
        OpType::MulScalar { value: 2.0 },
        OpType::MatMul,
        OpType::Conv2d { kernel_size: 3, stride: 1, padding: 1 },
        OpType::LayerNorm { eps: 1e-5 },
        OpType::GroupNorm { num_groups: 32, eps: 1e-5 },
        OpType::Attention { num_heads: 8 },
        OpType::Silu,
        OpType::Gelu,
        OpType::Reshape { new_shape: vec![1, 768] },
        OpType::Custom { name: "fused_op".to_string() },
    ];
    assert_eq!(ops.len(), 13);
}

#[test]
fn test_default_recorder() {
    let recorder = GraphRecorder::default();
    assert!(!recorder.is_recording());
    assert!(recorder.is_empty());
}
