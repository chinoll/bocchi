/// Unique identifier for a node in the compute graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NodeId(pub u64);

/// Type of operation recorded in the graph.
#[derive(Debug, Clone, PartialEq)]
pub enum OpType {
    // Tensor creation
    Alloc { shape: Vec<usize>, dtype: String },
    // Element-wise ops
    Add,
    Sub,
    Mul,
    MulScalar { value: f64 },
    AddScalar { value: f64 },
    // Matrix ops
    MatMul,
    // Neural network ops
    Conv2d { kernel_size: usize, stride: usize, padding: usize },
    LayerNorm { eps: f64 },
    GroupNorm { num_groups: usize, eps: f64 },
    Attention { num_heads: usize },
    // Activation
    Silu,
    Gelu,
    // Shape ops
    Reshape { new_shape: Vec<usize> },
    Transpose { dim0: usize, dim1: usize },
    Cat { dim: usize },
    Chunk { chunks: usize, dim: usize },
    // Custom / fused
    Custom { name: String },
}

/// A node in the compute graph.
#[derive(Debug, Clone)]
pub struct ComputeNode {
    pub id: NodeId,
    pub op: OpType,
    pub inputs: Vec<NodeId>,
    pub output_shape: Vec<usize>,
}

impl ComputeNode {
    pub fn new(id: NodeId, op: OpType, inputs: Vec<NodeId>, output_shape: Vec<usize>) -> Self {
        Self { id, op, inputs, output_shape }
    }
}
