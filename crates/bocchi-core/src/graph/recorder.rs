use std::sync::atomic::{AtomicU64, Ordering};
use super::node::{ComputeNode, NodeId, OpType};

static NEXT_NODE_ID: AtomicU64 = AtomicU64::new(0);

/// Records a sequence of compute operations as a graph.
///
/// The graph can later be analyzed and optimized by applying
/// `OptimizationPass` instances from the plugin system.
pub struct GraphRecorder {
    nodes: Vec<ComputeNode>,
    recording: bool,
}

impl GraphRecorder {
    pub fn new() -> Self {
        Self {
            nodes: Vec::new(),
            recording: false,
        }
    }

    /// Start recording operations.
    pub fn start_recording(&mut self) {
        self.nodes.clear();
        self.recording = true;
        NEXT_NODE_ID.store(0, Ordering::Relaxed);
    }

    /// Stop recording.
    pub fn stop_recording(&mut self) {
        self.recording = false;
    }

    /// Whether we are currently recording.
    pub fn is_recording(&self) -> bool {
        self.recording
    }

    /// Record a new operation node.
    pub fn record(&mut self, op: OpType, inputs: Vec<NodeId>, output_shape: Vec<usize>) -> NodeId {
        let id = NodeId(NEXT_NODE_ID.fetch_add(1, Ordering::Relaxed));
        let node = ComputeNode::new(id, op, inputs, output_shape);
        self.nodes.push(node);
        id
    }

    /// Get all recorded nodes.
    pub fn nodes(&self) -> &[ComputeNode] {
        &self.nodes
    }

    /// Get a node by its ID.
    pub fn get_node(&self, id: NodeId) -> Option<&ComputeNode> {
        self.nodes.iter().find(|n| n.id == id)
    }

    /// Number of recorded nodes.
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Whether the graph is empty.
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Clear all recorded nodes.
    pub fn clear(&mut self) {
        self.nodes.clear();
    }
}

impl Default for GraphRecorder {
    fn default() -> Self {
        Self::new()
    }
}
