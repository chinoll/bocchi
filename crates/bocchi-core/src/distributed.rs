use crate::{DType, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NodeId(pub usize);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DeviceId {
    pub node: NodeId,
    pub local: usize,
}

#[derive(Debug, Clone, Copy)]
pub enum ReduceOp {
    Sum,
    Mean,
    Max,
    Min,
}

#[derive(Debug, Clone, Copy)]
pub enum SplitAxis {
    ColWise,
    RowWise,
}

#[derive(Debug, Clone)]
pub enum ParallelismStrategy {
    Single,
    Data { replicas: usize },
    Tensor { tp_size: usize, split_axis: SplitAxis },
    Pipeline { pp_size: usize, num_micro_batches: usize },
    Context { cp_size: usize },
    Hybrid { dp: usize, tp: usize, pp: usize, cp: usize },
}

pub trait CommBackend: Send + Sync {
    fn all_reduce(&self, data: &mut [u8], dtype: DType, op: ReduceOp) -> Result<()>;
    fn all_gather(&self, send: &[u8], recv: &mut [u8], dtype: DType) -> Result<()>;
    fn send(&self, data: &[u8], dst: DeviceId) -> Result<()>;
    fn recv(&self, buf: &mut [u8], src: DeviceId) -> Result<()>;
    fn broadcast(&self, data: &mut [u8], root: usize) -> Result<()>;
    fn barrier(&self) -> Result<()>;
    fn rank(&self) -> usize;
    fn world_size(&self) -> usize;
}

pub struct ProcessGroup {
    pub rank: usize,
    pub world_size: usize,
    pub comm: Box<dyn CommBackend>,
}

pub struct ParallelContext {
    pub world: ProcessGroup,
    pub dp_group: Option<ProcessGroup>,
    pub tp_group: Option<ProcessGroup>,
    pub pp_group: Option<ProcessGroup>,
    pub cp_group: Option<ProcessGroup>,
    pub strategy: ParallelismStrategy,
}

impl ParallelContext {
    /// Trivial context for single-device execution.
    pub fn single() -> Self {
        Self {
            world: ProcessGroup {
                rank: 0,
                world_size: 1,
                comm: Box::new(NoopComm),
            },
            dp_group: None,
            tp_group: None,
            pp_group: None,
            cp_group: None,
            strategy: ParallelismStrategy::Single,
        }
    }
}

/// No-op communicator for single-device mode.
struct NoopComm;

impl CommBackend for NoopComm {
    fn all_reduce(&self, _data: &mut [u8], _dtype: DType, _op: ReduceOp) -> Result<()> { Ok(()) }
    fn all_gather(&self, send: &[u8], recv: &mut [u8], _dtype: DType) -> Result<()> {
        recv[..send.len()].copy_from_slice(send);
        Ok(())
    }
    fn send(&self, _data: &[u8], _dst: DeviceId) -> Result<()> { Ok(()) }
    fn recv(&self, _buf: &mut [u8], _src: DeviceId) -> Result<()> { Ok(()) }
    fn broadcast(&self, _data: &mut [u8], _root: usize) -> Result<()> { Ok(()) }
    fn barrier(&self) -> Result<()> { Ok(()) }
    fn rank(&self) -> usize { 0 }
    fn world_size(&self) -> usize { 1 }
}
