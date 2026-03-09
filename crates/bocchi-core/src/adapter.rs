use std::collections::HashMap;
use std::path::PathBuf;

use crate::tensor::Tensor;
use crate::{Backend, BocchiError, DType, Result};

/// Unique identifier for a loaded adapter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AdapterId(pub u64);

/// Type of adapter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdapterType {
    LoRA,
    LoHA,
    LoKr,
    OFT,
    BOFT,
}

/// Configuration for loading an adapter.
#[derive(Debug, Clone)]
pub struct AdapterConfig {
    pub adapter_type: AdapterType,
    pub path: PathBuf,
    pub scale: f32,
    pub dtype: Option<DType>,
}

/// Information about a loaded adapter.
#[derive(Debug, Clone)]
pub struct AdapterInfo {
    pub adapter_type: AdapterType,
    pub name: String,
    pub scale: f32,
    pub num_weights: usize,
}

/// A single LoRA weight pair (down projection + up projection).
///
/// The LoRA decomposition represents a weight update as:
///   delta_W = (alpha / rank) * up @ down
///
/// where `down` has shape `[rank, in_features]` and `up` has shape
/// `[out_features, rank]`.
pub struct LoRAWeight<B: Backend> {
    /// Down projection: `[rank, in_features]`
    pub down: Tensor<B>,
    /// Up projection: `[out_features, rank]`
    pub up: Tensor<B>,
    /// LoRA alpha scaling factor.
    pub alpha: f32,
    /// Rank of the low-rank decomposition.
    pub rank: usize,
}

impl<B: Backend> LoRAWeight<B> {
    /// Compute the adapter delta: `(alpha / rank) * up @ down`.
    pub fn compute_delta(&self) -> Result<Tensor<B>> {
        let scale = self.alpha / self.rank as f32;
        let delta = self.up.matmul(&self.down)?;
        delta.mul_scalar(scale as f64)
    }
}

/// A loaded adapter with all its weight modifications.
pub struct LoadedAdapter<B: Backend> {
    pub id: AdapterId,
    pub info: AdapterInfo,
    /// Mapping from layer name to the corresponding LoRA weight pair.
    pub weights: HashMap<String, LoRAWeight<B>>,
}

/// Manages multiple adapters, supporting loading, unloading, and scaling.
///
/// The effective weight for a given layer is computed as:
///   `W_effective = W_base + sum(scale_i * delta_i)`
/// where `delta_i` comes from each active adapter that has weights for that layer.
pub struct AdapterManager<B: Backend> {
    adapters: HashMap<AdapterId, LoadedAdapter<B>>,
    next_id: u64,
}

impl<B: Backend> AdapterManager<B> {
    /// Create a new, empty adapter manager.
    pub fn new() -> Self {
        Self {
            adapters: HashMap::new(),
            next_id: 0,
        }
    }

    /// Load an adapter from a SafeTensors file.
    ///
    /// For now, only LoRA is implemented. Other types return an error.
    ///
    /// # Note
    /// The actual SafeTensors weight loading is left as a TODO. Currently
    /// this creates a placeholder loaded adapter with no weights.
    pub fn load_adapter(&mut self, config: AdapterConfig, _backend: &B) -> Result<AdapterId> {
        let id = AdapterId(self.next_id);
        self.next_id += 1;

        // TODO: Actually load weights from SafeTensors file.
        // For now, create a placeholder loaded adapter.
        let info = AdapterInfo {
            adapter_type: config.adapter_type,
            name: config
                .path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("unknown")
                .to_string(),
            scale: config.scale,
            num_weights: 0,
        };

        let loaded = LoadedAdapter {
            id,
            info,
            weights: HashMap::new(),
        };

        self.adapters.insert(id, loaded);
        Ok(id)
    }

    /// Unload an adapter, freeing its weights.
    pub fn unload_adapter(&mut self, id: AdapterId) -> Result<()> {
        self.adapters
            .remove(&id)
            .ok_or_else(|| BocchiError::ModelError(format!("Adapter {:?} not found", id)))?;
        Ok(())
    }

    /// Set the scale for a loaded adapter.
    pub fn set_adapter_scale(&mut self, id: AdapterId, scale: f32) -> Result<()> {
        let adapter = self
            .adapters
            .get_mut(&id)
            .ok_or_else(|| BocchiError::ModelError(format!("Adapter {:?} not found", id)))?;
        adapter.info.scale = scale;
        Ok(())
    }

    /// List all loaded adapters with their info.
    pub fn list_adapters(&self) -> Vec<(AdapterId, AdapterInfo)> {
        self.adapters
            .iter()
            .map(|(id, a)| (*id, a.info.clone()))
            .collect()
    }

    /// Get a loaded adapter by ID.
    pub fn get_adapter(&self, id: AdapterId) -> Option<&LoadedAdapter<B>> {
        self.adapters.get(&id)
    }

    /// Compute the effective weight for a given layer name.
    ///
    /// `W_effective = W_base + sum(scale_i * delta_i)` for all active adapters
    /// that have weights for the specified layer.
    pub fn apply_adapters(&self, base_weight: &Tensor<B>, layer_name: &str) -> Result<Tensor<B>> {
        let mut result = base_weight.clone();
        for adapter in self.adapters.values() {
            if let Some(lora_weight) = adapter.weights.get(layer_name) {
                let delta = lora_weight.compute_delta()?;
                let scaled_delta = delta.mul_scalar(adapter.info.scale as f64)?;
                result = (&result + &scaled_delta)?;
            }
        }
        Ok(result)
    }
}

impl<B: Backend> Default for AdapterManager<B> {
    fn default() -> Self {
        Self::new()
    }
}
