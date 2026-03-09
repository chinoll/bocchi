use serde::{Deserialize, Serialize};

/// OpenAI Images API - Create Image Request
#[derive(Debug, Deserialize)]
pub struct CreateImageRequest {
    pub prompt: String,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default = "default_n")]
    pub n: usize,
    #[serde(default = "default_size")]
    pub size: String,
    #[serde(default)]
    pub response_format: Option<String>, // "url" or "b64_json"
    #[serde(default)]
    pub negative_prompt: Option<String>, // bocchi extension
    #[serde(default)]
    pub num_inference_steps: Option<usize>, // bocchi extension
    #[serde(default)]
    pub guidance_scale: Option<f32>, // bocchi extension
    #[serde(default)]
    pub seed: Option<u64>, // bocchi extension
    #[serde(default)]
    pub scheduler: Option<String>, // bocchi extension
}

fn default_n() -> usize {
    1
}
fn default_size() -> String {
    "512x512".to_string()
}

/// OpenAI Images API - Image response
#[derive(Debug, Serialize)]
pub struct ImageResponse {
    pub created: u64,
    pub data: Vec<ImageData>,
}

#[derive(Debug, Serialize)]
pub struct ImageData {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub b64_json: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub revised_prompt: Option<String>,
}

/// OpenAI-compatible error response
#[derive(Debug, Serialize)]
pub struct ErrorResponse {
    pub error: ErrorDetail,
}

#[derive(Debug, Serialize)]
pub struct ErrorDetail {
    pub message: String,
    pub r#type: String,
    pub code: Option<String>,
}

/// Bocchi status endpoint response
#[derive(Debug, Serialize)]
pub struct StatusResponse {
    pub status: String,
    pub version: String,
    pub models_loaded: Vec<String>,
    pub device: String,
    pub queue_size: usize,
}

// --- RL Trajectory ---

#[derive(Debug, Deserialize)]
pub struct TrajectoryRequest {
    pub prompt: String,
    pub num_trajectories: usize,
    #[serde(default = "default_inference_steps")]
    pub num_inference_steps: usize,
    #[serde(default)]
    pub noise_strategy: String, // "independent", "shared", "perturbed"
    #[serde(default)]
    pub seed: Option<u64>,
}

fn default_inference_steps() -> usize {
    20
}

#[derive(Debug, Serialize)]
pub struct TrajectoryResponse {
    pub trajectories: Vec<TrajectorySummary>,
}

#[derive(Debug, Serialize)]
pub struct TrajectorySummary {
    pub index: usize,
    pub total_log_prob: f64,
    pub num_steps: usize,
}

// --- Log Prob ---

#[derive(Debug, Deserialize)]
pub struct LogProbRequest {
    pub trajectory_id: String,
}

#[derive(Debug, Serialize)]
pub struct LogProbResponse {
    pub log_probs: Vec<f64>,
    pub total: f64,
}

// --- Denoise to x0 ---

#[derive(Debug, Deserialize)]
pub struct DenoiseToX0Request {
    pub prompt: String,
    pub timestep: f64,
    #[serde(default)]
    pub decode: bool,
}

#[derive(Debug, Serialize)]
pub struct DenoiseToX0Response {
    pub completed: bool,
}

// --- Predict ---

#[derive(Debug, Deserialize)]
pub struct PredictRequest {
    pub prompt: String,
    pub timestep: f64,
    #[serde(default = "default_predict_mode")]
    pub mode: String, // "noise" or "velocity"
}

fn default_predict_mode() -> String {
    "noise".to_string()
}

#[derive(Debug, Serialize)]
pub struct PredictResponse {
    pub mode: String,
    pub shape: Vec<usize>,
}

// --- Adapter ---

#[derive(Debug, Deserialize)]
pub struct LoadAdapterRequest {
    pub path: String,
    pub adapter_type: String, // "lora", "loha", "lokr", "oft", "boft"
    #[serde(default = "default_adapter_scale")]
    pub scale: f32,
}

fn default_adapter_scale() -> f32 {
    1.0
}

#[derive(Debug, Serialize)]
pub struct LoadAdapterResponse {
    pub adapter_id: u64,
    pub name: String,
}

#[derive(Debug, Deserialize)]
pub struct UnloadAdapterRequest {
    pub adapter_id: u64,
}

#[derive(Debug, Serialize)]
pub struct AdapterListResponse {
    pub adapters: Vec<AdapterEntry>,
}

#[derive(Debug, Serialize)]
pub struct AdapterEntry {
    pub id: u64,
    pub name: String,
    pub adapter_type: String,
    pub scale: f32,
}

/// Parse size string like "512x512" into (width, height)
pub fn parse_size(size: &str) -> Result<(usize, usize), String> {
    let parts: Vec<&str> = size.split('x').collect();
    if parts.len() != 2 {
        return Err(format!("Invalid size format: {size}. Expected WxH"));
    }
    let w = parts[0]
        .parse::<usize>()
        .map_err(|e| format!("Invalid width: {e}"))?;
    let h = parts[1]
        .parse::<usize>()
        .map_err(|e| format!("Invalid height: {e}"))?;
    Ok((w, h))
}
