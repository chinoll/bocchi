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
