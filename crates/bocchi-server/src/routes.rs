use axum::extract::State;
use axum::http::StatusCode;
use axum::response::Json;
use std::sync::Arc;

use crate::types::*;

/// Application state shared across handlers
pub struct AppState {
    pub version: String,
    pub device: String,
    // TODO: Add actual pipeline, model loader, request queue
}

/// POST /v1/images/generations -- OpenAI-compatible image generation
pub async fn create_image(
    State(_state): State<Arc<AppState>>,
    Json(request): Json<CreateImageRequest>,
) -> Result<Json<ImageResponse>, (StatusCode, Json<ErrorResponse>)> {
    tracing::info!(
        prompt = %request.prompt,
        n = request.n,
        size = %request.size,
        "Image generation request"
    );

    let (_width, _height) = parse_size(&request.size).map_err(|e| {
        (
            StatusCode::BAD_REQUEST,
            Json(ErrorResponse {
                error: ErrorDetail {
                    message: e,
                    r#type: "invalid_request_error".to_string(),
                    code: Some("invalid_size".to_string()),
                },
            }),
        )
    })?;

    // TODO: Actually generate images using the pipeline
    // For now, return a placeholder response
    Err((
        StatusCode::NOT_IMPLEMENTED,
        Json(ErrorResponse {
            error: ErrorDetail {
                message: "Image generation not yet implemented. Model pipeline required."
                    .to_string(),
                r#type: "api_error".to_string(),
                code: Some("not_implemented".to_string()),
            },
        }),
    ))
}

/// POST /v1/images/edits -- OpenAI-compatible image editing
pub async fn edit_image(
    State(_state): State<Arc<AppState>>,
) -> Result<Json<ImageResponse>, (StatusCode, Json<ErrorResponse>)> {
    Err((
        StatusCode::NOT_IMPLEMENTED,
        Json(ErrorResponse {
            error: ErrorDetail {
                message: "Image editing not yet implemented.".to_string(),
                r#type: "api_error".to_string(),
                code: Some("not_implemented".to_string()),
            },
        }),
    ))
}

/// GET /bocchi/status -- Server status
pub async fn status(State(state): State<Arc<AppState>>) -> Json<StatusResponse> {
    Json(StatusResponse {
        status: "running".to_string(),
        version: state.version.clone(),
        models_loaded: vec![], // TODO: List loaded models
        device: state.device.clone(),
        queue_size: 0,
    })
}

/// GET /health -- Health check
pub async fn health() -> &'static str {
    "ok"
}

// --- RL Inference Endpoints ---

/// POST /bocchi/rl/trajectories -- Sample trajectories
pub async fn sample_trajectories(
    State(_state): State<Arc<AppState>>,
    Json(request): Json<TrajectoryRequest>,
) -> Result<Json<TrajectoryResponse>, (StatusCode, Json<ErrorResponse>)> {
    tracing::info!(
        prompt = %request.prompt,
        n = request.num_trajectories,
        "RL trajectory sampling request"
    );
    Err((
        StatusCode::NOT_IMPLEMENTED,
        Json(ErrorResponse {
            error: ErrorDetail {
                message: "RL trajectory sampling not yet implemented. Model pipeline required."
                    .to_string(),
                r#type: "api_error".to_string(),
                code: Some("not_implemented".to_string()),
            },
        }),
    ))
}

/// POST /bocchi/rl/log-probs -- Recompute log probs on existing trajectory
pub async fn recompute_log_probs(
    State(_state): State<Arc<AppState>>,
    Json(request): Json<LogProbRequest>,
) -> Result<Json<LogProbResponse>, (StatusCode, Json<ErrorResponse>)> {
    tracing::info!(
        trajectory_id = %request.trajectory_id,
        "RL log-prob recomputation request"
    );
    Err((
        StatusCode::NOT_IMPLEMENTED,
        Json(ErrorResponse {
            error: ErrorDetail {
                message: "Log-prob recomputation not yet implemented. Model pipeline required."
                    .to_string(),
                r#type: "api_error".to_string(),
                code: Some("not_implemented".to_string()),
            },
        }),
    ))
}

/// POST /bocchi/rl/denoise-to-x0 -- Denoise intermediate latent to x_0
pub async fn denoise_to_x0(
    State(_state): State<Arc<AppState>>,
    Json(request): Json<DenoiseToX0Request>,
) -> Result<Json<DenoiseToX0Response>, (StatusCode, Json<ErrorResponse>)> {
    tracing::info!(
        prompt = %request.prompt,
        timestep = request.timestep,
        "Denoise-to-x0 request"
    );
    Err((
        StatusCode::NOT_IMPLEMENTED,
        Json(ErrorResponse {
            error: ErrorDetail {
                message: "Denoise-to-x0 not yet implemented. Model pipeline required.".to_string(),
                r#type: "api_error".to_string(),
                code: Some("not_implemented".to_string()),
            },
        }),
    ))
}

/// POST /bocchi/rl/predict -- Single forward pass (noise/velocity)
pub async fn predict(
    State(_state): State<Arc<AppState>>,
    Json(request): Json<PredictRequest>,
) -> Result<Json<PredictResponse>, (StatusCode, Json<ErrorResponse>)> {
    tracing::info!(
        prompt = %request.prompt,
        timestep = request.timestep,
        mode = %request.mode,
        "Predict request"
    );
    Err((
        StatusCode::NOT_IMPLEMENTED,
        Json(ErrorResponse {
            error: ErrorDetail {
                message: "Predict not yet implemented. Model pipeline required.".to_string(),
                r#type: "api_error".to_string(),
                code: Some("not_implemented".to_string()),
            },
        }),
    ))
}

// --- Adapter Management Endpoints ---

/// POST /bocchi/adapters/load -- Load adapter
pub async fn load_adapter(
    State(_state): State<Arc<AppState>>,
    Json(request): Json<LoadAdapterRequest>,
) -> Result<Json<LoadAdapterResponse>, (StatusCode, Json<ErrorResponse>)> {
    tracing::info!(
        path = %request.path,
        adapter_type = %request.adapter_type,
        scale = request.scale,
        "Load adapter request"
    );
    Err((
        StatusCode::NOT_IMPLEMENTED,
        Json(ErrorResponse {
            error: ErrorDetail {
                message: "Adapter loading not yet implemented. Model pipeline required.".to_string(),
                r#type: "api_error".to_string(),
                code: Some("not_implemented".to_string()),
            },
        }),
    ))
}

/// POST /bocchi/adapters/unload -- Unload adapter
pub async fn unload_adapter(
    State(_state): State<Arc<AppState>>,
    Json(request): Json<UnloadAdapterRequest>,
) -> Result<Json<LoadAdapterResponse>, (StatusCode, Json<ErrorResponse>)> {
    tracing::info!(
        adapter_id = request.adapter_id,
        "Unload adapter request"
    );
    Err((
        StatusCode::NOT_IMPLEMENTED,
        Json(ErrorResponse {
            error: ErrorDetail {
                message: "Adapter unloading not yet implemented. Model pipeline required."
                    .to_string(),
                r#type: "api_error".to_string(),
                code: Some("not_implemented".to_string()),
            },
        }),
    ))
}

/// GET /bocchi/adapters -- List loaded adapters
pub async fn list_adapters(
    State(_state): State<Arc<AppState>>,
) -> Result<Json<AdapterListResponse>, (StatusCode, Json<ErrorResponse>)> {
    tracing::info!("List adapters request");
    Err((
        StatusCode::NOT_IMPLEMENTED,
        Json(ErrorResponse {
            error: ErrorDetail {
                message: "Adapter listing not yet implemented. Model pipeline required.".to_string(),
                r#type: "api_error".to_string(),
                code: Some("not_implemented".to_string()),
            },
        }),
    ))
}
