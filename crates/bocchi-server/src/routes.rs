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
