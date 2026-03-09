mod routes;
mod types;

use axum::routing::{get, post};
use axum::Router;
use routes::AppState;
use std::sync::Arc;

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt::init();

    let state = Arc::new(AppState {
        version: env!("CARGO_PKG_VERSION").to_string(),
        device: "cpu".to_string(),
    });

    let app = Router::new()
        // OpenAI-compatible endpoints
        .route("/v1/images/generations", post(routes::create_image))
        .route("/v1/images/edits", post(routes::edit_image))
        // Bocchi-specific endpoints
        .route("/bocchi/status", get(routes::status))
        .route("/health", get(routes::health))
        // RL inference endpoints
        .route("/bocchi/rl/trajectories", post(routes::sample_trajectories))
        .route("/bocchi/rl/log-probs", post(routes::recompute_log_probs))
        .route("/bocchi/rl/denoise-to-x0", post(routes::denoise_to_x0))
        .route("/bocchi/rl/predict", post(routes::predict))
        // Adapter management
        .route("/bocchi/adapters/load", post(routes::load_adapter))
        .route("/bocchi/adapters/unload", post(routes::unload_adapter))
        .route("/bocchi/adapters", get(routes::list_adapters))
        .with_state(state);

    let bind_addr = "0.0.0.0:8080";
    tracing::info!("Bocchi server starting on {}", bind_addr);

    let listener = tokio::net::TcpListener::bind(bind_addr).await.unwrap();
    axum::serve(listener, app).await.unwrap();
}
