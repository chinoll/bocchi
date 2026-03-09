use std::path::Path;

use clap::{Parser, Subcommand};

use bocchi_core::CpuBackend;
use bocchi_models::DiffusionModel;

#[derive(Parser)]
#[command(name = "bocchi")]
#[command(about = "Bocchi - Diffusion model inference framework")]
#[command(version)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Generate an image from a text prompt
    Generate {
        /// Text prompt for image generation
        #[arg(short, long)]
        prompt: String,

        /// Negative prompt (for CFG)
        #[arg(short, long)]
        negative_prompt: Option<String>,

        /// Output image path
        #[arg(short, long, default_value = "output.png")]
        output: String,

        /// Image width
        #[arg(long, default_value_t = 512)]
        width: usize,

        /// Image height
        #[arg(long, default_value_t = 512)]
        height: usize,

        /// Number of inference steps
        #[arg(long, default_value_t = 20)]
        steps: usize,

        /// CFG guidance scale
        #[arg(long, default_value_t = 7.5)]
        cfg_scale: f32,

        /// Random seed
        #[arg(long)]
        seed: Option<u64>,

        /// Model source: HuggingFace repo ID (e.g. "runwayml/stable-diffusion-v1-5")
        /// or local directory path
        #[arg(short, long)]
        model: String,

        /// Scheduler type
        #[arg(long, default_value = "euler")]
        scheduler: String,

        /// Device (cpu or cuda:N)
        #[arg(long, default_value = "cpu")]
        device: String,
    },

    /// Start the HTTP API server
    Serve {
        /// Host to bind to
        #[arg(long, default_value = "0.0.0.0")]
        host: String,

        /// Port to listen on
        #[arg(long, default_value_t = 8080)]
        port: u16,

        /// Model source: HuggingFace repo ID or local directory path
        #[arg(short, long)]
        model: String,

        /// Device (cpu or cuda:N)
        #[arg(long, default_value = "cpu")]
        device: String,
    },

    /// Download a model from HuggingFace Hub to local cache
    Download {
        /// HuggingFace repo ID (e.g. "runwayml/stable-diffusion-v1-5")
        repo_id: String,
    },

    /// Show information about a model
    Info {
        /// Model source: HuggingFace repo ID or local directory path
        model: String,
    },
}

/// Determine if a model string is a local path or a HuggingFace repo ID.
fn is_local_path(model: &str) -> bool {
    Path::new(model).exists()
}

fn main() {
    tracing_subscriber::fmt::init();

    let cli = Cli::parse();

    match cli.command {
        Commands::Generate {
            prompt,
            negative_prompt,
            output,
            width,
            height,
            steps,
            cfg_scale,
            seed,
            model,
            scheduler,
            device,
        } => {
            tracing::info!(
                prompt = %prompt,
                output = %output,
                width = width,
                height = height,
                steps = steps,
                cfg_scale = cfg_scale,
                model = %model,
                scheduler = %scheduler,
                device = %device,
                "Starting image generation"
            );

            if device != "cpu" {
                eprintln!("Only CPU backend is available in this build.");
                eprintln!("Use --device cpu (note: CPU backend does not support full inference yet).");
                std::process::exit(1);
            }

            let backend = CpuBackend;

            // Load model from HF or local
            eprintln!("Loading model: {model}");
            let _diffusion_model = if is_local_path(&model) {
                DiffusionModel::from_local(Path::new(&model), &backend)
            } else {
                DiffusionModel::from_pretrained(&model, &backend)
            };

            match _diffusion_model {
                Ok(_model) => {
                    eprintln!("Model loaded successfully.");
                    eprintln!("Would generate {width}x{height} image with {steps} steps");
                    eprintln!("Prompt: {prompt}");
                    if let Some(ref neg) = negative_prompt {
                        eprintln!("Negative: {neg}");
                    }
                    eprintln!("Output: {output}");
                    eprintln!("Scheduler: {scheduler}");
                    eprintln!("CFG Scale: {cfg_scale}");
                    if let Some(s) = seed {
                        eprintln!("Seed: {s}");
                    }
                    // TODO: Create scheduler, guidance, pipeline, and run generate()
                    // The CPU backend does not implement all required ops yet.
                    eprintln!("Full inference is not yet supported on CPU backend.");
                }
                Err(e) => {
                    eprintln!("Failed to load model: {e}");
                    std::process::exit(1);
                }
            }
        }

        Commands::Serve {
            host,
            port,
            model,
            device,
        } => {
            tracing::info!(
                host = %host,
                port = port,
                model = %model,
                device = %device,
                "Starting HTTP server"
            );

            // TODO: Load model, start axum server
            eprintln!("HTTP server not yet implemented.");
            eprintln!("Would serve on {host}:{port} with model {model}");
        }

        Commands::Download { repo_id } => {
            eprintln!("Downloading model: {repo_id}");
            let repo = match bocchi_models::HfModelRepo::new(&repo_id) {
                Ok(r) => r,
                Err(e) => {
                    eprintln!("Failed to connect to HuggingFace Hub: {e}");
                    std::process::exit(1);
                }
            };

            // Download key components
            let components = [
                "model_index.json",
                "text_encoder/model.safetensors",
                "unet/diffusion_pytorch_model.safetensors",
                "vae/diffusion_pytorch_model.safetensors",
                "tokenizer/vocab.json",
                "tokenizer/merges.txt",
            ];

            for file in &components {
                match repo.get(file) {
                    Ok(path) => eprintln!("  OK: {file} -> {}", path.display()),
                    Err(e) => eprintln!("  SKIP: {file} ({e})"),
                }
            }
            eprintln!("Download complete. Files are cached locally.");
        }

        Commands::Info { model } => {
            if is_local_path(&model) {
                let index_path = Path::new(&model).join("model_index.json");
                match std::fs::read_to_string(&index_path) {
                    Ok(data) => {
                        eprintln!("Model directory: {model}");
                        eprintln!("model_index.json:");
                        println!("{data}");
                    }
                    Err(e) => {
                        eprintln!("Failed to read model_index.json: {e}");
                        std::process::exit(1);
                    }
                }
            } else {
                let repo = match bocchi_models::HfModelRepo::new(&model) {
                    Ok(r) => r,
                    Err(e) => {
                        eprintln!("Failed to connect to HuggingFace Hub: {e}");
                        std::process::exit(1);
                    }
                };

                match repo.pipeline_type() {
                    Ok(pt) => {
                        eprintln!("Repository: {model}");
                        eprintln!("Pipeline type: {pt:?}");
                    }
                    Err(e) => {
                        eprintln!("Failed to detect pipeline type: {e}");
                        std::process::exit(1);
                    }
                }
            }
        }
    }
}
