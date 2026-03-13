use std::path::Path;

use clap::{Parser, Subcommand};

use bocchi_core::Backend;
use bocchi_core::CpuBackend;
use bocchi_models::guidance::GuidanceConfig;
use bocchi_models::model::GenerateParams;
use bocchi_models::schedulers::{
    DDIMScheduler, DDPMScheduler, DPMSolverPPScheduler, EulerDiscreteScheduler,
    FlowMatchEulerScheduler, Scheduler, SchedulerConfig,
};
use bocchi_models::DiffusionModel;

#[cfg(feature = "cuda")]
use bocchi_backend_cuda::CudaBackend;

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

        /// Scheduler type (euler, ddim, ddpm, dpm, flow_match)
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

/// Parse a device string like "cuda:0" into a device ID.
fn parse_cuda_device(device: &str) -> Result<usize, String> {
    if let Some(id_str) = device.strip_prefix("cuda:") {
        id_str
            .parse::<usize>()
            .map_err(|_| format!("Invalid CUDA device ID: '{id_str}'. Expected format: cuda:N"))
    } else {
        Err(format!(
            "Invalid device format: '{device}'. Expected 'cpu' or 'cuda:N'"
        ))
    }
}

/// Create a scheduler from its name string.
fn create_scheduler<B: Backend>(name: &str) -> Result<Box<dyn Scheduler<B>>, String> {
    let config = SchedulerConfig::default();
    match name {
        "euler" => Ok(Box::new(EulerDiscreteScheduler::new(config))),
        "ddim" => Ok(Box::new(DDIMScheduler::new(config))),
        "ddpm" => Ok(Box::new(DDPMScheduler::new(config))),
        "dpm" => Ok(Box::new(DPMSolverPPScheduler::new(config))),
        "flow_match" => Ok(Box::new(FlowMatchEulerScheduler::new(config))),
        _ => Err(format!(
            "Unknown scheduler: '{name}'. Valid options: euler, ddim, ddpm, dpm, flow_match"
        )),
    }
}

/// Run the full text-to-image generation pipeline.
///
/// This is generic over the backend so the same logic works for CPU and CUDA.
fn run_generate<B: Backend>(
    backend: B,
    model_source: &str,
    prompt: &str,
    negative_prompt: Option<&str>,
    output: &str,
    width: usize,
    height: usize,
    steps: usize,
    cfg_scale: f32,
    seed: Option<u64>,
    scheduler_name: &str,
) {
    // Load model
    eprintln!("Loading model: {model_source}");
    let diffusion_model = if is_local_path(model_source) {
        DiffusionModel::from_local(Path::new(model_source), &backend)
    } else {
        DiffusionModel::from_pretrained(model_source, &backend)
    };

    let model = match diffusion_model {
        Ok(m) => {
            eprintln!("Model loaded successfully.");
            m
        }
        Err(e) => {
            eprintln!("Failed to load model: {e}");
            std::process::exit(1);
        }
    };

    // Create scheduler
    let mut scheduler: Box<dyn Scheduler<B>> = match create_scheduler(scheduler_name) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(1);
        }
    };

    // Configure guidance
    let guidance = GuidanceConfig::ClassifierFree { scale: cfg_scale };

    // Run inference
    eprintln!(
        "Generating {width}x{height} image with {steps} steps (scheduler={scheduler_name}, cfg={cfg_scale})"
    );
    if let Some(neg) = negative_prompt {
        eprintln!("Negative prompt: {neg}");
    }
    if let Some(s) = seed {
        eprintln!("Seed: {s}");
    }

    let params = GenerateParams {
        prompt,
        negative_prompt,
        width,
        height,
        num_inference_steps: steps,
        seed,
        scheduler: scheduler.as_mut(),
        guidance: &guidance,
    };

    let image_tensor = match model.generate(params, &backend) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("Generation failed: {e}");
            std::process::exit(1);
        }
    };

    // Save image
    eprintln!("Saving image to: {output}");
    if let Err(e) = bocchi_models::save_tensor_as_image(&image_tensor, output) {
        eprintln!("Failed to save image: {e}");
        std::process::exit(1);
    }

    eprintln!("Done.");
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
            if device == "cpu" {
                let backend = CpuBackend;
                run_generate(
                    backend,
                    &model,
                    &prompt,
                    negative_prompt.as_deref(),
                    &output,
                    width,
                    height,
                    steps,
                    cfg_scale,
                    seed,
                    &scheduler,
                );
            } else if device.starts_with("cuda:") {
                #[cfg(feature = "cuda")]
                {
                    let device_id = match parse_cuda_device(&device) {
                        Ok(id) => id,
                        Err(e) => {
                            eprintln!("{e}");
                            std::process::exit(1);
                        }
                    };
                    let backend = match CudaBackend::new(device_id) {
                        Ok(b) => b,
                        Err(e) => {
                            eprintln!("Failed to initialize CUDA device {device_id}: {e}");
                            std::process::exit(1);
                        }
                    };
                    eprintln!("Using CUDA device: {}", backend.device_name());
                    run_generate(
                        backend,
                        &model,
                        &prompt,
                        negative_prompt.as_deref(),
                        &output,
                        width,
                        height,
                        steps,
                        cfg_scale,
                        seed,
                        &scheduler,
                    );
                }
                #[cfg(not(feature = "cuda"))]
                {
                    eprintln!("CUDA support is not compiled in.");
                    eprintln!("Rebuild with: cargo build -p bocchi-cli --features cuda");
                    std::process::exit(1);
                }
            } else {
                eprintln!("Invalid device: '{device}'. Use 'cpu' or 'cuda:N'.");
                std::process::exit(1);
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
