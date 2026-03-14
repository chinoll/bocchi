use std::path::Path;

use clap::{Parser, Subcommand};

use bocchi_core::tensor::Tensor;
use bocchi_core::nn::{GroupNorm, LayerNorm, Linear, Module};
use bocchi_core::{Backend, DType, Shape};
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

        /// Data type for inference (f32, f16, bf16)
        #[arg(long, default_value = "bf16")]
        dtype: String,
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

    /// Debug: compare individual components against PyTorch reference outputs
    Debug {
        /// Model source: HuggingFace repo ID or local directory path
        #[arg(short, long)]
        model: String,

        /// Device (cpu or cuda:N)
        #[arg(long, default_value = "cuda:0")]
        device: String,

        /// Directory containing PyTorch reference tensors (raw f32 binary)
        #[arg(long, default_value = "/tmp/bocchi_ref")]
        ref_dir: String,

        /// Component to test: clip, unet, vae, or all
        #[arg(long, default_value = "all")]
        component: String,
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
    inference_dtype: DType,
) {
    // Load model
    eprintln!("Loading model: {model_source}");
    let diffusion_model = if is_local_path(model_source) {
        DiffusionModel::from_local_with_dtype(Path::new(model_source), &backend, Some(inference_dtype))
    } else {
        DiffusionModel::from_pretrained_with_dtype(model_source, &backend, Some(inference_dtype))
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

    eprintln!("Inference dtype: {inference_dtype}");

    let params = GenerateParams {
        prompt,
        negative_prompt,
        width,
        height,
        num_inference_steps: steps,
        seed,
        scheduler: scheduler.as_mut(),
        guidance: &guidance,
        dtype: inference_dtype,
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
            dtype,
        } => {
            // Parse dtype
            let inference_dtype: DType = match dtype.parse() {
                Ok(d) => d,
                Err(e) => {
                    eprintln!("{e}");
                    std::process::exit(1);
                }
            };
            if inference_dtype == DType::F32 {
                bocchi_core::allow_fp32();
            }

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
                    inference_dtype,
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
                        inference_dtype,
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

        Commands::Debug {
            model,
            device,
            ref_dir,
            component,
        } => {
            if device == "cpu" {
                let backend = CpuBackend;
                run_debug(backend, &model, &ref_dir, &component);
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
                            eprintln!("Failed to initialize CUDA: {e}");
                            std::process::exit(1);
                        }
                    };
                    eprintln!("Using CUDA device: {}", backend.device_name());
                    run_debug(backend, &model, &ref_dir, &component);
                }
                #[cfg(not(feature = "cuda"))]
                {
                    eprintln!("CUDA not compiled in. Rebuild with --features cuda");
                    std::process::exit(1);
                }
            } else {
                eprintln!("Invalid device: '{device}'");
                std::process::exit(1);
            }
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

// ---------------------------------------------------------------------------
// Debug: component-by-component comparison with PyTorch
// ---------------------------------------------------------------------------

fn run_debug<B: Backend>(backend: B, model_source: &str, ref_dir: &str, component: &str) {
    eprintln!("=== Bocchi Debug Mode ===");
    eprintln!("Model: {model_source}");
    eprintln!("Reference dir: {ref_dir}");
    eprintln!("Component: {component}");
    eprintln!();

    let test_ops = component == "all" || component == "ops";
    let test_clip = component == "all" || component == "clip";
    let test_unet = component == "all" || component == "unet";
    let test_vae = component == "all" || component == "vae";

    // Basic ops don't need the model
    if test_ops {
        debug_basic_ops(&backend, ref_dir);
    }

    // Model-dependent tests
    if test_clip || test_unet || test_vae {
        eprintln!("Loading model...");
        let model = if is_local_path(model_source) {
            DiffusionModel::from_local(Path::new(model_source), &backend)
        } else {
            DiffusionModel::from_pretrained(model_source, &backend)
        };
        let model = match model {
            Ok(m) => m,
            Err(e) => {
                eprintln!("Failed to load model: {e}");
                std::process::exit(1);
            }
        };
        eprintln!("Model loaded.\n");

        if test_clip {
            debug_clip(&model, &backend, ref_dir);
        }
        if test_unet {
            debug_unet(&model, &backend, ref_dir);
        }
        if test_vae {
            debug_vae(&model, &backend, ref_dir);
        }
    }
}

fn debug_basic_ops<B: Backend>(backend: &B, ref_dir: &str) {
    let ops_dir = format!("{ref_dir}/ops");
    if !Path::new(&ops_dir).exists() {
        eprintln!("Op references not found at {ops_dir}");
        eprintln!("Run: python scripts/save_op_references.py");
        return;
    }

    eprintln!("========================================");
    eprintln!("  Basic Operations Tests");
    eprintln!("========================================");

    // --- LayerNorm ---
    eprintln!("\n--- LayerNorm (identity weights) ---");
    if let Ok(()) = (|| -> bocchi_core::Result<()> {
        let input = Tensor::from_raw_f32_file(&format!("{ops_dir}/ln_input.bin"), Shape::new(vec![77, 768]), backend)?;
        let expected = Tensor::from_raw_f32_file(&format!("{ops_dir}/ln_output.bin"), Shape::new(vec![77, 768]), backend)?;
        let weight = Tensor::from_raw_f32_file(&format!("{ops_dir}/ln_weight.bin"), Shape::new(vec![768]), backend)?;
        let bias = Tensor::from_raw_f32_file(&format!("{ops_dir}/ln_bias.bin"), Shape::new(vec![768]), backend)?;

        let ln = LayerNorm::new(weight, bias, 1e-5);
        let output = ln.forward(&input)?;
        output.compare_with(&expected, "LayerNorm(identity)")?;
        Ok(())
    })() {
    } else {
        eprintln!("  LayerNorm test failed to run");
    }

    eprintln!("\n--- LayerNorm (non-trivial weights) ---");
    if let Ok(()) = (|| -> bocchi_core::Result<()> {
        let input = Tensor::from_raw_f32_file(&format!("{ops_dir}/ln2_input.bin"), Shape::new(vec![77, 768]), backend)?;
        let expected = Tensor::from_raw_f32_file(&format!("{ops_dir}/ln2_output.bin"), Shape::new(vec![77, 768]), backend)?;
        let weight = Tensor::from_raw_f32_file(&format!("{ops_dir}/ln2_weight.bin"), Shape::new(vec![768]), backend)?;
        let bias = Tensor::from_raw_f32_file(&format!("{ops_dir}/ln2_bias.bin"), Shape::new(vec![768]), backend)?;

        let ln = LayerNorm::new(weight, bias, 1e-5);
        let output = ln.forward(&input)?;
        output.compare_with(&expected, "LayerNorm(weighted)")?;
        Ok(())
    })() {
    } else {
        eprintln!("  LayerNorm test failed to run");
    }

    // --- Linear ---
    eprintln!("\n--- Linear ---");
    if let Ok(()) = (|| -> bocchi_core::Result<()> {
        let input = Tensor::from_raw_f32_file(&format!("{ops_dir}/linear_input.bin"), Shape::new(vec![77, 768]), backend)?;
        let expected = Tensor::from_raw_f32_file(&format!("{ops_dir}/linear_output.bin"), Shape::new(vec![77, 768]), backend)?;
        let weight = Tensor::from_raw_f32_file(&format!("{ops_dir}/linear_weight.bin"), Shape::new(vec![768, 768]), backend)?;
        let bias = Tensor::from_raw_f32_file(&format!("{ops_dir}/linear_bias.bin"), Shape::new(vec![768]), backend)?;

        let linear = Linear::new(weight, Some(bias));
        let output = linear.forward(&input)?;
        output.compare_with(&expected, "Linear")?;
        Ok(())
    })() {
    } else {
        eprintln!("  Linear test failed to run");
    }

    // --- Matmul ---
    eprintln!("\n--- Matmul ---");
    if let Ok(()) = (|| -> bocchi_core::Result<()> {
        let a = Tensor::from_raw_f32_file(&format!("{ops_dir}/mm_a.bin"), Shape::new(vec![77, 768]), backend)?;
        let b = Tensor::from_raw_f32_file(&format!("{ops_dir}/mm_b.bin"), Shape::new(vec![768, 768]), backend)?;
        let expected = Tensor::from_raw_f32_file(&format!("{ops_dir}/mm_out.bin"), Shape::new(vec![77, 768]), backend)?;

        let output = a.matmul(&b)?;
        output.compare_with(&expected, "Matmul")?;
        Ok(())
    })() {
    } else {
        eprintln!("  Matmul test failed to run");
    }

    // --- Softmax ---
    eprintln!("\n--- Softmax ---");
    if let Ok(()) = (|| -> bocchi_core::Result<()> {
        let input = Tensor::from_raw_f32_file(&format!("{ops_dir}/softmax_input.bin"), Shape::new(vec![12, 77, 77]), backend)?;
        let expected = Tensor::from_raw_f32_file(&format!("{ops_dir}/softmax_output.bin"), Shape::new(vec![12, 77, 77]), backend)?;

        let output = input.softmax(-1)?;
        output.compare_with(&expected, "Softmax")?;
        Ok(())
    })() {
    } else {
        eprintln!("  Softmax test failed to run");
    }

    // --- GroupNorm ---
    eprintln!("\n--- GroupNorm (32 groups, 320 channels) ---");
    if let Ok(()) = (|| -> bocchi_core::Result<()> {
        let input = Tensor::from_raw_f32_file(&format!("{ops_dir}/gn_input.bin"), Shape::new(vec![1, 320, 64, 64]), backend)?;
        let expected = Tensor::from_raw_f32_file(&format!("{ops_dir}/gn_output.bin"), Shape::new(vec![1, 320, 64, 64]), backend)?;
        let weight = Tensor::from_raw_f32_file(&format!("{ops_dir}/gn_weight.bin"), Shape::new(vec![320]), backend)?;
        let bias = Tensor::from_raw_f32_file(&format!("{ops_dir}/gn_bias.bin"), Shape::new(vec![320]), backend)?;

        let gn = GroupNorm::new(weight, bias, 32, 1e-5);
        let output = gn.forward(&input)?;
        output.compare_with(&expected, "GroupNorm")?;
        Ok(())
    })() {
    } else {
        eprintln!("  GroupNorm test failed to run");
    }

    // --- Multi-Head Attention (self-attention) ---
    eprintln!("\n--- Multi-Head Attention (self-attn, 40 heads, head_dim=8) ---");
    if let Ok(()) = (|| -> bocchi_core::Result<()> {
        let q = Tensor::from_raw_f32_file(&format!("{ops_dir}/mha_q.bin"), Shape::new(vec![1, 64, 320]), backend)?;
        let k = Tensor::from_raw_f32_file(&format!("{ops_dir}/mha_k.bin"), Shape::new(vec![1, 64, 320]), backend)?;
        let v = Tensor::from_raw_f32_file(&format!("{ops_dir}/mha_v.bin"), Shape::new(vec![1, 64, 320]), backend)?;
        let expected = Tensor::from_raw_f32_file(&format!("{ops_dir}/mha_output.bin"), Shape::new(vec![1, 64, 320]), backend)?;

        let attn_cfg = bocchi_core::AttnConfig {
            num_heads: 40,
            head_dim: 8,
            causal: false,
            scale: None,
        };
        let mask_storage: Option<&<B as Backend>::Storage> = None;
        let attn_out_storage = backend.attention(
            q.storage(), q.shape(),
            k.storage(), k.shape(),
            v.storage(), v.shape(),
            mask_storage,
            &attn_cfg,
            q.dtype(),
        )?;
        let output = Tensor::from_storage(attn_out_storage, q.shape().clone(), q.dtype(), backend);
        output.compare_with(&expected, "MHA(self-attn)")?;
        Ok(())
    })() {
    } else {
        eprintln!("  MHA self-attn test failed to run");
    }

    // --- Cross-Attention ---
    eprintln!("\n--- Cross-Attention (40 heads, head_dim=8) ---");
    if let Ok(()) = (|| -> bocchi_core::Result<()> {
        let q = Tensor::from_raw_f32_file(&format!("{ops_dir}/ca_q.bin"), Shape::new(vec![1, 64, 320]), backend)?;
        let k = Tensor::from_raw_f32_file(&format!("{ops_dir}/ca_k.bin"), Shape::new(vec![1, 77, 320]), backend)?;
        let v = Tensor::from_raw_f32_file(&format!("{ops_dir}/ca_v.bin"), Shape::new(vec![1, 77, 320]), backend)?;
        let expected = Tensor::from_raw_f32_file(&format!("{ops_dir}/ca_output.bin"), Shape::new(vec![1, 64, 320]), backend)?;

        let attn_cfg = bocchi_core::AttnConfig {
            num_heads: 40,
            head_dim: 8,
            causal: false,
            scale: None,
        };
        let mask_storage: Option<&<B as Backend>::Storage> = None;
        let attn_out_storage = backend.attention(
            q.storage(), q.shape(),
            k.storage(), k.shape(),
            v.storage(), v.shape(),
            mask_storage,
            &attn_cfg,
            q.dtype(),
        )?;
        let output = Tensor::from_storage(attn_out_storage, q.shape().clone(), q.dtype(), backend);
        output.compare_with(&expected, "CrossAttn")?;
        Ok(())
    })() {
    } else {
        eprintln!("  Cross-attention test failed to run");
    }

    // --- UNet timestep embedding ---
    eprintln!("\n--- UNet Sinusoidal Embedding (t=500) ---");
    if let Ok(()) = (|| -> bocchi_core::Result<()> {
        let expected = Tensor::from_raw_f32_file(&format!("{ops_dir}/unet_time_proj.bin"), Shape::new(vec![1, 320]), backend)?;
        let bocchi_emb = bocchi_models::unet::blocks::sinusoidal_embedding(500.0, 320, backend)?;
        bocchi_emb.compare_with(&expected, "SinusoidalEmb(t=500)")?;
        Ok(())
    })() {
    } else {
        eprintln!("  Sinusoidal embedding test failed to run");
    }

    eprintln!();
}

fn debug_clip<B: Backend>(model: &DiffusionModel<B>, _backend: &B, ref_dir: &str) {
    eprintln!("========================================");
    eprintln!("  CLIP Text Encoder Comparison");
    eprintln!("========================================");

    let ref_path = format!("{ref_dir}/clip_output.bin");
    if !Path::new(&ref_path).exists() {
        eprintln!("  Reference not found: {ref_path}");
        eprintln!("  Run: python scripts/save_reference_inputs.py");
        return;
    }

    // Load PyTorch reference output
    let clip_ref = match Tensor::from_raw_f32_file(
        &ref_path,
        Shape::new(vec![1, 77, 768]),
        _backend,
    ) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("  Failed to load reference: {e}");
            return;
        }
    };
    clip_ref.debug_print("  pytorch_clip_output").ok();

    // Run bocchi CLIP with same prompt "a cat"
    let prompt = "a cat";
    let tokens = model.tokenizer.encode(prompt);
    eprintln!("  tokens (first 10): {:?}", &tokens[..tokens.len().min(10)]);

    let clip_model = match &model.text_encoder {
        bocchi_models::TextEncoder::Clip(c) => c,
        _ => {
            eprintln!("  Skipping: not a single CLIP model");
            return;
        }
    };

    match clip_model.forward(&tokens) {
        Ok(bocchi_out) => {
            bocchi_out.debug_print("  bocchi_clip_output").ok();
            bocchi_out.compare_with(&clip_ref, "  CLIP(final)").ok();
        }
        Err(e) => eprintln!("  CLIP forward failed: {e}"),
    }

    // Per-layer comparison if references exist
    let ops_dir = format!("{ref_dir}/ops");
    if Path::new(&format!("{ops_dir}/clip_embeddings.bin")).exists() {
        eprintln!("\n  --- CLIP Per-Layer Comparison ---");
        // Note: bocchi already prints per-layer debug_print during forward(),
        // so we just need to compare the stats with PyTorch references
        for i in 0..12 {
            let ref_path = format!("{ops_dir}/clip_layer_{i}.bin");
            if Path::new(&ref_path).exists() {
                if let Ok(ref_tensor) = Tensor::from_raw_f32_file(&ref_path, Shape::new(vec![1, 77, 768]), _backend) {
                    ref_tensor.debug_print(&format!("  pytorch_clip_layer_{i}")).ok();
                }
            }
        }
    }
    eprintln!();
}

fn debug_unet<B: Backend>(model: &DiffusionModel<B>, backend: &B, ref_dir: &str) {
    eprintln!("========================================");
    eprintln!("  UNet Single-Step Comparison (t=500)");
    eprintln!("========================================");

    // Load reference files
    let latent_path = format!("{ref_dir}/unet_input_latent.bin");
    let clip_path = format!("{ref_dir}/clip_output.bin");
    let ref_cond_path = format!("{ref_dir}/unet_output_cond.bin");
    let ref_uncond_path = format!("{ref_dir}/unet_output_uncond.bin");
    let uncond_clip_path = format!("{ref_dir}/uncond_output.bin");

    for p in [&latent_path, &clip_path, &ref_cond_path] {
        if !Path::new(p).exists() {
            eprintln!("  Reference not found: {p}");
            eprintln!("  Run: python scripts/save_reference_inputs.py");
            return;
        }
    }

    let latent = Tensor::from_raw_f32_file(&latent_path, Shape::new(vec![1, 4, 64, 64]), backend).unwrap();
    let clip_emb = Tensor::from_raw_f32_file(&clip_path, Shape::new(vec![1, 77, 768]), backend).unwrap();
    let unet_ref_cond = Tensor::from_raw_f32_file(&ref_cond_path, Shape::new(vec![1, 4, 64, 64]), backend).unwrap();

    latent.debug_print("  pytorch_unet_input").ok();
    clip_emb.debug_print("  pytorch_clip_emb").ok();
    unet_ref_cond.debug_print("  pytorch_unet_output_cond").ok();

    let unet = match &model.denoiser {
        bocchi_models::Denoiser::UNet(u) => u,
    };

    // Run UNet with t=500 (same as PyTorch reference)
    let timestep = 500.0;
    match unet.forward(&latent, timestep, &clip_emb) {
        Ok(bocchi_out) => {
            bocchi_out.debug_print("  bocchi_unet_output_cond").ok();
            bocchi_out.compare_with(&unet_ref_cond, "  UNet(cond)").ok();
        }
        Err(e) => eprintln!("  UNet cond forward failed: {e}"),
    }

    // Also test unconditional if reference exists
    if Path::new(&ref_uncond_path).exists() && Path::new(&uncond_clip_path).exists() {
        let uncond_emb = Tensor::from_raw_f32_file(&uncond_clip_path, Shape::new(vec![1, 77, 768]), backend).unwrap();
        let unet_ref_uncond = Tensor::from_raw_f32_file(&ref_uncond_path, Shape::new(vec![1, 4, 64, 64]), backend).unwrap();
        unet_ref_uncond.debug_print("  pytorch_unet_output_uncond").ok();

        match unet.forward(&latent, timestep, &uncond_emb) {
            Ok(bocchi_out) => {
                bocchi_out.debug_print("  bocchi_unet_output_uncond").ok();
                bocchi_out.compare_with(&unet_ref_uncond, "  UNet(uncond)").ok();
            }
            Err(e) => eprintln!("  UNet uncond forward failed: {e}"),
        }
    }

    // Per-block comparison if references exist
    let ops_dir = format!("{ref_dir}/ops");
    eprintln!("\n  --- UNet Per-Block Comparison (bocchi vs pytorch) ---");
    let block_shapes: &[(&str, &[usize])] = &[
        ("unet_conv_in", &[1, 320, 64, 64]),
        ("unet_down_block_0", &[1, 320, 32, 32]),
        ("unet_down_block_1", &[1, 640, 16, 16]),
        ("unet_down_block_2", &[1, 1280, 8, 8]),
        ("unet_down_block_3", &[1, 1280, 8, 8]),
        ("unet_mid_block", &[1, 1280, 8, 8]),
        ("unet_up_block_0", &[1, 1280, 16, 16]),
        ("unet_up_block_1", &[1, 1280, 32, 32]),
        ("unet_up_block_2", &[1, 640, 64, 64]),
        ("unet_up_block_3", &[1, 320, 64, 64]),
        ("unet_final", &[1, 4, 64, 64]),
    ];
    for (name, shape) in block_shapes {
        let ref_path = format!("{ops_dir}/{name}.bin");
        if Path::new(&ref_path).exists() {
            if let Ok(ref_tensor) = Tensor::from_raw_f32_file(&ref_path, Shape::new(shape.to_vec()), backend) {
                ref_tensor.debug_print(&format!("  pytorch_{name}")).ok();
            }
        }
    }
    eprintln!();
}

fn debug_vae<B: Backend>(model: &DiffusionModel<B>, backend: &B, ref_dir: &str) {
    eprintln!("========================================");
    eprintln!("  VAE Decoder Comparison");
    eprintln!("========================================");

    let input_path = format!("{ref_dir}/vae_input.bin");
    let ref_path = format!("{ref_dir}/vae_output.bin");

    for p in [&input_path, &ref_path] {
        if !Path::new(p).exists() {
            eprintln!("  Reference not found: {p}");
            eprintln!("  Run: python scripts/save_reference_inputs.py");
            return;
        }
    }

    let vae_input = Tensor::from_raw_f32_file(&input_path, Shape::new(vec![1, 4, 64, 64]), backend).unwrap();
    let vae_ref = Tensor::from_raw_f32_file(&ref_path, Shape::new(vec![1, 3, 512, 512]), backend).unwrap();

    vae_input.debug_print("  pytorch_vae_input").ok();
    vae_ref.debug_print("  pytorch_vae_output").ok();

    match model.vae_decoder.forward(&vae_input) {
        Ok(bocchi_out) => {
            bocchi_out.debug_print("  bocchi_vae_output").ok();
            bocchi_out.compare_with(&vae_ref, "  VAE").ok();

            // Save bocchi output for external comparison
            let out_path = format!("{ref_dir}/bocchi_vae_output.bin");
            if let Err(e) = bocchi_out.save_raw_f32_file(&out_path) {
                eprintln!("  Failed to save bocchi output: {e}");
            } else {
                eprintln!("  Saved bocchi VAE output to: {out_path}");
            }
        }
        Err(e) => eprintln!("  VAE forward failed: {e}"),
    }
    eprintln!();
}
