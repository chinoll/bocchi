use clap::{Parser, Subcommand};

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

        /// Path to model weights directory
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

        /// Path to model weights directory
        #[arg(short, long)]
        model: String,

        /// Device (cpu or cuda:N)
        #[arg(long, default_value = "cpu")]
        device: String,
    },
}

fn main() {
    // Initialize tracing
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

            // TODO: Load model, create pipeline, generate image
            // This requires a working backend (CUDA) and actual model weights.
            // For now, print the configuration.
            eprintln!("Image generation not yet implemented.");
            eprintln!("Would generate {}x{} image with {} steps", width, height, steps);
            eprintln!("Prompt: {}", prompt);
            if let Some(ref neg) = negative_prompt {
                eprintln!("Negative: {}", neg);
            }
            eprintln!("Output: {}", output);
            eprintln!("Model: {}", model);
            eprintln!("Scheduler: {}", scheduler);
            eprintln!("Device: {}", device);
            if let Some(s) = seed {
                eprintln!("Seed: {}", s);
            }
            eprintln!("CFG Scale: {}", cfg_scale);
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

            // TODO: Start axum server
            eprintln!("HTTP server not yet implemented.");
            eprintln!("Would serve on {}:{}", host, port);
        }
    }
}
