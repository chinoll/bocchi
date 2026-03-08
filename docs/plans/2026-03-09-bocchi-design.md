# Bocchi - Rust Diffusion Model Inference Framework Design

## Overview

Bocchi is a universal diffusion model inference framework implemented in Rust. Starting with image generation (SD1.5/SDXL), extensible to DiT architectures (SD3/Flux) and other modalities.

## Key Decisions

| Dimension | Decision |
|-----------|----------|
| Model format | SafeTensors |
| Compute backend | Multi-backend trait abstraction, CUDA first (cudarc + cuBLAS/cuDNN) |
| Target models | SD1.5/SDXL → DiT (SD3/Flux) |
| Precision | FP32/FP16/BF16 + quantization (INT8/INT4/FP8/FP4) |
| Parallelism | DP/TP/PP/CP + Hybrid, NCCL communication |
| Optimization plugins | Attention (FA/SageAttention/Ring), Cache (DeepCache/TeaCache), Graph passes, Quantization |
| Schedulers | Full coverage: DDPM/DDIM/Euler/DPM-Solver++/LCM/Flow Matching etc. |
| Guidance | CFG / Dynamic CFG / Rescaled CFG / Perp-Neg / None (distilled) |
| Task types | txt2img / img2img / inpaint / outpaint / edit |
| RL support | Inference-side: trajectory sampling, log prob, branching, adapter management |
| Usage form | Rust crate + CLI + HTTP Server (OpenAI Images API compatible) |
| Project structure | Monorepo workspace, 5 crates |

## 1. Project Structure

```
bocchi/
├── crates/
│   ├── bocchi-core/           # Tensor, Backend trait, DType, nn modules, SafeTensors loading
│   ├── bocchi-backend-cuda/   # CUDA backend: cudarc + cuBLAS + cuDNN + FA
│   ├── bocchi-models/         # Models + schedulers + pipeline
│   ├── bocchi-server/         # HTTP API (OpenAI compatible)
│   └── bocchi-cli/            # CLI tool
├── Cargo.toml
└── docs/plans/
```

- `core`: Framework infrastructure — tensor, nn layers, weight loading, all trait definitions
- `backend-cuda`: CUDA implementation via cudarc/cuBLAS/cuDNN/Flash Attention
- `models`: All model implementations + schedulers + pipeline (tightly coupled)
- `server` and `cli` as independent executable crates
- Adding new backends (Vulkan/Metal) = adding new crates

## 2. Core Trait Hierarchy

```rust
// === Data types ===
enum DType { F32, F16, BF16, I8, I4 }

// === Tensor: lightweight handle, data managed by Backend ===
struct Tensor<B: Backend> {
    id: TensorId,
    shape: Shape,
    dtype: DType,
    backend: B,
}

// === Backend trait: abstraction for all compute backends ===
trait Backend: Clone + Send + Sync {
    type Storage;

    // Core operators
    fn matmul(&self, a: &Tensor<Self>, b: &Tensor<Self>) -> Tensor<Self>;
    fn conv2d(&self, input: &Tensor<Self>, weight: &Tensor<Self>, cfg: &Conv2dConfig) -> Tensor<Self>;
    fn attention(&self, q: &Tensor<Self>, k: &Tensor<Self>, v: &Tensor<Self>, cfg: &AttnConfig) -> Tensor<Self>;
    fn group_norm(&self, input: &Tensor<Self>, weight: &Tensor<Self>, bias: &Tensor<Self>, groups: usize) -> Tensor<Self>;
    // ... activations, element-wise ops, etc.

    // Memory management
    fn alloc(&self, shape: &Shape, dtype: DType) -> Self::Storage;
    fn copy(&self, src: &Self::Storage, dst: &mut Self::Storage);
    fn cast(&self, tensor: &Tensor<Self>, dtype: DType) -> Tensor<Self>;
}

// === nn module ===
trait Module<B: Backend> {
    fn forward(&self, input: &Tensor<B>) -> Tensor<B>;
}

// === Graph optimization hooks ===
trait GraphRecorder<B: Backend> {
    fn start_recording(&mut self);
    fn stop_recording(&mut self) -> ComputeGraph<B>;
}

trait GraphOptimizer<B: Backend> {
    fn optimize(&self, graph: ComputeGraph<B>) -> ComputeGraph<B>;
}
```

- Initially all operators execute eagerly
- `Backend` optionally implements `GraphRecorder` to capture a forward pass as `ComputeGraph`
- `GraphOptimizer` applies passes: operator fusion (Conv+BN+ReLU), memory reuse planning
- Optimized graph compiles to an execution plan for subsequent inference

## 3. Distributed Parallelism & Concurrency

```rust
// === Cluster topology ===
struct NodeId(usize);
struct DeviceId { node: NodeId, local: usize }

struct ClusterTopology {
    nodes: Vec<NodeInfo>,
    inter_node_bandwidth: Bandwidth,
    intra_node_links: Vec<DeviceLink>,
}

// === Communication backend ===
trait CommBackend: Send + Sync {
    fn all_reduce(&self, tensor: &mut Tensor<impl Backend>, op: ReduceOp);
    fn all_gather(&self, tensor: &Tensor<impl Backend>) -> Tensor<impl Backend>;
    fn send(&self, tensor: &Tensor<impl Backend>, dst: DeviceId);
    fn recv(&self, src: DeviceId, shape: &Shape, dtype: DType) -> Tensor<impl Backend>;
    fn broadcast(&self, tensor: &mut Tensor<impl Backend>, root: DeviceId);
    fn barrier(&self);
}

// === Parallelism strategies ===
enum ParallelismStrategy {
    Data { replicas: usize },
    Tensor { tp_size: usize, split_axis: SplitAxis },
    Pipeline { pp_size: usize, num_micro_batches: usize },
    Context { cp_size: usize },
    Hybrid { dp: usize, tp: usize, pp: usize, cp: usize },
}

// === Process groups ===
struct ProcessGroup {
    rank: usize,
    world_size: usize,
    comm: Box<dyn CommBackend>,
}

struct ParallelContext {
    world: ProcessGroup,
    dp_group: ProcessGroup,
    tp_group: ProcessGroup,
    pp_group: ProcessGroup,
    cp_group: ProcessGroup,
    strategy: ParallelismStrategy,
    topology: ClusterTopology,
}

// === Distributed module ===
trait DistributedModule<B: Backend> {
    fn forward(&self, input: &Tensor<B>, ctx: &ParallelContext) -> Tensor<B>;
}

// === Sharded weight loading ===
trait ShardedLoader {
    fn load_sharded(path: &Path, strategy: &ParallelismStrategy, rank: usize) -> ModelWeights;
}

// === Concurrent execution ===
trait ExecutionStream: Send + Sync {
    fn synchronize(&self);
}

trait ConcurrentBackend: Backend {
    type Stream: ExecutionStream;
    fn create_stream(&self) -> Self::Stream;
    fn execute_on(&self, stream: &Self::Stream, op: impl FnOnce(&Self));
}

struct InferenceSession<B: ConcurrentBackend> {
    stream: B::Stream,
    memory_pool: MemoryPool<B>,
}

struct InferenceScheduler<B: ConcurrentBackend> {
    backend: B,
    max_concurrent: usize,
    sessions: Vec<InferenceSession<B>>,
}
```

- Topology-aware: auto-select optimal communication path based on NVLink/PCIe/network bandwidth
- Separate process groups for TP/PP/DP/CP
- Hybrid mode: `dp x tp x pp x cp = total_devices`
- Sharded loading: each device loads only its weight slice
- Single-device: `ParallelContext` degrades to trivial implementation, zero overhead

## 4. Plugin System

### 4.1 Attention Plugins

```rust
trait AttentionImpl<B: Backend>: Send + Sync {
    fn name(&self) -> &str;
    fn supported_dtypes(&self) -> &[DType];
    fn forward(&self, q: &Tensor<B>, k: &Tensor<B>, v: &Tensor<B>, mask: Option<&Tensor<B>>, scale: f32) -> Tensor<B>;
    fn supports_distributed(&self) -> bool { false }
    fn forward_distributed(&self, q: &Tensor<B>, k: &Tensor<B>, v: &Tensor<B>, ctx: &ParallelContext) -> Tensor<B> { unimplemented!() }
}
```

Built-in: NaiveAttention, FlashAttentionV2, SageAttention (INT8, 2-5x faster than FA), SageAttention3 (FP4, Blackwell), RingAttention, UlyssesAttention, UnifiedSeqParallel (Ulysses intra-node + Ring inter-node).

### 4.2 Cache Plugins

```rust
trait CacheStrategy<B: Backend>: Send + Sync {
    fn name(&self) -> &str;
    fn should_compute(&mut self, timestep: usize, total_steps: usize, t_emb: &Tensor<B>) -> CacheDecision;
    fn store(&mut self, key: &str, tensor: Tensor<B>);
    fn load(&self, key: &str) -> Option<&Tensor<B>>;
    fn reset(&mut self);
}

enum CacheDecision {
    Compute,
    ReuseAll,
    ReusePartial { layers: Vec<usize> },
}
```

Built-in: NoCache, DeepCache (reuse UNet high-level features), TeaCache (timestep embedding difference driven), FirstBlockCache.

### 4.3 Graph Optimization Passes

```rust
trait OptimizationPass<B: Backend>: Send + Sync {
    fn name(&self) -> &str;
    fn apply(&self, graph: &mut ComputeGraph<B>);
}
```

Built-in: FuseConvBnRelu, FuseLinearGelu, MemoryPlanningPass, ConstantFolding.

### 4.4 Quantization Plugins

```rust
trait Quantizer<B: Backend>: Send + Sync {
    fn name(&self) -> &str;
    fn supported_schemes(&self) -> &[QuantScheme];
    fn quantize(&self, tensor: &Tensor<B>, scheme: QuantScheme) -> QuantizedTensor<B>;
    fn dequantize(&self, tensor: &QuantizedTensor<B>) -> Tensor<B>;
    fn quantized_matmul(&self, a: &QuantizedTensor<B>, b: &QuantizedTensor<B>) -> Tensor<B>;
}

enum QuantScheme { INT8Symmetric, INT8Asymmetric, INT4GroupWise { group_size: usize }, FP8E4M3, FP8E5M2, FP4, NF4 }
```

### 4.5 Unified Plugin Registry

```rust
struct PluginRegistry<B: Backend> {
    attention: AttentionRegistry<B>,
    cache: Box<dyn CacheStrategy<B>>,
    graph_passes: PassRegistry<B>,
    quantizer: Option<Box<dyn Quantizer<B>>>,
}
```

## 5. Model Architecture

```rust
enum TextEncoder<B: Backend> {
    Clip(ClipTextModel<B>),
    DualClip { clip_l: ClipTextModel<B>, clip_g: ClipTextModel<B> },
    ClipWithT5 { clip_l: ClipTextModel<B>, t5: T5EncoderModel<B> },
}

enum Denoiser<B: Backend> {
    UNet(UNetModel<B>),
    MMDiT(MMDiTModel<B>),
    FluxDiT(FluxDiTModel<B>),
}

struct DiffusionModel<B: Backend> {
    config: ModelConfig,
    text_encoder: TextEncoder<B>,
    denoiser: Denoiser<B>,
    vae_decoder: VaeDecoder<B>,
    vae_encoder: Option<VaeEncoder<B>>,
}

impl<B: Backend> DiffusionModel<B> {
    fn from_pretrained(path: &Path, backend: &B) -> Result<Self>;
    fn from_safetensors(path: &Path, config: ModelConfig, backend: &B) -> Result<Self>;
}
```

## 6. Schedulers

```rust
trait Scheduler: Send + Sync {
    fn name(&self) -> &str;
    fn set_timesteps(&mut self, num_steps: usize);
    fn timesteps(&self) -> &[f64];
    fn step(&self, model_output: &Tensor<impl Backend>, timestep: f64, sample: &Tensor<impl Backend>) -> SchedulerOutput<impl Backend>;
    fn add_noise(&self, original: &Tensor<impl Backend>, noise: &Tensor<impl Backend>, timestep: f64) -> Tensor<impl Backend>;
    fn prediction_type(&self) -> PredictionType;
}

enum PredictionType { Epsilon, VPrediction, FlowMatching }
```

Implementations: DDPMScheduler, DDIMScheduler, EulerDiscreteScheduler, EulerAncestralScheduler, DPMSolverMultistepScheduler, LMSDiscreteScheduler, PNDMScheduler, HeunDiscreteScheduler, UniPCMultistepScheduler, LCMScheduler, FlowMatchEulerScheduler, FlowMatchHeunScheduler. KarrasSigmas as composable mixin.

## 7. Guidance (CFG)

CFG is a first-class strategy object, not just a float parameter.

```rust
/// Guidance strategy — controls how conditional/unconditional predictions are combined
enum GuidanceConfig {
    /// Classic CFG: noise = uncond + scale * (cond - uncond)
    ClassifierFree { scale: f32 },
    /// Dynamic CFG: scale varies with timestep
    Dynamic { scale_fn: Box<dyn Fn(f64) -> f32 + Send + Sync> },
    /// CFG Rescale (Imagen-style, prevents oversaturation)
    Rescaled { scale: f32, rescale_factor: f32 },
    /// Perpendicular negative guidance
    PerpNeg { scale: f32, neg_scale: f32 },
    /// No guidance (distilled models: LCM/Turbo/SDXL-Lightning)
    None,
}
```

Model layer supports batched forward for CFG efficiency:

```rust
impl<B: Backend> DiffusionModel<B> {
    /// Single-condition forward
    fn predict_noise(&self, latent: &Tensor<B>, timestep: f64, cond: &Tensor<B>) -> Result<Tensor<B>>;
    /// Velocity prediction (flow matching models)
    fn predict_velocity(&self, latent: &Tensor<B>, timestep: f64, cond: &Tensor<B>) -> Result<Tensor<B>>;
    /// CFG batched forward: concat [uncond, cond] in one pass, split output
    fn predict_noise_batched(&self, latent: &Tensor<B>, timestep: f64, uncond: &Tensor<B>, cond: &Tensor<B>) -> Result<(Tensor<B>, Tensor<B>)>;
}
```

Pipeline applies guidance within the denoise loop, combining uncond+cond predictions according to the chosen strategy.

## 8. Pipeline & Tasks

```rust
enum PipelineTask {
    TextToImage {
        prompt: String,
        negative_prompt: Option<String>,
        width: u32, height: u32,
        num_steps: usize,
        guidance: GuidanceConfig,
        seed: Option<u64>,
        batch_size: usize,
    },
    ImageToImage {
        prompt: String,
        negative_prompt: Option<String>,
        init_image: ImageBuffer,
        strength: f32,
        num_steps: usize,
        guidance: GuidanceConfig,
        seed: Option<u64>,
    },
    Inpaint { prompt: String, init_image: ImageBuffer, mask: ImageBuffer, num_steps: usize, guidance: GuidanceConfig, seed: Option<u64> },
    Outpaint { prompt: String, init_image: ImageBuffer, extend: OutpaintExtend, num_steps: usize, guidance: GuidanceConfig, seed: Option<u64> },
    Edit { prompt: String, init_image: ImageBuffer, mask: Option<ImageBuffer>, edit_type: EditType, num_steps: usize, guidance: GuidanceConfig, seed: Option<u64> },
}

struct OutpaintExtend { top: u32, bottom: u32, left: u32, right: u32 }

enum EditType {
    InstructPix2Pix { image_cfg_scale: f32 },
    ControlNetGuided { control_image: ImageBuffer, control_type: String },
    ReferenceOnly { reference_image: ImageBuffer, strength: f32 },
}

struct DiffusionPipeline<B: Backend> {
    model: DiffusionModel<B>,
    scheduler: Box<dyn Scheduler>,
    plugins: PluginRegistry<B>,
    parallel_ctx: Option<ParallelContext>,
}

impl<B: Backend> DiffusionPipeline<B> {
    fn run(&self, task: PipelineTask) -> Result<PipelineOutput>;
    fn run_with_callback(&self, task: PipelineTask, callback: impl Fn(usize, &Tensor<B>)) -> Result<PipelineOutput>;
}
```

## 9. RL Inference Service

Bocchi is an inference framework — it does NOT train models. But it provides inference-side primitives that cover all major diffusion RL methods (DDPO, DanceGRPO, BranchGRPO, Flow-GRPO, MixGRPO, NeighborGRPO, DenseGRPO).

The key insight: in RL training for diffusion models, steps 1 (sampling), 2 (reward eval), and 3 (log prob computation) are ALL inference. Only step 4 (gradient update) is training. Bocchi handles the 80%+ compute.

```rust
/// RL inference service — training frameworks interact with bocchi through this interface
pub trait RLInferenceService<B: Backend>: Send + Sync {
    // === Model Forward ===

    /// Noise prediction (diffusion models)
    fn predict_noise(&self, latent: &Tensor<B>, timestep: f64, cond: &Tensor<B>) -> Result<Tensor<B>>;
    /// Velocity prediction (flow matching models)
    fn predict_velocity(&self, latent: &Tensor<B>, timestep: f64, cond: &Tensor<B>) -> Result<Tensor<B>>;
    /// Text encoding
    fn encode_text(&self, prompt: &str) -> Result<Tensor<B>>;

    // === Denoising Step ===

    /// Single denoising step with configurable ODE/SDE mode
    fn denoising_step(
        &self, latent: &Tensor<B>, timestep: f64, cond: &Tensor<B>,
        step_config: &StepConfig, scheduler: &dyn Scheduler<B>,
    ) -> Result<StepOutput<B>>;

    // === Trajectory Sampling ===

    /// Generate a group of trajectories (unified entry point)
    fn sample_trajectories(
        &self, task: &PipelineTask, config: &TrajectoryConfig, scheduler: &dyn Scheduler<B>,
    ) -> Result<Vec<Trajectory<B>>>;

    /// Resume denoising from a given latent (branching / resume)
    fn resume_denoising(
        &self, latent: Tensor<B>, remaining_timesteps: &[f64], cond: &Tensor<B>,
        config: &TrajectoryConfig, scheduler: &dyn Scheduler<B>,
    ) -> Result<Vec<Trajectory<B>>>;

    /// Denoise intermediate latent to x_0 (DenseGRPO per-step reward)
    fn denoise_to_x0(
        &self, latent: &Tensor<B>, current_timestep: f64, cond: &Tensor<B>,
        scheduler: &dyn Scheduler<B>, decode: bool,
    ) -> Result<DenoiseOutput<B>>;

    // === Log Prob ===

    /// Recompute log probs on an existing trajectory with current weights
    fn recompute_log_probs(
        &self, trajectory: &Trajectory<B>, scheduler: &dyn Scheduler<B>,
    ) -> Result<Vec<f64>>;

    // === Adapter Management ===

    fn load_adapter(&mut self, path: &Path, config: AdapterConfig) -> Result<AdapterId>;
    fn unload_adapter(&mut self, id: AdapterId) -> Result<()>;
    fn set_adapter_scale(&mut self, id: AdapterId, scale: f32) -> Result<()>;
    fn list_adapters(&self) -> Vec<(AdapterId, AdapterInfo)>;
}

// === Step Configuration ===

pub enum SamplingMode {
    ODE,                        // Deterministic
    SDE { sigma: f64 },         // Stochastic with noise level
}

pub struct StepConfig {
    pub mode: SamplingMode,
    pub record: bool,
}

pub struct StepOutput<B: Backend> {
    pub next_latent: Tensor<B>,
    pub model_output: Tensor<B>,  // noise pred or velocity pred
    pub log_prob: Option<f64>,    // Only for SDE mode
}

// === Trajectory Configuration ===

pub struct TrajectoryConfig {
    pub num_trajectories: usize,
    pub noise_strategy: NoiseStrategy,
    pub step_modes: StepModeSchedule,
    pub record_steps: bool,
    pub decode_latent: bool,              // Whether to VAE decode final latent
    pub branch_correlation: Option<f64>,  // BranchGRPO
}

pub enum NoiseStrategy {
    Independent,                                         // Each trajectory has independent noise
    Shared { seed: u64 },                                // All trajectories share noise (DanceGRPO)
    Perturbed { base_seed: u64, perturbation_scale: f64 }, // Perturbed noise (NeighborGRPO)
}

pub enum StepModeSchedule {
    Uniform(SamplingMode),                                   // All steps same mode
    PerRange(Vec<(std::ops::Range<usize>, SamplingMode)>),   // MixGRPO sliding window
    PerStep(Vec<SamplingMode>),                               // Per-step control
}

// === Trajectory Data ===

pub struct Trajectory<B: Backend> {
    pub seed: u64,
    pub steps: Vec<TrajectoryStep<B>>,
    pub final_latent: Tensor<B>,
    pub final_image: Option<Tensor<B>>,   // decode_latent=true
}

pub struct TrajectoryStep<B: Backend> {
    pub timestep: f64,
    pub latent: Tensor<B>,        // x_t (state)
    pub next_latent: Tensor<B>,   // x_{t-1} (action result)
    pub model_output: Tensor<B>,  // ε_θ or v_θ
    pub log_prob: Option<f64>,    // log π(x_{t-1} | x_t), SDE only
}

pub struct DenoiseOutput<B: Backend> {
    pub latent: Tensor<B>,
    pub image: Option<Tensor<B>>,  // decode=true
}

// === Adapter Types ===

pub struct AdapterId(pub u64);

pub struct AdapterConfig {
    pub adapter_type: AdapterType,
    pub scale: f32,
}

pub enum AdapterType { LoRA, LoHA, LoKr, OFT, BOFT, Custom(String) }

pub struct AdapterInfo {
    pub id: AdapterId,
    pub adapter_type: AdapterType,
    pub scale: f32,
    pub path: PathBuf,
}
```

Coverage matrix:

| Method | predict_noise/velocity | sample_trajectories | denoising_step | recompute_log_probs | denoise_to_x0 | resume_denoising | NoiseStrategy | StepModeSchedule |
|--------|----------------------|--------------------|--------------|--------------------|--------------|-----------------|--------------|-----------------|
| DDPO | noise | ✓ | SDE+log_prob | ✓ PPO ratio | — | — | Independent | Uniform(SDE) |
| DanceGRPO | both | ✓ G=12 | SDE+log_prob | ✓ GRPO ratio | — | — | Shared | Uniform(SDE) |
| Flow-GRPO | velocity | ✓ G=24 | SDE+log_prob | ✓ | — | — | Independent | Uniform(SDE) |
| MixGRPO | velocity | ✓ | mixed | ✓ window only | — | — | Independent | PerRange |
| BranchGRPO | noise | ✓ | SDE+log_prob | ✓ | — | ✓ fork | Shared | Uniform(SDE) |
| NeighborGRPO | velocity | ✓ | ODE, no log_prob | ✗ | — | — | Perturbed | Uniform(ODE) |
| DenseGRPO | velocity | ✓ | SDE+log_prob | ✓ | ✓ per-step reward | — | Independent | Uniform(SDE) |

## 10. Server & CLI

### HTTP Server (OpenAI Images API compatible, extended with RL endpoints)

```
POST /v1/images/generations       — txt2img
POST /v1/images/edits             — img2img / inpaint / outpaint / edit
GET  /v1/models                   — list available models
GET  /bocchi/schedulers           — list available schedulers
GET  /bocchi/status               — service status, queue length, VRAM usage

# RL inference endpoints
POST /bocchi/rl/trajectories      — sample trajectories (group/branch/perturbed)
POST /bocchi/rl/log-probs         — recompute log probs on existing trajectory
POST /bocchi/rl/denoise-to-x0     — denoise intermediate latent to x_0
POST /bocchi/rl/predict           — single forward pass (noise/velocity)
POST /bocchi/adapters/load        — load adapter
POST /bocchi/adapters/unload      — unload adapter
GET  /bocchi/adapters             — list loaded adapters
```

Extended fields (negative_prompt, num_steps, guidance, scheduler, seed) in request body alongside standard OpenAI fields.

Tech stack: axum + tokio.

### CLI

```
bocchi generate --prompt "..." --model sdxl --steps 20 --size 1024x1024 -o output.png
bocchi serve --model sdxl --port 8080 --max-concurrent 4
bocchi models list
bocchi convert --from safetensors --input ./model/ --output ./bocchi-model/
bocchi adapter load --path ./lora.safetensors --type lora --scale 0.8
bocchi adapter list
```
