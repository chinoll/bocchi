"""Generate PyTorch reference outputs for component-by-component comparison.

Saves intermediate tensors from each SD 1.5 component to .npy files:
1. CLIP text encoder output
2. UNet single-step output (step 1 at t=950)
3. VAE decoder output from a fixed latent

Usage:
    python scripts/compare_pytorch.py
"""

import torch
import numpy as np
from diffusers import StableDiffusionPipeline, EulerDiscreteScheduler
from transformers import CLIPTokenizer, CLIPTextModel
import os

OUT_DIR = "/tmp/bocchi_ref"
os.makedirs(OUT_DIR, exist_ok=True)

MODEL_ID = "runwayml/stable-diffusion-v1-5"
PROMPT = "a cat"
SEED = 42
NUM_STEPS = 20
DEVICE = "cuda"

print("Loading pipeline...")
pipe = StableDiffusionPipeline.from_pretrained(
    MODEL_ID, torch_dtype=torch.float32
)
pipe = pipe.to(DEVICE)

scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config)
pipe.scheduler = scheduler

# === 1. CLIP text encoder ===
print("\n=== CLIP Text Encoder ===")
tokenizer = pipe.tokenizer
text_encoder = pipe.text_encoder

tokens = tokenizer(
    PROMPT,
    padding="max_length",
    max_length=77,
    truncation=True,
    return_tensors="pt",
)
input_ids = tokens.input_ids.to(DEVICE)
print(f"  Input IDs: {input_ids[0, :10].tolist()}...")

with torch.no_grad():
    text_output = text_encoder(input_ids)
    text_embeddings = text_output.last_hidden_state

print(f"  Text embeddings shape: {text_embeddings.shape}")
print(f"  Text embeddings [0,0,:5]: {text_embeddings[0, 0, :5].tolist()}")
print(f"  Text embeddings [0,1,:5]: {text_embeddings[0, 1, :5].tolist()}")
print(f"  Text embeddings mean: {text_embeddings.mean().item():.6f}")
print(f"  Text embeddings std: {text_embeddings.std().item():.6f}")

np.save(f"{OUT_DIR}/clip_input_ids.npy", input_ids.cpu().numpy())
np.save(f"{OUT_DIR}/clip_output.npy", text_embeddings.cpu().numpy())

# Also get unconditional embedding
uncond_tokens = tokenizer(
    "",
    padding="max_length",
    max_length=77,
    truncation=True,
    return_tensors="pt",
)
uncond_ids = uncond_tokens.input_ids.to(DEVICE)
with torch.no_grad():
    uncond_output = text_encoder(uncond_ids)
    uncond_embeddings = uncond_output.last_hidden_state

np.save(f"{OUT_DIR}/clip_uncond_output.npy", uncond_embeddings.cpu().numpy())
print(f"  Uncond embeddings [0,0,:5]: {uncond_embeddings[0, 0, :5].tolist()}")

# === 2. Scheduler setup ===
print("\n=== Scheduler ===")
scheduler.set_timesteps(NUM_STEPS, device=DEVICE)
timesteps = scheduler.timesteps
sigmas = scheduler.sigmas

print(f"  Timesteps: {timesteps[:5].tolist()}...")
print(f"  Sigmas[:5]: {sigmas[:5].tolist()}")
print(f"  init_noise_sigma: {scheduler.init_noise_sigma}")

np.save(f"{OUT_DIR}/timesteps.npy", timesteps.cpu().numpy())
np.save(f"{OUT_DIR}/sigmas.npy", sigmas.cpu().numpy())

# === 3. Initial latent ===
print("\n=== Initial Latent ===")
generator = torch.Generator(device=DEVICE).manual_seed(SEED)
latent_shape = (1, 4, 64, 64)
latent = torch.randn(latent_shape, generator=generator, device=DEVICE, dtype=torch.float32)
latent_scaled = latent * scheduler.init_noise_sigma

print(f"  Latent shape: {latent.shape}")
print(f"  Latent mean: {latent.mean().item():.6f}")
print(f"  Latent std: {latent.std().item():.6f}")
print(f"  Scaled latent mean: {latent_scaled.mean().item():.6f}")
print(f"  Scaled latent std: {latent_scaled.std().item():.6f}")

np.save(f"{OUT_DIR}/initial_latent.npy", latent.cpu().numpy())
np.save(f"{OUT_DIR}/initial_latent_scaled.npy", latent_scaled.cpu().numpy())

# === 4. UNet single step ===
print("\n=== UNet (Step 1, t=950) ===")
unet = pipe.unet
t = timesteps[0]

with torch.no_grad():
    # scale_model_input is needed for proper Euler step tracking
    latent_model_input = scheduler.scale_model_input(latent_scaled, t)
    # Conditional prediction
    noise_pred_cond = unet(latent_model_input, t, encoder_hidden_states=text_embeddings).sample
    # Unconditional prediction
    noise_pred_uncond = unet(latent_model_input, t, encoder_hidden_states=uncond_embeddings).sample

print(f"  Noise pred cond shape: {noise_pred_cond.shape}")
print(f"  Noise pred cond mean: {noise_pred_cond.mean().item():.6f}")
print(f"  Noise pred cond std: {noise_pred_cond.std().item():.6f}")
print(f"  Noise pred uncond mean: {noise_pred_uncond.mean().item():.6f}")

# CFG
guidance_scale = 7.5
noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_cond - noise_pred_uncond)
print(f"  Guided noise mean: {noise_pred.mean().item():.6f}")
print(f"  Guided noise std: {noise_pred.std().item():.6f}")

np.save(f"{OUT_DIR}/unet_cond_step1.npy", noise_pred_cond.cpu().numpy())
np.save(f"{OUT_DIR}/unet_uncond_step1.npy", noise_pred_uncond.cpu().numpy())
np.save(f"{OUT_DIR}/unet_guided_step1.npy", noise_pred.cpu().numpy())

# === 5. Scheduler step ===
print("\n=== Scheduler Step ===")
step_output = scheduler.step(noise_pred, t, latent_scaled)
prev_sample = step_output.prev_sample

print(f"  Prev sample mean: {prev_sample.mean().item():.6f}")
print(f"  Prev sample std: {prev_sample.std().item():.6f}")

np.save(f"{OUT_DIR}/scheduler_step1_output.npy", prev_sample.cpu().numpy())

# === 6. Full denoising loop ===
print("\n=== Full Denoising Loop ===")
# Reset scheduler state (step_index) for clean loop
scheduler.set_timesteps(NUM_STEPS, device=DEVICE)
latent_loop = latent_scaled.clone()
for i, t in enumerate(timesteps):
    with torch.no_grad():
        # scale_model_input is required for Euler scheduler step tracking
        latent_input = scheduler.scale_model_input(latent_loop, t)
        cond = unet(latent_input, t, encoder_hidden_states=text_embeddings).sample
        uncond = unet(latent_input, t, encoder_hidden_states=uncond_embeddings).sample
    guided = uncond + guidance_scale * (cond - uncond)
    latent_loop = scheduler.step(guided, t, latent_loop).prev_sample
    if i < 3 or i == len(timesteps) - 1:
        print(f"  Step {i+1}: latent mean={latent_loop.mean().item():.6f}, std={latent_loop.std().item():.6f}")

np.save(f"{OUT_DIR}/final_latent.npy", latent_loop.cpu().numpy())
print(f"  Final latent mean: {latent_loop.mean().item():.6f}")
print(f"  Final latent std: {latent_loop.std().item():.6f}")

# === 7. VAE decode ===
print("\n=== VAE Decoder ===")
vae = pipe.vae

with torch.no_grad():
    decoded = vae.decode(latent_loop / 0.18215).sample

print(f"  Decoded shape: {decoded.shape}")
print(f"  Decoded min: {decoded.min().item():.4f}")
print(f"  Decoded max: {decoded.max().item():.4f}")
print(f"  Decoded mean: {decoded.mean().item():.6f}")

np.save(f"{OUT_DIR}/vae_decoded.npy", decoded.cpu().numpy())

# Convert to image and save
image = (decoded / 2 + 0.5).clamp(0, 1)
image = (image[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
from PIL import Image
Image.fromarray(image).save(f"{OUT_DIR}/pytorch_reference.png")
print(f"\nPyTorch reference image saved to {OUT_DIR}/pytorch_reference.png")

# Also test VAE with a fixed known latent
print("\n=== VAE Decoder (fixed latent) ===")
fixed_latent = torch.randn(1, 4, 64, 64, generator=torch.Generator(device=DEVICE).manual_seed(0), device=DEVICE)
np.save(f"{OUT_DIR}/vae_fixed_input.npy", fixed_latent.cpu().numpy())

with torch.no_grad():
    fixed_decoded = vae.decode(fixed_latent / 0.18215).sample

np.save(f"{OUT_DIR}/vae_fixed_output.npy", fixed_decoded.cpu().numpy())
print(f"  Fixed decoded mean: {fixed_decoded.mean().item():.6f}")
print(f"  Fixed decoded std: {fixed_decoded.std().item():.6f}")

print("\nDone! Reference tensors saved to", OUT_DIR)
