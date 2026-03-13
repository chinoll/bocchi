"""Save aligned reference tensors for component-by-component comparison.

Saves:
1. CLIP: input token IDs + PyTorch output
2. UNet: a fixed latent input + timestep + text_embedding, and PyTorch output
3. VAE: a fixed latent input + PyTorch output

All tensors saved as raw f32 binary (little-endian) for easy loading in Rust.
"""
import torch
import numpy as np
from diffusers import StableDiffusionPipeline, EulerDiscreteScheduler
import os, struct

OUT_DIR = "/tmp/bocchi_ref"
os.makedirs(OUT_DIR, exist_ok=True)

MODEL_ID = "runwayml/stable-diffusion-v1-5"
PROMPT = "a cat"
DEVICE = "cuda"

def save_f32_bin(tensor, path):
    """Save a tensor as raw f32 binary."""
    data = tensor.detach().cpu().float().contiguous().numpy()
    data.tofile(path)
    print(f"  Saved {path}: shape={list(tensor.shape)}, mean={tensor.float().mean().item():.6f}, std={tensor.float().std().item():.6f}")

print("Loading pipeline (f32)...")
pipe = StableDiffusionPipeline.from_pretrained(MODEL_ID, torch_dtype=torch.float32).to(DEVICE)

# === 1. CLIP ===
print("\n=== CLIP Text Encoder ===")
tokens = pipe.tokenizer(PROMPT, padding="max_length", max_length=77, truncation=True, return_tensors="pt")
input_ids = tokens.input_ids.to(DEVICE)
print(f"  Input IDs (first 10): {input_ids[0, :10].tolist()}")

with torch.no_grad():
    clip_output = pipe.text_encoder(input_ids).last_hidden_state

save_f32_bin(clip_output, f"{OUT_DIR}/clip_output.bin")
print(f"  CLIP [0,0,:5]: {clip_output[0, 0, :5].tolist()}")
print(f"  CLIP [0,1,:5]: {clip_output[0, 1, :5].tolist()}")

# Uncond
uncond_tokens = pipe.tokenizer("", padding="max_length", max_length=77, truncation=True, return_tensors="pt")
uncond_ids = uncond_tokens.input_ids.to(DEVICE)
with torch.no_grad():
    uncond_output = pipe.text_encoder(uncond_ids).last_hidden_state
save_f32_bin(uncond_output, f"{OUT_DIR}/uncond_output.bin")

# === 2. UNet single step ===
print("\n=== UNet Single Step ===")
# Use a FIXED latent (zeros + small values for reproducibility)
torch.manual_seed(42)
fixed_latent = torch.randn(1, 4, 64, 64, device=DEVICE, dtype=torch.float32)

# Use integer timestep 500 (mid-range, avoids interpolation issues)
t = torch.tensor([500], dtype=torch.long, device=DEVICE)

save_f32_bin(fixed_latent, f"{OUT_DIR}/unet_input_latent.bin")

with torch.no_grad():
    unet_cond = pipe.unet(fixed_latent, t, encoder_hidden_states=clip_output).sample
    unet_uncond = pipe.unet(fixed_latent, t, encoder_hidden_states=uncond_output).sample

save_f32_bin(unet_cond, f"{OUT_DIR}/unet_output_cond.bin")
save_f32_bin(unet_uncond, f"{OUT_DIR}/unet_output_uncond.bin")
print(f"  UNet cond [0,0,0,:5]: {unet_cond[0, 0, 0, :5].tolist()}")
print(f"  UNet uncond [0,0,0,:5]: {unet_uncond[0, 0, 0, :5].tolist()}")

# === 3. VAE decoder ===
print("\n=== VAE Decoder ===")
# Use a fixed latent
torch.manual_seed(123)
vae_input = torch.randn(1, 4, 64, 64, device=DEVICE, dtype=torch.float32)
save_f32_bin(vae_input, f"{OUT_DIR}/vae_input.bin")

with torch.no_grad():
    # VAE decode expects latent / 0.18215
    vae_output = pipe.vae.decode(vae_input / 0.18215).sample

save_f32_bin(vae_output, f"{OUT_DIR}/vae_output.bin")
print(f"  VAE output [0,0,0,:5]: {vae_output[0, 0, 0, :5].tolist()}")
print(f"  VAE output [0,1,0,:5]: {vae_output[0, 1, 0, :5].tolist()}")

# === 4. Full pipeline reference ===
print("\n=== Full Pipeline (20 steps) ===")
scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config)
pipe.scheduler = scheduler
with torch.no_grad():
    result = pipe(PROMPT, num_inference_steps=20, guidance_scale=7.5, generator=torch.Generator(device=DEVICE).manual_seed(42))
    result.images[0].save(f"{OUT_DIR}/pytorch_full.png")
print(f"  Full pipeline image saved.")

print(f"\nAll reference files in {OUT_DIR}/")
