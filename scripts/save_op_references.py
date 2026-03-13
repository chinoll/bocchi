"""Save reference inputs/outputs for individual operations.

Tests basic building blocks against PyTorch to find which operation diverges:
1. LayerNorm
2. Linear (matmul + bias)
3. Attention (single-head, multi-head)
4. CLIP per-layer outputs
5. UNet timestep embedding

All tensors saved as raw f32 binary (little-endian).
"""
import torch
import torch.nn as nn
import numpy as np
import os

OUT_DIR = "/tmp/bocchi_ref/ops"
os.makedirs(OUT_DIR, exist_ok=True)

def save(tensor, path):
    data = tensor.detach().cpu().float().contiguous().numpy()
    data.tofile(path)
    print(f"  Saved {path}: shape={list(tensor.shape)}, mean={tensor.float().mean().item():.6f}, std={tensor.float().std().item():.6f}")

# ============================================================
# 1. LayerNorm test
# ============================================================
print("=== LayerNorm ===")
torch.manual_seed(42)
ln_input = torch.randn(77, 768)
ln = nn.LayerNorm(768, eps=1e-5)
# Use specific weights (not random) to match what CLIP would have
ln.weight.data = torch.ones(768) * 1.0  # gamma = 1
ln.bias.data = torch.zeros(768)  # beta = 0

with torch.no_grad():
    ln_output = ln(ln_input)

save(ln_input, f"{OUT_DIR}/ln_input.bin")
save(ln_output, f"{OUT_DIR}/ln_output.bin")
save(ln.weight.data, f"{OUT_DIR}/ln_weight.bin")
save(ln.bias.data, f"{OUT_DIR}/ln_bias.bin")

# Also test with real CLIP layer_norm weights
print("\n=== LayerNorm (with non-trivial weights) ===")
torch.manual_seed(123)
ln2_input = torch.randn(77, 768) * 0.02  # small values like CLIP embeddings
ln2 = nn.LayerNorm(768, eps=1e-5)
torch.manual_seed(456)
ln2.weight.data = torch.randn(768) * 0.1 + 1.0  # gamma ~ 1
ln2.bias.data = torch.randn(768) * 0.01  # beta ~ 0

with torch.no_grad():
    ln2_output = ln2(ln2_input)

save(ln2_input, f"{OUT_DIR}/ln2_input.bin")
save(ln2_output, f"{OUT_DIR}/ln2_output.bin")
save(ln2.weight.data, f"{OUT_DIR}/ln2_weight.bin")
save(ln2.bias.data, f"{OUT_DIR}/ln2_bias.bin")

# ============================================================
# 2. Linear (matmul + bias) test
# ============================================================
print("\n=== Linear ===")
torch.manual_seed(42)
lin_input = torch.randn(77, 768)
linear = nn.Linear(768, 768)

with torch.no_grad():
    lin_output = linear(lin_input)

save(lin_input, f"{OUT_DIR}/linear_input.bin")
save(lin_output, f"{OUT_DIR}/linear_output.bin")
save(linear.weight.data, f"{OUT_DIR}/linear_weight.bin")  # [out, in] = [768, 768]
save(linear.bias.data, f"{OUT_DIR}/linear_bias.bin")  # [768]

# Also test raw matmul without bias
print("\n=== Matmul ===")
torch.manual_seed(42)
mm_a = torch.randn(77, 768)
mm_b = torch.randn(768, 768)
mm_out = mm_a @ mm_b

save(mm_a, f"{OUT_DIR}/mm_a.bin")
save(mm_b, f"{OUT_DIR}/mm_b.bin")
save(mm_out, f"{OUT_DIR}/mm_out.bin")

# ============================================================
# 3. Softmax test
# ============================================================
print("\n=== Softmax ===")
torch.manual_seed(42)
sm_input = torch.randn(12, 77, 77)  # like attention scores
sm_output = torch.softmax(sm_input, dim=-1)

save(sm_input, f"{OUT_DIR}/softmax_input.bin")
save(sm_output, f"{OUT_DIR}/softmax_output.bin")

# ============================================================
# 3a. GroupNorm test
# ============================================================
print("\n=== GroupNorm ===")
torch.manual_seed(42)
gn_input = torch.randn(1, 320, 64, 64)  # like UNet down_block_0 input
gn = nn.GroupNorm(32, 320, eps=1e-5)  # SD1.5 uses 32 groups
# Use specific weights
torch.manual_seed(99)
gn.weight.data = torch.randn(320) * 0.1 + 1.0
gn.bias.data = torch.randn(320) * 0.01

with torch.no_grad():
    gn_output = gn(gn_input)

save(gn_input, f"{OUT_DIR}/gn_input.bin")
save(gn_output, f"{OUT_DIR}/gn_output.bin")
save(gn.weight.data, f"{OUT_DIR}/gn_weight.bin")
save(gn.bias.data, f"{OUT_DIR}/gn_bias.bin")

# ============================================================
# 3aa. GEGLU (FeedForward) test
# ============================================================
print("\n=== GEGLU ===")
torch.manual_seed(42)
geglu_input = torch.randn(1, 64, 320)
# GEGLU: linear projects to 2*inner_dim, then splits and applies GELU gate
inner_dim = 320 * 4  # 1280
geglu_linear = nn.Linear(320, inner_dim * 2)  # projects to 2560
geglu_out_linear = nn.Linear(inner_dim, 320)

with torch.no_grad():
    projected = geglu_linear(geglu_input)  # [1, 64, 2560]
    x1, gate = projected.chunk(2, dim=-1)  # each [1, 64, 1280]
    geglu_gated = x1 * torch.nn.functional.gelu(gate)  # [1, 64, 1280]
    geglu_output = geglu_out_linear(geglu_gated)  # [1, 64, 320]

save(geglu_input, f"{OUT_DIR}/geglu_input.bin")
save(geglu_output, f"{OUT_DIR}/geglu_output.bin")
save(geglu_linear.weight.data, f"{OUT_DIR}/geglu_proj_weight.bin")
save(geglu_linear.bias.data, f"{OUT_DIR}/geglu_proj_bias.bin")
save(geglu_out_linear.weight.data, f"{OUT_DIR}/geglu_out_weight.bin")
save(geglu_out_linear.bias.data, f"{OUT_DIR}/geglu_out_bias.bin")

# ============================================================
# 3ab. Conv2d test
# ============================================================
print("\n=== Conv2d ===")
torch.manual_seed(42)
conv_input = torch.randn(1, 4, 8, 8)  # small test, like UNet conv_in input
conv = nn.Conv2d(4, 320, kernel_size=3, padding=1, stride=1)

with torch.no_grad():
    conv_output = conv(conv_input)

save(conv_input, f"{OUT_DIR}/conv_input.bin")
save(conv_output, f"{OUT_DIR}/conv_output.bin")
save(conv.weight.data, f"{OUT_DIR}/conv_weight.bin")  # [320, 4, 3, 3]
save(conv.bias.data, f"{OUT_DIR}/conv_bias.bin")  # [320]

# Also test strided conv (like downsampler)
print("\n=== Conv2d (stride=2) ===")
torch.manual_seed(42)
conv2_input = torch.randn(1, 320, 16, 16)
conv2 = nn.Conv2d(320, 320, kernel_size=3, padding=1, stride=2)

with torch.no_grad():
    conv2_output = conv2(conv2_input)

save(conv2_input, f"{OUT_DIR}/conv2_input.bin")
save(conv2_output, f"{OUT_DIR}/conv2_output.bin")
save(conv2.weight.data, f"{OUT_DIR}/conv2_weight.bin")  # [320, 320, 3, 3]
save(conv2.bias.data, f"{OUT_DIR}/conv2_bias.bin")  # [320]

# ============================================================
# 3ac. SiLU test
# ============================================================
print("\n=== SiLU ===")
torch.manual_seed(42)
silu_input = torch.randn(1, 320, 8, 8)
silu_output = torch.nn.functional.silu(silu_input)

save(silu_input, f"{OUT_DIR}/silu_input.bin")
save(silu_output, f"{OUT_DIR}/silu_output.bin")

# ============================================================
# 3ad. ResNet block test (single block from actual UNet)
# ============================================================
print("\n=== ResNet Block ===")
from diffusers import StableDiffusionPipeline

MODEL_ID_RESNET = "runwayml/stable-diffusion-v1-5"
pipe_rn = StableDiffusionPipeline.from_pretrained(MODEL_ID_RESNET, torch_dtype=torch.float32).to("cuda")

# Extract the first ResNet block from down_block_0
resnet_block = pipe_rn.unet.down_blocks[0].resnets[0]

torch.manual_seed(42)
resnet_input = torch.randn(1, 320, 64, 64, device="cuda")
# Time embedding from t=500
t = torch.tensor([500], dtype=torch.long, device="cuda")
with torch.no_grad():
    t_emb = pipe_rn.unet.time_proj(t).float()
    t_emb = pipe_rn.unet.time_embedding(t_emb)

with torch.no_grad():
    resnet_output = resnet_block(resnet_input, t_emb)

save(resnet_input, f"{OUT_DIR}/resnet_input.bin")
save(t_emb, f"{OUT_DIR}/resnet_temb.bin")
save(resnet_output, f"{OUT_DIR}/resnet_output.bin")

# ============================================================
# 3b. Multi-head Attention test
# ============================================================
print("\n=== Multi-Head Attention ===")
torch.manual_seed(42)

# Self-attention: Q=K=V from same source, like UNet down_block_0
# [1, 4096, 320] with num_heads=40, head_dim=8
mha_batch = 1
mha_seq = 64  # use small seq to save memory (not 4096)
mha_dim = 320
mha_num_heads = 40
mha_head_dim = mha_dim // mha_num_heads  # 8

mha_q = torch.randn(mha_batch, mha_seq, mha_dim)
mha_k = torch.randn(mha_batch, mha_seq, mha_dim)
mha_v = torch.randn(mha_batch, mha_seq, mha_dim)

# Manual multi-head attention (same as what our Rust code should do):
# 1. Reshape [B, S, H*D] -> [B, S, H, D] -> [B, H, S, D] -> [B*H, S, D]
def manual_mha(q, k, v, num_heads):
    B, S_q, D = q.shape
    S_k = k.shape[1]
    head_dim = D // num_heads

    # Reshape to multi-head
    q_mh = q.view(B, S_q, num_heads, head_dim).permute(0, 2, 1, 3).reshape(B * num_heads, S_q, head_dim)
    k_mh = k.view(B, S_k, num_heads, head_dim).permute(0, 2, 1, 3).reshape(B * num_heads, S_k, head_dim)
    v_mh = v.view(B, S_k, num_heads, head_dim).permute(0, 2, 1, 3).reshape(B * num_heads, S_k, head_dim)

    # Compute attention
    scale = 1.0 / (head_dim ** 0.5)
    scores = torch.bmm(q_mh, k_mh.transpose(-2, -1)) * scale
    attn_weights = torch.softmax(scores, dim=-1)
    attn_output = torch.bmm(attn_weights, v_mh)

    # Reshape back: [B*H, S_q, D] -> [B, H, S_q, D] -> [B, S_q, H, D] -> [B, S_q, H*D]
    attn_output = attn_output.view(B, num_heads, S_q, head_dim).permute(0, 2, 1, 3).reshape(B, S_q, D)
    return attn_output

with torch.no_grad():
    mha_output = manual_mha(mha_q, mha_k, mha_v, mha_num_heads)

save(mha_q, f"{OUT_DIR}/mha_q.bin")
save(mha_k, f"{OUT_DIR}/mha_k.bin")
save(mha_v, f"{OUT_DIR}/mha_v.bin")
save(mha_output, f"{OUT_DIR}/mha_output.bin")

# Also test cross-attention: Q=[1, 64, 320], KV=[1, 77, 320]
print("\n=== Cross-Attention ===")
torch.manual_seed(123)
ca_q = torch.randn(1, 64, 320)
ca_k = torch.randn(1, 77, 320)
ca_v = torch.randn(1, 77, 320)

with torch.no_grad():
    ca_output = manual_mha(ca_q, ca_k, ca_v, mha_num_heads)

save(ca_q, f"{OUT_DIR}/ca_q.bin")
save(ca_k, f"{OUT_DIR}/ca_k.bin")
save(ca_v, f"{OUT_DIR}/ca_v.bin")
save(ca_output, f"{OUT_DIR}/ca_output.bin")

# ============================================================
# 4. CLIP per-layer outputs
# ============================================================
print("\n=== CLIP Per-Layer ===")
from diffusers import StableDiffusionPipeline

MODEL_ID = "runwayml/stable-diffusion-v1-5"
pipe = StableDiffusionPipeline.from_pretrained(MODEL_ID, torch_dtype=torch.float32).to("cuda")

PROMPT = "a cat"
tokens = pipe.tokenizer(PROMPT, padding="max_length", max_length=77, truncation=True, return_tensors="pt")
input_ids = tokens.input_ids.to("cuda")

# Hook into each layer to capture intermediate outputs
layer_outputs = {}

def make_hook(name):
    def hook(module, input, output):
        # CLIP encoder layers return (hidden_states, ...) tuple
        if isinstance(output, tuple):
            layer_outputs[name] = output[0].detach().cpu().float()
        else:
            layer_outputs[name] = output.detach().cpu().float()
    return hook

# Register hooks
text_model = pipe.text_encoder.text_model
hooks = []
for i, layer in enumerate(text_model.encoder.layers):
    hooks.append(layer.register_forward_hook(make_hook(f"layer_{i}")))

# Also hook embeddings
def emb_hook(module, input, output):
    layer_outputs["embeddings"] = output.detach().cpu().float()
hooks.append(text_model.embeddings.register_forward_hook(emb_hook))

# Run forward
with torch.no_grad():
    clip_output = pipe.text_encoder(input_ids).last_hidden_state

# Save all intermediate outputs
save(layer_outputs["embeddings"], f"{OUT_DIR}/clip_embeddings.bin")
for i in range(12):
    key = f"layer_{i}"
    if key in layer_outputs:
        save(layer_outputs[key], f"{OUT_DIR}/clip_{key}.bin")

save(clip_output.cpu().float(), f"{OUT_DIR}/clip_final.bin")

# Clean up hooks
for h in hooks:
    h.remove()

# ============================================================
# 5. UNet timestep embedding
# ============================================================
print("\n=== UNet Timestep Embedding ===")
unet = pipe.unet

# Save sinusoidal embedding for t=500
t = torch.tensor([500], dtype=torch.long, device="cuda")

# Reproduce sinusoidal embedding
def get_sinusoidal_embedding(timestep, dim):
    half_dim = dim // 2
    emb = torch.exp(
        -torch.arange(half_dim, device="cuda", dtype=torch.float32) *
        (torch.log(torch.tensor(10000.0)) / (half_dim - 1))
    )
    emb = timestep.float().unsqueeze(1) * emb.unsqueeze(0)
    emb = torch.cat([torch.cos(emb), torch.sin(emb)], dim=-1)
    return emb

sin_emb = get_sinusoidal_embedding(t, 320)
save(sin_emb, f"{OUT_DIR}/unet_sin_emb_t500.bin")

# Run through time_embedding MLP
with torch.no_grad():
    t_emb = unet.time_proj(t)
    t_emb = t_emb.to(dtype=torch.float32)
    t_emb = unet.time_embedding(t_emb)

save(unet.time_proj(t).float(), f"{OUT_DIR}/unet_time_proj.bin")
save(t_emb, f"{OUT_DIR}/unet_time_emb_mlp.bin")

# ============================================================
# 6. UNet per-block outputs (first down block only for quick test)
# ============================================================
print("\n=== UNet Per-Block (conv_in + down_block_0) ===")

torch.manual_seed(42)
unet_input = torch.randn(1, 4, 64, 64, device="cuda", dtype=torch.float32)
clip_emb = pipe.text_encoder(input_ids).last_hidden_state.float()

block_outputs = {}

def make_block_hook(name):
    def hook(module, input, output):
        if isinstance(output, tuple):
            block_outputs[name] = output[0].detach().cpu().float()
        else:
            block_outputs[name] = output.detach().cpu().float()
    return hook

def register_all_hooks(unet_model):
    hooks_list = []
    hooks_list.append(unet_model.conv_in.register_forward_hook(make_block_hook("conv_in")))
    for i, block in enumerate(unet_model.down_blocks):
        hooks_list.append(block.register_forward_hook(make_block_hook(f"down_block_{i}")))
        if i == 0 and hasattr(block, 'resnets'):
            for j, resnet in enumerate(block.resnets):
                hooks_list.append(resnet.register_forward_hook(make_block_hook(f"db0_resnet_{j}")))
            if hasattr(block, 'attentions'):
                for j, attn in enumerate(block.attentions):
                    hooks_list.append(attn.register_forward_hook(make_block_hook(f"db0_attn_{j}")))
            if hasattr(block, 'downsamplers') and block.downsamplers is not None:
                for j, ds in enumerate(block.downsamplers):
                    hooks_list.append(ds.register_forward_hook(make_block_hook(f"db0_downsample_{j}")))
    hooks_list.append(unet_model.mid_block.register_forward_hook(make_block_hook("mid_block")))
    for i, block in enumerate(unet_model.up_blocks):
        hooks_list.append(block.register_forward_hook(make_block_hook(f"up_block_{i}")))
    return hooks_list

# --- COND run ---
bhooks = register_all_hooks(unet)

with torch.no_grad():
    unet_out = unet(unet_input, t, encoder_hidden_states=clip_emb).sample

for name, tensor in sorted(block_outputs.items()):
    save(tensor, f"{OUT_DIR}/unet_{name}.bin")
save(unet_out.cpu().float(), f"{OUT_DIR}/unet_final.bin")

for h in bhooks:
    h.remove()

# --- UNCOND run (empty prompt) ---
print("\n=== UNet Per-Block (UNCOND) ===")
block_outputs.clear()
uncond_tokens = pipe.tokenizer("", padding="max_length", max_length=77, truncation=True, return_tensors="pt")
uncond_ids = uncond_tokens.input_ids.to("cuda")
with torch.no_grad():
    uncond_clip = pipe.text_encoder(uncond_ids).last_hidden_state.float()

save(uncond_clip, f"{OUT_DIR}/uncond_clip.bin")

bhooks2 = register_all_hooks(unet)

with torch.no_grad():
    unet_out_uncond = unet(unet_input, t, encoder_hidden_states=uncond_clip).sample

for name, tensor in sorted(block_outputs.items()):
    save(tensor, f"{OUT_DIR}/unet_uncond_{name}.bin")
save(unet_out_uncond.cpu().float(), f"{OUT_DIR}/unet_uncond_final.bin")

for h in bhooks2:
    h.remove()

# --- Detailed Transformer2D internals (uncond, down_block_0, attn_0) ---
print("\n=== Transformer2D Internals (uncond, db0, attn_0) ===")
block_outputs.clear()
t2d = pipe.unet.down_blocks[0].attentions[0]

# Hook into Transformer2D internals
t2d_hooks = []
t2d_hooks.append(t2d.norm.register_forward_hook(make_block_hook("t2d_norm")))
t2d_hooks.append(t2d.proj_in.register_forward_hook(make_block_hook("t2d_proj_in")))
t2d_hooks.append(t2d.proj_out.register_forward_hook(make_block_hook("t2d_proj_out")))
# BasicTransformerBlock internals
btb = t2d.transformer_blocks[0]
t2d_hooks.append(btb.norm1.register_forward_hook(make_block_hook("t2d_btb_norm1")))
t2d_hooks.append(btb.attn1.register_forward_hook(make_block_hook("t2d_btb_self_attn")))
t2d_hooks.append(btb.norm2.register_forward_hook(make_block_hook("t2d_btb_norm2")))
t2d_hooks.append(btb.attn2.register_forward_hook(make_block_hook("t2d_btb_cross_attn")))
t2d_hooks.append(btb.norm3.register_forward_hook(make_block_hook("t2d_btb_norm3")))
t2d_hooks.append(btb.ff.register_forward_hook(make_block_hook("t2d_btb_ff")))

# Run UNet again with uncond to capture these
with torch.no_grad():
    _ = unet(unet_input, t, encoder_hidden_states=uncond_clip).sample

for name, tensor in sorted(block_outputs.items()):
    save(tensor, f"{OUT_DIR}/unet_{name}.bin")

for h in t2d_hooks:
    h.remove()

print(f"\nAll op reference files saved to {OUT_DIR}/")
