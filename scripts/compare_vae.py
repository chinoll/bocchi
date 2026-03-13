"""Compare VAE decoder output between PyTorch and bocchi.

This takes the simplest approach: run the PyTorch VAE decoder on a fixed input,
save both input and expected output, then have bocchi run the same input
through its VAE and save the output. Then this script compares them.

Step 1: This script generates the PyTorch reference (already done in save_reference_inputs.py)
Step 2: Run bocchi with --vae-test flag to decode the same input
Step 3: Compare the two outputs
"""
import numpy as np
import sys

REF_DIR = "/tmp/bocchi_ref"

# Load PyTorch VAE reference
vae_in = np.fromfile(f"{REF_DIR}/vae_input.bin", dtype=np.float32).reshape(1, 4, 64, 64)
vae_ref = np.fromfile(f"{REF_DIR}/vae_output.bin", dtype=np.float32).reshape(1, 3, 512, 512)

print("=== PyTorch VAE Reference ===")
print(f"  Input shape: {vae_in.shape}, mean={vae_in.mean():.6f}, std={vae_in.std():.6f}")
print(f"  Output shape: {vae_ref.shape}, mean={vae_ref.mean():.6f}, std={vae_ref.std():.6f}")
print(f"  Output [0,0,0,:5]: {vae_ref[0, 0, 0, :5]}")
print(f"  Output [0,1,0,:5]: {vae_ref[0, 1, 0, :5]}")

# Check if bocchi output exists
bocchi_path = f"{REF_DIR}/bocchi_vae_output.bin"
try:
    vae_bocchi = np.fromfile(bocchi_path, dtype=np.float32).reshape(1, 3, 512, 512)
    print(f"\n=== Bocchi VAE Output ===")
    print(f"  Output shape: {vae_bocchi.shape}, mean={vae_bocchi.mean():.6f}, std={vae_bocchi.std():.6f}")
    print(f"  Output [0,0,0,:5]: {vae_bocchi[0, 0, 0, :5]}")
    print(f"  Output [0,1,0,:5]: {vae_bocchi[0, 1, 0, :5]}")

    # Compare
    diff = np.abs(vae_ref - vae_bocchi)
    print(f"\n=== Comparison ===")
    print(f"  Max abs diff: {diff.max():.6f}")
    print(f"  Mean abs diff: {diff.mean():.6f}")
    print(f"  Relative error: {(diff / (np.abs(vae_ref) + 1e-8)).mean():.6f}")

    if diff.max() < 0.01:
        print("  ✓ VAE outputs match closely!")
    elif diff.max() < 0.1:
        print("  ~ VAE outputs roughly match (small numerical differences)")
    else:
        print("  ✗ VAE outputs differ significantly!")
        # Find where the biggest differences are
        idx = np.unravel_index(np.argmax(diff), diff.shape)
        print(f"  Biggest diff at {idx}: pytorch={vae_ref[idx]:.6f}, bocchi={vae_bocchi[idx]:.6f}")
except FileNotFoundError:
    print(f"\nBocchi output not found at {bocchi_path}")
    print("Run bocchi with VAE test mode first to generate it.")
