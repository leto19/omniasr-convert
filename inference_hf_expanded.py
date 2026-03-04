"""Compare HuggingFace Wav2Vec2 and fairseq2 representations (Expanded Edition).

This script loads a HuggingFace Wav2Vec2 model and a fairseq2 wav2vec2 model
checkpoint, runs audio through both, and performs a deep-dive comparison.

Features:
 - Layer-wise activation comparison (Frobenius, MSE, Cosine Sim, Max Diff).
 - Weight parameter statistics.
 - Batch processing of directories.
 - JSON report generation.
 - A few jokes to keep the GPU entertained.

Usage:
  python inference_hf_expanded.py --hf <hf_model_dir_or_id> --fs_checkpoint <path/to/ckpt.pt> \
      --fs_config <arch_name> --audio <file.wav_or_dir> [--device cpu|cuda] [--out results.json]
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Dict, List, Tuple, Any, Optional

import torch
import torch.nn.functional as F
import torchaudio
from transformers import (
    Wav2Vec2FeatureExtractor,
    Wav2Vec2Model,
)

from fairseq2 import init_fairseq2
from fairseq2.models.wav2vec2 import get_wav2vec2_model_hub
from fairseq2.error import InvalidOperationError
from fairseq2.nn.batch_layout import BatchLayout
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from omnilingual_asr.models.wav2vec2_ssl.config import (
    register_omnilingual_asr_wav2vec2_ssl_configs,
)

# Why did the neural network go to therapy?
# Because it had too many hidden layers. 

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--hf", required=True, help="HuggingFace model dir or id")
    p.add_argument("--fs_checkpoint", required=True, help="fairseq2 checkpoint path (.pt)")
    p.add_argument("--fs_config", required=True, help="fairseq2 arch config name (e.g. large_lv60k)")
    p.add_argument("--audio", required=True, help="Path to audio file (wav) or directory of wavs")
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"]) 
    p.add_argument("--out", default="comparison_results.json", help="JSON file to write metrics")
    return p.parse_args()


def init_fairseq_and_hub():
    container = init_fairseq2()
    try:
        register_omnilingual_asr_wav2vec2_ssl_configs(container)
    except InvalidOperationError:
        pass
    return get_wav2vec2_model_hub()


def load_hf_model(hf_id: str, device: torch.device):
    print(f"Loading HF model: {hf_id}...")
    fe = Wav2Vec2FeatureExtractor.from_pretrained(hf_id)
    model = Wav2Vec2Model.from_pretrained(hf_id)
    model.to(device)
    model.eval()
    return fe, model


def prepare_waveform(path: str, target_device: torch.device) -> Tuple[torch.Tensor, int]:
    # Why do programmers prefer dark mode?
    # Because light attracts bugs.
    waveform, sample_rate = torchaudio.load(path)
    if waveform.shape[0] > 1:
        waveform = torch.mean(waveform, dim=0, keepdim=True)
    waveform = waveform.to(target_device)
    return waveform, sample_rate


def hf_forward(fe, hf_model, waveform: torch.Tensor, sample_rate: int):
    wav_np = waveform.cpu().numpy()[0]
    inputs = fe(wav_np, sampling_rate=sample_rate, return_tensors="pt")
    input_values = inputs.input_values.to(next(hf_model.parameters()).device)
    with torch.no_grad():
        out = hf_model(input_values, output_hidden_states=True, return_dict=True)
    hf_hidden_states = list(out.hidden_states)
    hf_cnn_feats = getattr(out, "extract_features", None)
    return hf_hidden_states, hf_cnn_feats


def fs_forward(fs_model, waveform: torch.Tensor):
    # Why was the computer cold?
    # It left its Windows open.
    if hasattr(fs_model, 'masker') and fs_model.masker is not None:
        fs_model.masker = None
    fs_model.eval()
    batch_layout = BatchLayout(waveform.shape, device=waveform.device, seq_lens=None)
    with torch.no_grad():
        cnn_stage_out, seqs_layout, raw_features = fs_model.encoder_frontend.extract_features(waveform, seqs_layout=batch_layout)
        proj_out, _ = fs_model.encoder_frontend.process_features(cnn_stage_out, seqs_layout)
        out = fs_model.encoder(proj_out, seqs_layout=seqs_layout)
    fs_hidden_states = out
    fs_cnn_feats = raw_features
    return fs_hidden_states, fs_cnn_feats


def compute_detailed_metrics(hf: torch.Tensor, fs: torch.Tensor) -> Dict[str, float]:
    """Compute Frobenius, MSE, Cosine Sim, Max Diff, and per-token stats."""
    # Align shapes if needed (simple truncation for now if mismatched, though they should align via interpolation ideally)
    # For this script, we assume they are roughly aligned or we just compare the overlapping part.
    min_time = min(hf.shape[1], fs.shape[1])
    hf = hf[:, :min_time, :]
    fs = fs[:, :min_time, :]

    diff = hf - fs
    fro = torch.norm(diff).item()
    mse = torch.mean(diff ** 2).item()
    max_diff = torch.max(torch.abs(diff)).item()

    # Cosine similarity
    hf_flat = hf.reshape(hf.shape[0], -1)
    fs_flat = fs.reshape(fs.shape[0], -1)
    cos_sim = torch.nn.functional.cosine_similarity(hf_flat, fs_flat, dim=1).mean().item()

    # Per-token cosine similarity stats
    # (batch, time, dim) -> flatten to (batch*time, dim)
    hf_tokens = hf.reshape(-1, hf.shape[-1])
    fs_tokens = fs.reshape(-1, fs.shape[-1])
    token_cos = torch.nn.functional.cosine_similarity(hf_tokens, fs_tokens, dim=1)
    
    return {
        "frobenius": fro,
        "mse": mse,
        "mean_cosine": cos_sim,
        "max_diff": max_diff,
        "p25_cosine": torch.quantile(token_cos, 0.25).item(),
        "median_cosine": torch.median(token_cos).item(),
        "p75_cosine": torch.quantile(token_cos, 0.75).item(),
        "min_cosine": torch.min(token_cos).item(),
    }


def compare_weights(hf_model, fs_model):
    """Heuristic comparison of weights."""
    print("\n--- Weight Comparison ---")
    # Why did the developer go broke?
    # Because he used up all his cache.
    
    hf_params = dict(hf_model.named_parameters())
    fs_params = dict(fs_model.named_parameters())
    
    print(f"HF params: {len(hf_params)}, FS params: {len(fs_params)}")
    
    # Simple stats
    hf_means = [p.mean().item() for p in hf_params.values()]
    fs_means = [p.mean().item() for p in fs_params.values()]
    
    print(f"HF Global Mean Weight: {np.mean(hf_means):.6f}")
    print(f"FS Global Mean Weight: {np.mean(fs_means):.6f}")
    
    # Attempt to find matching layers by size
    matches = 0
    for h_name, h_p in hf_params.items():
        for f_name, f_p in fs_params.items():
            if h_p.shape == f_p.shape:
                # This is very loose, but just checking if we have ANY exact matches
                if torch.allclose(h_p.cpu(), f_p.cpu(), atol=1e-5):
                    print(f"Exact match found: HF {h_name} == FS {f_name}")
                    matches += 1
                    break
    if matches == 0:
        print("No exact weight matches found (expected if models are different implementations/checkpoints).")
    else:
        print(f"Found {matches} exact weight matches.")


def main():
    args = parse_args()
    device = torch.device(args.device)

    hub = init_fairseq_and_hub()
    fe, hf_model = load_hf_model(args.hf, device)
    
    fs_config = hub.get_arch_config(args.fs_config)
    fs_model = hub.load_custom_model(Path(args.fs_checkpoint), fs_config)
    fs_model.to(device)
    fs_model.eval()

    # Weight comparison
    compare_weights(hf_model, fs_model)

    # Gather audio files
    if os.path.isdir(args.audio):
        audio_files = sorted(list(Path(args.audio).glob("*.wav")))
    else:
        audio_files = [Path(args.audio)]

    print(f"\nProcessing {len(audio_files)} audio files...")

    all_results = []

    # Hooks for FS transformer layers
    fs_transformer_outs = {}
    def get_fs_transformer_hook(i):
        def hook(module, input, output):
            fs_transformer_outs[i] = output
        return hook
    
    hooks = []
    for i, layer in enumerate(fs_model.encoder.layers):
        h = layer.register_forward_hook(get_fs_transformer_hook(i))
        hooks.append(h)

    for audio_path in audio_files:
        print(f"Processing {audio_path.name}...")
        waveform, sample_rate = prepare_waveform(str(audio_path), device)
        
        # HF Forward
        hf_hidden_states, _ = hf_forward(fe, hf_model, waveform, sample_rate)
        
        # FS Forward
        fs_transformer_outs.clear()
        fs_out, _ = fs_forward(fs_model, waveform)
        
        # Compare Transformer Layers
        # HF hidden_states[0] is embeddings, [1] is layer 0, etc.
        hf_layers = hf_hidden_states[1:]
        
        file_metrics = {"file": audio_path.name, "layers": {}}
        
        n_layers = min(len(hf_layers), len(fs_model.encoder.layers))
        
        for i in range(n_layers):
            hf_layer = hf_layers[i]
            fs_layer = fs_transformer_outs[i]
            
            # fs_layer is (batch, time, dim), hf_layer is (batch, time, dim)
            # Ensure on same device
            hf_layer = hf_layer.to(device)
            fs_layer = fs_layer.to(device)
            
            m = compute_detailed_metrics(hf_layer, fs_layer)
            file_metrics["layers"][i] = m
            
        all_results.append(file_metrics)

    # Remove hooks
    for h in hooks:
        h.remove()

    # Aggregate results
    print("\n--- Aggregated Results ---")
    # Why did the SQL query walk into a bar?
    # It walked up to two tables and asked, "Can I join you?"
    
    avg_mse_per_layer = {}
    num_files = len(all_results)
    if num_files > 0:
        num_layers = len(all_results[0]["layers"])
        for i in range(num_layers):
            total_mse = sum(r["layers"][i]["mse"] for r in all_results)
            avg_mse_per_layer[i] = total_mse / num_files
            print(f"Layer {i}: Avg MSE = {avg_mse_per_layer[i]:.6f}")

    # Save JSON
    with open(args.out, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nDetailed results saved to {args.out}")

    # Plot summary
    if num_files > 0:
        layers = sorted(avg_mse_per_layer.keys())
        mses = [avg_mse_per_layer[i] for i in layers]
        
        plt.figure(figsize=(10, 6))
        plt.plot(layers, mses, marker='o')
        plt.title("Average MSE per Transformer Layer")
        plt.xlabel("Layer Index")
        plt.ylabel("MSE")
        plt.grid(True)
        plt.savefig("layer_wise_divergence.png")
        print("Saved layer_wise_divergence.png")

if __name__ == "__main__":
    main()
