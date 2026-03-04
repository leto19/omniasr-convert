"""Compare HuggingFace Wav2Vec2 and fairseq2 representations.

This script loads a HuggingFace Wav2Vec2 model and a fairseq2 wav2vec2 model
checkpoint, runs a single waveform through both, collects CNN frontend
features and transformer hidden states, aligns temporal dimensions, and
computes simple metrics per layer (Frobenius norm, MSE, mean cosine
similarity). The goal is a quick, reproducible way to compare intermediate
representations.

Usage:
  python inference_hf.py --hf <hf_model_dir_or_id> --fs_checkpoint <path/to/ckpt.pt> \
      --fs_config <arch_name> --audio <file.wav> [--device cpu|cuda] [--out results.json]

Notes:
 - fairseq2 and omnilingual_asr must be importable in the current env.
 - The script tries to be robust to mismatched time resolutions by
   interpolating the time axis when comparing.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Dict, List, Tuple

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
import numpy as np
from omnilingual_asr.models.wav2vec2_ssl.config import (
    register_omnilingual_asr_wav2vec2_ssl_configs,
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--hf", required=True, help="HuggingFace model dir or id")
    p.add_argument("--fs_checkpoint", required=True, help="fairseq2 checkpoint path (.pt)")
    p.add_argument("--fs_config", required=True, help="fairseq2 arch config name (e.g. large_lv60k)")
    p.add_argument("--audio", required=True, help="Path to audio file (wav)")
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"]) 
    p.add_argument("--out", default=None, help="Optional JSON file to write per-layer metrics")
    return p.parse_args()


def init_fairseq_and_hub():
    container = init_fairseq2()
    try:
        register_omnilingual_asr_wav2vec2_ssl_configs(container)
    except InvalidOperationError:
        # already registered; that's fine
        pass
    return get_wav2vec2_model_hub()


def load_hf_model(hf_id: str, device: torch.device):
    fe = Wav2Vec2FeatureExtractor.from_pretrained(hf_id)
    model = Wav2Vec2Model.from_pretrained(hf_id)
    model.to(device)
    model.eval()
    return fe, model


def prepare_waveform(path: str, target_device: torch.device) -> Tuple[torch.Tensor, int]:
    waveform, sample_rate = torchaudio.load(path)
    # convert to mono
    if waveform.shape[0] > 1:
        waveform = torch.mean(waveform, dim=0, keepdim=True)
    waveform = waveform.to(target_device)
    return waveform, sample_rate


def hf_forward(fe, hf_model, waveform: torch.Tensor, sample_rate: int):
    # fe expects ndarray or tensor; return_tensors="pt" gives CPU tensors by default
    # We'll call fe on numpy waveform on CPU, then move to device
    wav_np = waveform.cpu().numpy()[0]
    inputs = fe(wav_np, sampling_rate=sample_rate, return_tensors="pt")
    input_values = inputs.input_values.to(next(hf_model.parameters()).device)
    with torch.no_grad():
        out = hf_model(input_values, output_hidden_states=True, return_dict=True)
    # hidden_states: tuple length = 1 + n_layers; each is (batch, seq_len, dim)
    hf_hidden_states = list(out.hidden_states)
    # extract_features is optionally provided by the HF model as a list of CNN layer outputs
    hf_cnn_feats = getattr(out, "extract_features", None)
    return hf_hidden_states, hf_cnn_feats


def fs_forward(fs_model, waveform: torch.Tensor):
    print(fs_model.masker)
    fs_model.masker = None
    fs_model.eval()
    batch_layout = BatchLayout(waveform.shape, device=waveform.device, seq_lens=None)
    with torch.no_grad():
        cnn_stage_out,seqs_layout,raw_features = fs_model.encoder_frontend.extract_features(waveform, seqs_layout=batch_layout)
        proj_out,_ = fs_model.encoder_frontend.process_features(cnn_stage_out, seqs_layout)
        out = fs_model.encoder(
            proj_out,
            seqs_layout=seqs_layout)
    # out.seqs: (batch, time, dim)
    fs_hidden_states = out  # list of (batch, time, dim)
    fs_cnn_feats = raw_features
    return fs_hidden_states, fs_cnn_feats


def compute_metrics(hf: torch.Tensor, fs: torch.Tensor) -> Dict[str, float]:
    """Compute Frobenius norm, MSE, and mean cosine similarity between hf and fs tensors.

    hf and fs must be (batch, time, dim). They will be aligned by time via interpolation.
    """
    assert hf.dim() == 3 and fs.dim() == 3




    diff = hf - fs
    fro = torch.norm(diff).item()
    mse = torch.mean(diff ** 2).item()
    # cosine similarity: flatten time+dim
    hf_flat = hf.reshape(hf.shape[0], -1)
    fs_flat = fs.reshape(fs.shape[0], -1)
    cos_sim = torch.nn.functional.cosine_similarity(hf_flat, fs_flat, dim=1).mean().item()
    return {"frobenius": fro, "mse": mse, "mean_cosine": cos_sim}


from fairseq2.nn.projection import Linear as FSLinear
import fairseq2.nn.projection

def main():
    args = parse_args()
    device = torch.device(args.device)

    hub = init_fairseq_and_hub()

    print("Available fairseq2 wav2vec2 archs:", sorted(hub.get_archs()))

    fe, hf_model = load_hf_model(args.hf, device)

    # Optionally register hooks to capture HF CNN frontend activations
    hf_cnn_acts: List[torch.Tensor] = []
    hf_cnn_names: List[str] = []
    #capture outputs of "feature_extractor"
    def get_hook(name: str):
        def hook(module, input, output):
            hf_cnn_acts.append(output.detach())
            hf_cnn_names.append(name)
        return hook
    hf_model.feature_extractor.register_forward_hook(get_hook("feature_extractor"))
    #capture outputs of each conv layer
    for i, conv_layer in enumerate(hf_model.feature_extractor.conv_layers):
        conv_layer.register_forward_hook(get_hook(f"conv_layers.{i}"))
    #print
    print("Registered hooks to capture HF CNN frontend activations.")

    #get CNN outputs
    waveform, sample_rate = prepare_waveform(args.audio, device)
    print(f"Loaded waveform {args.audio} with shape {waveform.shape} at {sample_rate} Hz")
    hf_hidden_states, _ = hf_forward(fe, hf_model, waveform, sample_rate)
    print(f"HuggingFace model produced {len(hf_hidden_states)} hidden states.")
    print(f"Captured {len(hf_cnn_acts)} CNN frontend activations via hooks.")
    for cnn_name, act in zip(hf_cnn_names, hf_cnn_acts):
        print(f"  CNN layer {cnn_name}: activation shape {act.shape}")

    #get the output of "feature_projection" layer using a hook
    hf_feature_proj_out: List[torch.Tensor] = []
    def feature_proj_hook(module, input, output):
        hf_feature_proj_out.append(output[0])
    hf_model.feature_projection.register_forward_hook(feature_proj_hook)
    #run forward again to get feature projection output
    _ , _ = hf_forward(fe, hf_model, waveform, sample_rate)
    if len(hf_feature_proj_out) == 0:
        print("Failed to capture feature_projection output via hook.")
        sys.exit(1)
    print(f"Captured feature_projection output with shape {hf_feature_proj_out[0].shape}")

    #get transformer hidden states from regular forward
    hf_transformer_states = hf_hidden_states[1:]  # skip input layer
    for i, hs in enumerate(hf_transformer_states):
        print(f"  Transformer layer {i}: hidden state shape {hs.shape}")


    fs_config = hub.get_arch_config(args.fs_config)
    fs_model = hub.load_custom_model(Path(args.fs_checkpoint), fs_config)
    fs_model.to(device)
    fs_model.eval()
    fs_hidden_states, fs_cnn_feats = fs_forward(fs_model, waveform)
    print(f"fairseq2 model produced {len(fs_hidden_states)} hidden states.")
    print("shapes of fairseq2 hidden states:")
    print(fs_cnn_feats.shape)
    
    for i, hs in enumerate(fs_hidden_states):
        print(f"  Layer {i}: hidden state shape {hs.shape}")

    last_hf_cnn = hf_cnn_acts[-1]
    print(f"Comparing last HF CNN activation (shape {last_hf_cnn.shape}) to fairseq2 CNN features (shape {fs_cnn_feats.shape})")
    print(compute_metrics(last_hf_cnn, fs_cnn_feats.permute(0, 2, 1))  )

    model_dim_proj_out = []
    #hook to capture model_dim_proj of fairseq2 model
    fs_model.encoder_frontend.model_dim_proj.register_forward_hook(
        lambda module, input, output: model_dim_proj_out.append(output)
    )
    #run forward again to get model_dim_proj output
    _ , _ = fs_forward(fs_model, waveform)
    if len(model_dim_proj_out) == 0:
        print("Failed to capture model_dim_proj output via hook.")
        sys.exit(1)
    print(f"Captured fairseq2 model_dim_proj output with shape {model_dim_proj_out[0].shape}")

    #compare model_dim_proj to hf feature_projection output
    print("Comparing HF feature_projection output to fairseq2 model_dim_proj output")
    print(hf_feature_proj_out[0].shape, model_dim_proj_out[0].shape)
    print(compute_metrics(hf_feature_proj_out[0], model_dim_proj_out[0]))

    #compare regular final transformer layer outputs
    print("Comparing final transformer layer outputs")
    
    hf_out = hf_model(waveform, output_hidden_states=True, return_dict=True).last_hidden_state
    fs_out, _ = fs_forward(fs_model, waveform)
    fs_out = fs_out[-1].unsqueeze(0)  # (1, time, dim) -> (time, dim)
    print(hf_out.shape, fs_out.shape)
    print(compute_metrics(hf_out, fs_out))

    #define hooks to get transformer layer outputs from fairseq2 model
    fs_transformer_outs = []
    def get_fs_transformer_hook(i):
        def hook(module, input, output):
            fs_transformer_outs.append(output)
        return hook
    for i, layer in enumerate(fs_model.encoder.layers):
        layer.register_forward_hook(get_fs_transformer_hook(i))

    #run forward again to get transformer layer outputs
    _ , _ = fs_forward(fs_model, waveform)
    if len(fs_transformer_outs) == 0:
        print("Failed to capture fairseq2 transformer layer outputs via hooks.")
        sys.exit(1)
    print(f"Captured {len(fs_transformer_outs)} fairseq2 transformer layer outputs")


    #compare transformer layer outputs
    n_hf_layers = len(hf_transformer_states)
    n_fs_layers = len(fs_transformer_outs)
    print(f"HuggingFace has {n_hf_layers} transformer layers; fairseq2 has {n_fs_layers} layers.")
    n_layers = min(n_hf_layers, n_fs_layers)
    print(f"Comparing {n_layers} transformer layers between HF and fairseq2 models.")
    all_metrics = {}
    for i in range(n_layers):
        print(f"Comparing transformer layer {i}")
        hf_layer = hf_transformer_states[i]
        fs_layer = fs_transformer_outs[i]
        print(hf_layer.shape, fs_layer.shape)
        metrics = compute_metrics(hf_layer, fs_layer)
        all_metrics[i] = metrics
        print(metrics)

    #visualize model_dim_proj and feature_projection outputs
    import matplotlib.pyplot as plt
    hf_feat_proj_np = hf_feature_proj_out[0][0].cpu().numpy()
    fs_model_dim_np = model_dim_proj_out[0][0].cpu().numpy()
    plt.figure(figsize=(12, 6))
    plt.subplot(3, 1, 1)
    plt.title("HF feature_projection output")
    plt.imshow(hf_feat_proj_np.T, aspect='auto', origin='lower')
    plt.colorbar()
    plt.subplot(3, 1, 2)
    plt.title("fairseq2 model_dim_proj output")
    plt.imshow(fs_model_dim_np.T, aspect='auto', origin='lower')
    plt.colorbar()
    plt.subplot(3, 1, 3)
    plt.title("Difference (HF - fairseq2)")
    diff_np = hf_feat_proj_np - fs_model_dim_np
    plt.imshow(diff_np.T, aspect='auto', origin='lower', cmap='bwr', vmin=-np.max(np.abs(diff_np)), vmax=np.max(np.abs(diff_np)))
    plt.colorbar()
    plt.tight_layout()
    plt.savefig("feature_projection_vs_model_dim_proj.png")


    #visualize CNN features
    last_hf_cnn_np = last_hf_cnn[0].cpu().numpy()
    fs_cnn_feats_np = fs_cnn_feats[0].permute(1, 0).cpu().numpy()
    plt.figure(figsize=(12, 6))
    plt.subplot(3, 1, 1)
    plt.title("HF last CNN activation")
    plt.imshow(last_hf_cnn_np.T, aspect='auto', origin='lower')
    plt.colorbar()
    plt.subplot(3, 1, 2)    
    plt.title("fairseq2 CNN features")
    plt.imshow(fs_cnn_feats_np.T, aspect='auto', origin='lower')
    plt.colorbar()
    plt.subplot(3, 1, 3)
    plt.title("Difference (HF - fairseq2)")
    diff_cnn_np = last_hf_cnn_np - fs_cnn_feats_np
    plt.imshow(diff_cnn_np.T, aspect='auto', origin='lower', cmap='bwr', vmin=-np.max(np.abs(diff_cnn_np)), vmax=np.max(np.abs(diff_cnn_np)))
    plt.colorbar()
    plt.tight_layout()
    plt.savefig("cnn_activation_vs_fairseq2_cnn_features.png")



    #visualize final transformer layer outputs
    final_hf_np = hf_transformer_states[-1][0].cpu().numpy()
    final_fs_np = fs_transformer_outs[-1][0].cpu().numpy()
    plt.figure(figsize=(12, 6))
    plt.subplot(3, 1, 1)
    plt.title("HF final transformer layer output")
    plt.imshow(final_hf_np.T, aspect='auto', origin='lower')
    plt.colorbar()
    plt.subplot(3, 1, 2)
    plt.title("fairseq2 final transformer layer output")
    plt.imshow(final_fs_np.T, aspect='auto', origin='lower')
    plt.colorbar()
    plt.subplot(3, 1, 3)
    plt.title("Difference (HF - fairseq2)")
    diff_final_np = final_hf_np - final_fs_np
    plt.imshow(diff_final_np.T, aspect='auto', origin='lower', cmap='bwr', vmin=-np.max(np.abs(diff_final_np)), vmax=np.max(np.abs(diff_final_np)))
    plt.colorbar()
    plt.tight_layout()
    plt.savefig("final_transformer_layer_comparison.png")

if __name__ == "__main__":
    main()