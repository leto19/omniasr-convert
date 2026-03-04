# coding=utf-8
# Copyright 2021 The HuggingFace Inc. team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Convert Wav2Vec2 checkpoint."""

import argparse
import json
import os

import fairseq2
from fairseq2 import init_fairseq2
from pathlib import Path
from fairseq2.error import InvalidOperationError
from fairseq2.models.wav2vec2 import get_wav2vec2_model_hub
from omnilingual_asr.models.wav2vec2_ssl.config import register_omnilingual_asr_wav2vec2_ssl_configs

import torch

from transformers import (
    Wav2Vec2Config,
    Wav2Vec2CTCTokenizer,
    Wav2Vec2FeatureExtractor,
    Wav2Vec2ForCTC,
    Wav2Vec2ForPreTraining,
    Wav2Vec2Model,
    Wav2Vec2Processor,
    logging,
)
from transformers.models.wav2vec2.modeling_wav2vec2 import Wav2Vec2ForSequenceClassification


logging.set_verbosity_info()
logger = logging.get_logger(__name__)

MAPPING = {
    #fairseq_name_suffix: hf_name_suffix
    "encoder_frontend.post_extract_layer_norm": "feature_projection.layer_norm",
    "encoder_frontend.model_dim_proj": "feature_projection.projection",

    "encoder_frontend.pos_encoder": "encoder.pos_conv_embed.conv",


    "self_attn_layer_norm": "encoder.layers.*.layer_norm",
    "self_attn.k_proj": "encoder.layers.*.attention.k_proj",
    "self_attn.v_proj": "encoder.layers.*.attention.v_proj",
    "self_attn.q_proj": "encoder.layers.*.attention.q_proj",
    "self_attn.output_proj": "encoder.layers.*.attention.out_proj",




    "ffn.inner_proj": "encoder.layers.*.feed_forward.intermediate_dense",
    "ffn.output_proj": "encoder.layers.*.feed_forward.output_dense",
    "ffn_layer_norm": "encoder.layers.*.final_layer_norm",
    
    "encoder.layer_norm": "encoder.layer_norm",
    "adapter_layer": "encoder.layers.*.adapter_layer",
    "w2v_model.layer_norm": "feature_projection.layer_norm",
    "quantizer.entry_proj": "quantizer.weight_proj",
    "quantizer.entries": "quantizer.codevectors",
    "final_target_proj": "project_q",
    "final_proj": "project_hid",
    "w2v_encoder.proj": "lm_head",
    "mask_emb": "masked_spec_embed",
    "pooling_layer.linear": "projector",
    "pooling_layer.projection": "classifier",
}
TOP_LEVEL_KEYS = [
    "lm_head",
    "quantizer.weight_proj",
    "quantizer.codevectors",
    "project_q",
    "project_hid",
    "projector",
    "classifier",
]


def read_txt_into_dict(filename):
    result = {}
    with open(filename, "r") as file:
        for line_number, line in enumerate(file):
            line = line.strip()
            if line:
                words = line.split()
                key = line_number
                value = words[0]
                result[key] = value
    return result


def set_recursively(key, value, full_name, weight_type, hf_pointer):
    for attribute in key.split("."):
        hf_pointer = getattr(hf_pointer, attribute)

    hf_param_name = None
    for param_key in PARAM_MAPPING:
        if full_name.endswith(param_key):
            hf_param_name = PARAM_MAPPING[full_name.split(".")[-1]]
            weight_type = "param"

    # fairseq uses nn.utils.weight_norm() while transformers switches to nn.utils.parametrizations.weight_norm()
    # the mapping between two versions:
    # https://github.com/pytorch/pytorch/blob/56935684c3dfad7841c83c719eeebecb560fe466/torch/nn/utils/parametrizations.py#L389-L395

    if weight_type is not None and weight_type != "param":
        
        if weight_type == "weight_g" and not hasattr(hf_pointer, "weight_g"):
            hf_shape = hf_pointer.parametrizations.weight.original0.shape
        elif weight_type == "weight_v" and not hasattr(hf_pointer, "weight_v"):
            hf_shape = hf_pointer.parametrizations.weight.original1.shape
        else:
            hf_shape = getattr(hf_pointer, weight_type).shape
    elif weight_type is not None and weight_type == "param":
        shape_pointer = hf_pointer
        for attribute in hf_param_name.split("."):
            shape_pointer = getattr(shape_pointer, attribute)
        hf_shape = shape_pointer.shape

        # let's reduce dimension
        value = value[0]
    else:
        hf_shape = hf_pointer.shape

    if hf_shape != value.shape:
        raise ValueError(
            f"Shape of hf {key + '.' + weight_type if weight_type is not None else ''} is {hf_shape}, but should be"
            f" {value.shape} for {full_name}"
        )

    if weight_type == "weight":
        hf_pointer.weight.data = value
    elif weight_type == "weight_g":
        if hasattr(hf_pointer, "weight_g"):
            hf_pointer.weight_g.data = value
        else:
            hf_pointer.parametrizations.weight.original0.data = value
    elif weight_type == "weight_v":
        if hasattr(hf_pointer, "weight_v"):
            hf_pointer.weight_v.data = value
        else:
            hf_pointer.parametrizations.weight.original1.data = value
    elif weight_type == "bias":
        hf_pointer.bias.data = value
    elif weight_type == "param":
        for attribute in hf_param_name.split("."):
            hf_pointer = getattr(hf_pointer, attribute)
        hf_pointer.data = value
    else:
        hf_pointer.data = value

    logger.info(f"{key + '.' + weight_type if weight_type is not None else ''} was initialized from {full_name}.")


def rename_dict(key, value, full_name, weight_type, hf_dict):
    hf_param_name = None
    for param_key in PARAM_MAPPING:
        if full_name.endswith(param_key):
            hf_param_name = PARAM_MAPPING[full_name.split(".")[-1]]
            weight_type = "param"

    if weight_type is not None and weight_type != "param":
        full_key = ".".join([key, weight_type])
    elif weight_type is not None and weight_type == "param":
        full_key = ".".join([key, hf_param_name])
    else:
        full_key = key

    hf_dict[full_key] = value if "lm_head" in full_key else value[0]


PARAM_MAPPING = {
    "W_a": "linear_1.weight",
    "W_b": "linear_2.weight",
    "b_a": "linear_1.bias",
    "b_b": "linear_2.bias",
    "ln_W": "norm.weight",
    "ln_b": "norm.bias",
}


def load_wav2vec2_layer(name, value, hf_model=None, hf_dict=None):
    is_used = False
    layer_index = None
    if "encoder.layers." in name:
        layer_index = str(int(name.split("encoder.layers.")[-1].split(".")[0]))

    for key, mapped_key in MAPPING.items():
        if layer_index is not None:
            key = key.replace("*", layer_index)

        mapped_key = "wav2vec2." + mapped_key if mapped_key not in TOP_LEVEL_KEYS else mapped_key

        #print("Checking key:", key, "mapped to:", mapped_key, "against name:", name)
        if key in name or key.split("w2v_model.")[-1] == name.split(".")[0]:
            is_used = True
            if "*" in mapped_key:
                mapped_key = mapped_key.replace("*", layer_index)
          
            if "weight_g" in name:
                weight_type = "weight_g"
            elif "weight_v" in name:
                weight_type = "weight_v"
            elif "bias" in name:
                weight_type = "bias"
            elif "weight" in name:
                # TODO: don't match quantizer.weight_proj
                weight_type = "weight"
            else:
                weight_type = None
            if hf_dict is not None:
                rename_dict(mapped_key, value, name, weight_type, hf_dict)
            else:
                set_recursively(mapped_key, value, name, weight_type, hf_model)
            print("Mapped", name, "to", mapped_key, "with weight type", weight_type, "and shape", value.shape)
            return is_used
        
    return is_used


def recursively_load_weights(fairseq_model, hf_model, is_headless):
    unused_weights = []
    used_weights = []
    fairseq_dict = fairseq_model.state_dict()
    feature_extractor = hf_model.wav2vec2.feature_extractor

    # Snapshot HF state before loading so we can detect which HF params got changed
    hf_state_before = {k: v.clone() for k, v in hf_model.state_dict().items()}

    for name, value in fairseq_dict.items():
        is_used = False
        if "encoder_frontend.feature_extractor" in name:
            load_conv_layer(
                name,
                value,
                feature_extractor,
                unused_weights,
                hf_model.config.feat_extract_norm == "group",
            )
            is_used = True
        # if name == "encoder_frontend.model_dim_proj.weight":
        #     print("Loading model_dim_proj:", name)
        #     set_recursively("wav2vec2.feature_projection.projection", value, name, "weight", hf_model)
        #     is_used = True
        # if name == "encoder_frontend.model_dim_proj.bias":
        #     print("Loading model_dim_proj:", name)
        #     set_recursively("wav2vec2.feature_projection.projection", value, name, "bias", hf_model)
        #     is_used = True
        else:
            is_used = load_wav2vec2_layer(name, value, hf_model)

        if not is_used:
            unused_weights.append(name)
        else:
            used_weights.append(name)

    logger.warning(f"Unused fairseq weights: {unused_weights}")
    logger.warning(f"Used fairseq weights: {used_weights}")

    # Snapshot HF state after loading and compute which HF keys were not modified
    hf_state_after = hf_model.state_dict()
    hf_changed = []
    hf_not_set = []
    for k, before_tensor in hf_state_before.items():
        after_tensor = hf_state_after.get(k)
        if after_tensor is None:
            hf_not_set.append(k)

            continue
        try:
            if not torch.equal(before_tensor, after_tensor):
                hf_changed.append(k)
            else:
                hf_not_set.append(k)
        except RuntimeError:
            # Fallback to allclose if equal fails for some dtypes
            if not torch.allclose(before_tensor, after_tensor):
                hf_changed.append(k)
            else:
                hf_not_set.append(k)

    logger.warning(f"HF parameters set from fairseq ({len(hf_changed)}): {hf_changed}")
    logger.warning(f"HF parameters NOT set from fairseq ({len(hf_not_set)}): {hf_not_set}")

    print("num used fairseq weights:", len(used_weights))
    print("num unused fairseq weights:", len(unused_weights))
    print("num hf params changed:", len(hf_changed))
    print("num hf params not set:", len(hf_not_set))
 

def load_conv_layer(full_name, value, feature_extractor, unused_weights, use_group_norm):
    name = full_name.split("encoder_frontend.feature_extractor.layers.")[-1]
    print(name)
    items = name.split(".")
    print(items)
    layer_id = int(items[0])
    type_id = items[1]
    if type_id == "conv":
        print("Loading conv layer:", name)
        if "bias" in name:
            if value.shape != feature_extractor.conv_layers[layer_id].conv.bias.data.shape:
                raise ValueError(
                    f"{full_name} has size {value.shape}, but"
                    f" {feature_extractor.conv_layers[layer_id].conv.bias.data.shape} was found."
                )
            feature_extractor.conv_layers[layer_id].conv.bias.data = value
            logger.info(f"Feat extract conv layer {layer_id} was initialized from {full_name}.")
        elif "weight" in name:
            if value.shape != feature_extractor.conv_layers[layer_id].conv.weight.data.shape:
                raise ValueError(
                    f"{full_name} has size {value.shape}, but"
                    f" {feature_extractor.conv_layers[layer_id].conv.weight.data.shape} was found."
                )
            feature_extractor.conv_layers[layer_id].conv.weight.data = value
            logger.info(f"Feat extract conv layer {layer_id} was initialized from {full_name}.")
        print("Mapped", full_name, "to feature_extractor.conv_layers.", layer_id, ".", type_id)
    elif (type_id == "layer_norm" and not use_group_norm) or (type_id == "layer_norm" and layer_id == 0 and use_group_norm):
        if "bias" in name:
            if value.shape != feature_extractor.conv_layers[layer_id].layer_norm.bias.data.shape:
                raise ValueError(
                    f"{full_name} has size {value.shape}, but"
                    f" {feature_extractor.conv_layers[layer_id].layer_norm.bias.data.shape} was found."
                )
            feature_extractor.conv_layers[layer_id].layer_norm.bias.data = value
            logger.info(f"Feat extract layer norm weight of layer {layer_id} was initialized from {full_name}.")
        elif "weight" in name:
            if value.shape != feature_extractor.conv_layers[layer_id].layer_norm.weight.data.shape:
                raise ValueError(
                    f"{full_name} has size {value.shape}, but"
                    f" {feature_extractor.conv_layers[layer_id].layer_norm.weight.data.shape} was found."
                )
            feature_extractor.conv_layers[layer_id].layer_norm.weight.data = value
            logger.info(f"Feat extract layer norm weight of layer {layer_id} was initialized from {full_name}.")
        print("Mapped", full_name, "to feature_extractor.conv_layers.", layer_id, ".", type_id)
    else:
        unused_weights.append(full_name)


@torch.no_grad()
def convert_wav2vec2_checkpoint(
    checkpoint_path, pytorch_dump_folder_path, config_path=None, dict_path=None, is_finetuned=True, is_seq_class=False
):
    """
    Copy/paste/tweak model's weights to transformers design.
    """
    if config_path is not None:
        config = Wav2Vec2Config.from_pretrained(config_path)
    else:
        config = Wav2Vec2Config()

    if is_seq_class:
        id2label = read_txt_into_dict(dict_path)
        config.id2label = id2label
        hf_wav2vec = Wav2Vec2ForSequenceClassification(config)
        feature_extractor = Wav2Vec2FeatureExtractor(
            feature_size=1,
            sampling_rate=16000,
            padding_value=0,
            do_normalize=True,
            return_attention_mask=True,
        )
        feature_extractor.save_pretrained(pytorch_dump_folder_path)

    elif is_finetuned:
        if dict_path:
            target_dict = Dictionary.load(dict_path)

            # important change bos & pad token id since CTC symbol is <pad> and
            # not <s> as in fairseq
            config.bos_token_id = target_dict.pad_index
            config.pad_token_id = target_dict.bos_index
            config.eos_token_id = target_dict.eos_index
            config.vocab_size = len(target_dict.symbols)
            vocab_path = os.path.join(pytorch_dump_folder_path, "vocab.json")
            if not os.path.isdir(pytorch_dump_folder_path):
                logger.error(f"--pytorch_dump_folder_path ({pytorch_dump_folder_path}) should be a directory")
                return
            os.makedirs(pytorch_dump_folder_path, exist_ok=True)
            vocab_dict = target_dict.indices

            # fairseq has the <pad> and <s> switched
            vocab_dict["<pad>"] = 0
            vocab_dict["<s>"] = 1
            with open(vocab_path, "w", encoding="utf-8") as vocab_handle:
                json.dump(vocab_dict, vocab_handle)
            tokenizer = Wav2Vec2CTCTokenizer(
                vocab_path,
                unk_token=target_dict.unk_word,
                pad_token=target_dict.pad_word,
                bos_token=target_dict.bos_word,
                eos_token=target_dict.eos_word,
                word_delimiter_token="|",
                do_lower_case=False,
            )
            return_attention_mask = config.feat_extract_norm == "layer"
            feature_extractor = Wav2Vec2FeatureExtractor(
                feature_size=1,
                sampling_rate=16000,
                padding_value=0,
                do_normalize=True,
                return_attention_mask=return_attention_mask,
            )
            processor = Wav2Vec2Processor(feature_extractor=feature_extractor, tokenizer=tokenizer)
            processor.save_pretrained(pytorch_dump_folder_path)

        hf_wav2vec = Wav2Vec2ForCTC(config)
    else:
        hf_wav2vec = Wav2Vec2ForPreTraining(config)

   
    container = init_fairseq2()  # returns the DependencyContainer
    try:
        register_omnilingual_asr_wav2vec2_ssl_configs(container)
    except InvalidOperationError:
        # Already registered by an earlier import/setup — that's fine.
        pass

    print("HF structure:")
    print(hf_wav2vec)

    hub = get_wav2vec2_model_hub()
    print(sorted(hub.get_archs()))



    config = hub.get_arch_config("1b")
    print(config)

    model = hub.load_custom_model(Path(checkpoint_path),
                                config)
    model.eval()                  
    print("fairseq structure")
    print(model)




    recursively_load_weights(model, hf_wav2vec, not is_finetuned)
    hf_wav2vec.save_pretrained(pytorch_dump_folder_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pytorch_dump_folder_path", default=None, type=str, help="Path to the output PyTorch model.")
    parser.add_argument("--checkpoint_path", default=None, type=str, help="Path to fairseq checkpoint")
    parser.add_argument("--dict_path", default=None, type=str, help="Path to dict of fine-tuned model")
    parser.add_argument("--config_path", default=None, type=str, help="Path to hf config.json of model to convert")
    parser.add_argument(
        "--not_finetuned", action="store_true", help="Whether the model to convert is a fine-tuned model or not"
    )
    parser.add_argument(
        "--is_seq_class",
        action="store_true",
        help="Whether the model to convert is a fine-tuned sequence classification model or not",
    )
    args = parser.parse_args()

    is_finetuned = not args.not_finetuned and not args.is_seq_class
    convert_wav2vec2_checkpoint(
        args.checkpoint_path,
        args.pytorch_dump_folder_path,
        args.config_path,
        args.dict_path,
        is_finetuned,
        args.is_seq_class,
    )
