from fairseq2 import init_fairseq2
from fairseq2.models.wav2vec2 import get_wav2vec2_model_hub
from fairseq2.error import InvalidOperationError
import torch
from omnilingual_asr.models.wav2vec2_ssl.config import register_omnilingual_asr_wav2vec2_ssl_configs
import sys
import torchaudio
from pathlib import Path
from fairseq2.nn.batch_layout import BatchLayout
# Initialize the fairseq2 dependency container. The omnilingual_asr package
# may also register its wav2vec2 configs during import (see
# `src/omnilingual_asr/__init__.py`). Calling the registration function a
# second time triggers an InvalidOperationError from fairseq2. To be robust
# against that, attempt registration but ignore the "already registered"
# error.
container = init_fairseq2()  # returns the DependencyContainer
try:
	register_omnilingual_asr_wav2vec2_ssl_configs(container)
except InvalidOperationError:
	# Already registered by an earlier import/setup — that's fine.
	pass

hub = get_wav2vec2_model_hub()
print(sorted(hub.get_archs()))

audio_files = sys.argv[1:]

audio_data = []
for file_path in audio_files:
    waveform, sample_rate = torchaudio.load(file_path)
    audio_data.append((waveform))


config = hub.get_arch_config("xlsr_base")

config = hub.get_arch_config("xlsr_base")

model = hub.load_custom_model(Path("/nfsdata/home/george/repos/omnilingual-asr/omniASR-W2V-300M.pt"),
							   config)

print(model)
model.eval()

with torch.no_grad():
    for waveform in audio_data:
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)
        
        out = model.extract_features(waveform, seqs_layout=BatchLayout(waveform.shape, device=waveform.device,seq_lens=None))
        print(out.seqs.shape)
        print(out.raw.shape)
