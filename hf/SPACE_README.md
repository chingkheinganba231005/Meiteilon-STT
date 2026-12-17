---
title: MeiteiLon STT
emoji: 🎤
colorFrom: blue
colorTo: gray
sdk: static
pinned: false
short_description: Manipuri speech to Meitei Mayek text, in your browser
custom_headers:
  cross-origin-embedder-policy: require-corp
  cross-origin-opener-policy: same-origin
  cross-origin-resource-policy: cross-origin
models:
  - {model_repo}
---

# MeiteiLon STT

Speak Manipuri, or choose an audio file, and read it as Meitei Mayek text.

The recognizer runs **in your browser**, on your own device: your audio is never sent anywhere. The first
time, the browser downloads the recognizer once (about {size}) and keeps it for next time. Use a computer
with at least 8 GB of memory; phones usually cannot load it. Recordings and files up to 3 minutes are
accepted. The browser version uses an int8 copy of the model.

On the IndicVoices Manipuri validation set it makes 20.1 % word errors overall, and 29.3 % on
conversational speech, the lowest of the recognizers we measured. Details, code and the model:
[{model_repo}](https://huggingface.co/{model_repo}) and [GitHub]({code}).

## Attribution

- [MeiteiLon STT]({code}) by chingkheinganba231005, fine-tuned from Meta's
  [Omnilingual ASR](https://github.com/facebookresearch/omnilingual-asr) (Apache 2.0).
- Trained on [AI4Bharat IndicVoices](https://huggingface.co/datasets/ai4bharat/IndicVoices), licensed
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The four example clips are IndicVoices
  validation recordings, used under the same licence.
- [ONNX Runtime Web](https://onnxruntime.ai), MIT. Noto Sans Meetei Mayek, SIL Open Font License 1.1 (OFL.txt).
