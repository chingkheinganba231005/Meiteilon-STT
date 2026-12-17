---
license: apache-2.0
language:
  - mni
library_name: transformers
pipeline_tag: automatic-speech-recognition
base_model: hf-audio/omniasr-ctc-1b-v2
datasets:
  - ai4bharat/IndicVoices
tags:
  - meitei-mayek
  - manipuri
  - meiteilon
  - ctc
  - onnx
model-index:
  - name: MeiteiLon STT
    results:
      - task:
          type: automatic-speech-recognition
        dataset:
          name: IndicVoices Manipuri (valid)
          type: ai4bharat/IndicVoices
          config: manipuri
          split: valid
        metrics:
          - type: wer
            value: 20.1
            name: WER (%), with the character language model
          - type: cer
            value: 6.1
            name: CER (%), with the character language model
---

# MeiteiLon STT

Speech recognition for Manipuri (Meiteilon), written in Meitei Mayek (ꯃꯩꯇꯩ ꯃꯌꯦꯛ).

**The most accurate Meitei Mayek recognizer on conversational speech among the systems we could
measure:** 29.3 % word error rate on the conversation clips of IndicVoices, against 30.3 % for AI4Bharat's
IndicConformer 600M. On all speech it is level with it (20.1 against 19.7). Try it in your browser, with
nothing uploaded: [MeiteiLon STT demo]({space_url}).

It is [Omnilingual ASR](https://github.com/facebookresearch/omnilingual-asr) CTC 1B (Apache 2.0) fine-tuned
with a 57-symbol Meitei Mayek output layer on 406.5 h of IndicVoices Manipuri, plus a character 8-gram
language model that decoding uses. Code, training notebook and every number below:
[Meiteilon-STT on GitHub]({code}).

## Results

Word error rate in %, IndicVoices Manipuri `valid` split (2,725 clips, 293 speakers), same scoring for every row.

| system | all | conversation | extempore | read | 60 unseen speakers |
|---|---|---|---|---|---|
| **MeiteiLon STT**, with the character language model | 20.1 | **29.3** | 16.2 | 15.2 | 19.0 |
| MeiteiLon STT, greedy (no language model) | 23.4 | 34.4 | 18.7 | 18.4 | 22.2 |
| AI4Bharat IndicConformer 600M, official, RNN-T | **19.7** | 31.0 | **14.8** | **14.7** | 18.2 |
| AI4Bharat IndicConformer 600M, official, CTC | 20.0 | 30.3 | 15.5 | 15.0 | 19.1 |

* 60 of the test speakers (24 h of their training clips) were kept out of everything this model learned
  from, the language model included. The other systems were trained on all speakers, so their last column
  shows only how hard those 60 are.
* On Rasa studio recordings (two professional voices, never in training) it scores 17.9 WER and 3.7 CER,
  and is best on names (57.7 against 65.3).
* On extempore and read speech IndicConformer is ahead by 1.4 and 0.5 points, and overall by 0.4.
* Names and unusual words are the hardest. It writes what it hears; spelling variants count as errors.
{int8_note}
## Use

```python
# pip install torch "transformers>=5.27" soundfile huggingface_hub rapidfuzz scipy
# pip install git+https://github.com/chingkheinganba231005/Meiteilon-STT
import soundfile
from meiteilon_stt.recognize import Recognizer

asr = Recognizer.from_pretrained("{model_repo}")     # weights, language model and decoder settings
wav, rate = soundfile.read("clip.wav", dtype="float32")
print(asr.transcribe_batch([(wav, rate)])[0])
```

Without the language model (`Recognizer(folder)` with no decoder) it decodes greedily, 3.3 points worse.

## Files

| file | what it is |
|---|---|
| `model.safetensors`, `config.json` | the model, float16 (Transformers format; used as float32) |
| `meiteilon_stt.json` | the output alphabet (57 symbols) and training details |
| `decoder.json`, `{lm_file}` | beam search settings chosen on dev data, and the character 8-gram model (a Python pickle written by this project: load it only from this repository) |
| `onnx/model.int8.onnx` | the browser model: int8 matrix multiplications, one file under 2 GB |
| `onnx/lm.bin.gz`, `onnx/meta.json` | the same language model in a compact form for the browser decoder, and file hashes |

## Training

* Data: AI4Bharat IndicVoices Manipuri `train` split, 406.5 h after filtering (CC BY 4.0). 60 `valid`
  speakers' training clips are left out.
* Start: `hf-audio/omniasr-ctc-1b-v2`. The 10,288-way output layer is replaced by 57 Meitei Mayek symbols
  whose rows start from the letters the model already used for the same sounds.
* Two epochs (10,790 steps), 320 s of audio per batch, one A100 80 GB, about 3 hours. Best dev WER
  (greedy) 23.6 at the last step.
* Language model: character 8-gram, interpolated modified Kneser-Ney, built from the training
  transcripts only. Weight 0.35, beam 32, chosen on dev clips.

## Limits

* The training speech is natural, mostly spontaneous Manipuri from IndicVoices. Expect more errors on
  noise, far microphones, other dialects and Latin-script words.
* The 600M IndicConformer was probably trained on the test speakers' voices, which favours it in the table;
  the 60-speaker column is the fairer comparison.
* The language model helps spelling but can also pull an unusual word towards a common one.
* Output is Meitei Mayek without punctuation.

## Licence and attribution

Model: Apache 2.0, like its base model. Trained on
[AI4Bharat IndicVoices](https://huggingface.co/datasets/ai4bharat/IndicVoices) (CC BY 4.0) from
[Omnilingual ASR](https://github.com/facebookresearch/omnilingual-asr) (Apache 2.0, Meta). Code: MIT.
