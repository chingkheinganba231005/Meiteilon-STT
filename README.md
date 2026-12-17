# MeiteiLon STT

Speech recognition for Manipuri, written in Meitei Mayek (ꯃꯩꯇꯩ ꯃꯌꯦꯛ).

**The most accurate Meitei Mayek recognizer on conversational speech** among the systems we could
measure: 29.3 % word error rate on the conversation clips of IndicVoices, against 30.3 % for AI4Bharat's
IndicConformer 600M. On all speech it is level with it (20.1 against 19.7), and on speakers it never
heard in training it scores 19.0.

This is the second step of the MeiteiLon roadmap, after
[MeiteiLon TTS](https://github.com/chingkheinganba231005/Manipuri-TTS): speech synthesis, speech
recognition, a Manipuri language model, and then a Manipuri voice assistant built from the three.

Every system is measured openly, on the same test set and with the same scoring.

**Status.**
* Done:
  * The test set and the scoring.
  * Two tests of voices the recognizer never heard: 60 test speakers kept out of training, and the
    Rasa studio recordings (below).
  * Three open baselines are measured. The strongest, AI4Bharat's IndicConformer 600M, scores 19.7 WER.
  * The training recipe and its language-model decoder are written, and every step of the notebook has
    run on a CPU (see "CPU trial" below).
  * **The first GPU run** (December 2026): Omnilingual CTC 1B fine-tuned on 406.5 h of IndicVoices, two
    epochs, about 3 hours on one A100 80 GB.
* **Result:** 20.1 WER with its character language model, 0.4 points behind the official IndicConformer
  600M (19.7). It is the most accurate system on conversational speech (29.3 against 30.3, a gap of 1.0
  point on 9,782 words), and on voices it never heard it scores 19.0, level with the 600M model, which
  was trained on those voices. On extempore and read speech the 600M model is 1.4 and 0.5 points ahead.
* Possible next steps, not planned yet: better language models (decoding only, no new training), then a
  larger encoder if needed.

## Test set and scoring

**Test set.** IndicVoices Manipuri `valid` split (AI4Bharat, CC-BY-4.0):
* 2,732 clips, 5.32 h and 293 speakers.
* 2,725 clips hold words; the other 7 are tags only.
* Scenarios: conversation 1,201 clips (1.44 h), extempore 1,405 (3.61 h), read 126 (0.27 h).
* IndicVoices has no public test split, so this is what others report on too.
* Every one of the 293 speakers also has clips in the training split, as in all published IndicVoices
  results. Only 48 of the 2,732 transcripts occur in the training text.
* So a score on it says how well a recognizer knows these people's voices, not how well it hears a
  stranger. MeiteiLon STT therefore keeps 60 of the 293 speakers out of training ("Voices never heard
  in training", below).

**Scoring** (`meiteilon_stt/text.py`, `meiteilon_stt/metrics.py`):
* Unicode NFC.
* Annotation tags (`<unintelligible>`, `<noise>`, `[...]`) are removed: they are not words.
* Punctuation is removed: ꯫, dandas, ASCII and general punctuation.
* White space is collapsed.
* WER and CER are pooled over the set: total edits over total reference length.
* CER counts spaces. *CER-nospace* ignores word-boundary disagreements (ꯑꯗꯨꯒꯨꯝꯕ / ꯑꯗꯨ ꯒꯨꯝꯕ), which
  are spelling choices, not recognition errors.
* A *folded* score also merges the two spellings of the final I (ꯢ / ꯏ). It is reported beside the
  strict score; in this test set the two are equal.

## Results so far

Word and character error rates in %, greedy decoding, on the 2,725 test clips:

| system | WER | CER | CER-nospace | conversation WER | extempore WER | read WER |
|---|---|---|---|---|---|---|
| AI4Bharat IndicConformer, Manipuri (2024, hybrid CTC/RNNT large, ONNX export, CTC head) | 26.6 | 7.7 | 8.0 | 40.3 | 20.6 | 22.3 |
| AI4Bharat IndicConformer 600M multilingual, Manipuri head (third-party int8 sherpa-onnx export) | 29.3 | 11.4 | 11.9 | 52.6 | 19.3 | 17.3 |
| AI4Bharat IndicConformer 600M multilingual, official release, CTC decoder | 20.0 | **5.8** | **6.1** | 30.3 | 15.5 | 15.0 |
| AI4Bharat IndicConformer 600M multilingual, official release, RNN-T decoder | **19.7** | 6.2 | 6.4 | 31.0 | **14.8** | **14.7** |
| **MeiteiLon STT** (Omnilingual CTC 1B, fine-tuned), greedy | 23.4 | 6.6 | 6.8 | 34.4 | 18.7 | 18.4 |
| **MeiteiLon STT**, with its character 8-gram language model | 20.1 | 6.1 | 6.3 | **29.3** | 16.2 | 15.2 |

* The official 600M release (`baselines/indicconformer600m_official.py`, run as the authors' own code
  runs it) is the strongest: 19.7 WER with its RNN-T decoder, close to its published 18.7. **This is the
  bar to beat.**
* MeiteiLon STT with its language model is 0.4 points of WER behind it, and 0.1 behind its CTC decoder.
  Its CER (6.1) lies between the two (5.8 and 6.2). It is the most accurate system on conversation, the
  hardest scenario. Against the RNN-T decoder it is 1.4 points behind on extempore speech and 0.5 on
  read speech.
* The language model does much of the work: greedy decoding alone gives 23.4. The IndicConformer numbers
  use no language model.
* The third-party int8 export of the same model loses 9 points, nearly all on conversation (52.6
  against 30.3). Conversation clips are short (median 2.3 s, against 7 to 8 s elsewhere), and the
  export's errors there are mostly dropped characters.

**Published numbers for the same split**, from their authors, not reproduced here, and their scoring
may differ from ours:
* IndicConformer 600M: 18.7 WER and 5.9 CER (Sthanika benchmark, September 2026).
* SraVaani 1.0: 21.7 WER and 7.1 CER (Sthanika benchmark).
* IndicConformer Manipuri, int8: 31.2 WER; Shruti Manipuri: 36.0 WER (the Udgam Labs model card).

**Meta's Omnilingual ASR** lists Manipuri among its 1,600+ languages, but its alphabet has no Meitei
Mayek. Run as released, it writes what it hears in Latin or Bengali letters, so it cannot be scored
here. For example, it writes ꯄꯥꯎꯃꯤꯁꯤꯡ ꯉꯥꯛꯅꯕ ꯀꯃꯤꯇꯤꯒꯤ ꯃꯇꯨꯡ ꯏꯟꯅ as "paumi sing ngak naba komite gi
matung inna". It does hear Manipuri well, which is why it is the starting point below.

### Voices never heard in training

A recognizer is only useful if it hears people it was never trained on. The test split cannot show
that by itself, because all of its speakers are also in the training split. So two tests are added.

**1. 60 test speakers kept out of training** (`meiteilon_stt/data/heldout_speakers.txt`, chosen by
`meiteilon_stt/data/holdout.py`):
* They were drawn in a fixed pseudo-random order, with women and men in the test split's proportion.
* They have 660 of the 2,732 test clips (1.29 h) and 24.0 h of training clips (5.6 % of 432 h).
* Their training clips are left out of everything MeiteiLon STT learns from: the acoustic model and
  the language models.
* `evaluate` scores the "unseen" and "seen" speakers separately, within each scenario. The unseen
  speakers' clips lean towards extempore speech (79 % of their audio, against 68 % overall).

WER in %, seen / unseen speakers:

| system | conversation | extempore | read | all |
|---|---|---|---|---|
| AI4Bharat IndicConformer, Manipuri | 40.3 / 40.1 | 20.3 / 21.1 | 23.3 / 20.0 | 27.2 / 24.6 |
| AI4Bharat IndicConformer 600M, official, CTC | 29.7 / 33.9 | 15.4 / 15.8 | 15.4 / 14.0 | 20.2 / 19.1 |
| AI4Bharat IndicConformer 600M, official, RNN-T | 30.8 / 32.2 | 14.7 / 15.1 | 14.8 / 14.2 | 20.2 / 18.2 |
| **MeiteiLon STT**, greedy | 33.9 / 36.9 | 18.6 / 19.0 | 19.4 / 16.0 | 23.8 / 22.2 |
| **MeiteiLon STT**, character LM | 28.8 / 32.0 | 16.1 / 16.3 | 16.0 / 13.0 | 20.4 / 19.0 |

* The other systems were trained on IndicVoices, so to them all 293 speakers are familiar. Their two
  numbers show only how hard the two groups are: about equally hard, within 1.4 points in conversation
  and in extempore speech. (The read group is small: 30 clips, 400 words.)
* For MeiteiLon STT the gap between the two numbers is the cost of a voice it never heard, and it is
  small: 16.3 against 16.1 in extempore speech, 32.0 against 28.8 in conversation (203 clips). On the
  60 unseen speakers it scores 19.0, level with the 600M model (19.1 CTC, 18.2 RNN-T), which was trained
  on these people's voices.

**2. Rasa's Manipuri test split** (AI4Bharat, `meiteilon_stt/data/rasa.py`):
* 2,611 clips, 5.14 h. A woman and a man, both professional voice artists, recorded in a studio.
* Neither voice is in IndicVoices, and Rasa is not in MeiteiLon STT's training data. So this tests new
  voices, a new microphone and a new way of speaking: careful reading, and acting.
* 15 styles: Wikipedia, conversation, names, news, books, six emotions, assistant prompts.

WER and CER in %, greedy decoding:

| system | WER | CER | emotions WER | names WER | other styles WER |
|---|---|---|---|---|---|
| AI4Bharat IndicConformer, Manipuri | 21.6 | 6.8 | 13.0 | 58.1 | 22.2 |
| AI4Bharat IndicConformer 600M, official, CTC | 16.5 | **3.5** | 9.9 | 65.7 | **15.4** |
| AI4Bharat IndicConformer 600M, official, RNN-T | **16.4** | 3.9 | **9.8** | 65.3 | **15.4** |
| **MeiteiLon STT**, greedy | 19.0 | 3.8 | 12.4 | 59.3 | 18.6 |
| **MeiteiLon STT**, character LM | 17.9 | 3.7 | 11.4 | **57.7** | 17.4 |

* Names are the hard part: 465 clips of train, company, place and person names, most of them not
  Manipuri. Most errors there are near misses of a letter or two, on names that have no fixed Meitei
  Mayek spelling. For example, the reference has ꯁꯤꯀꯟꯗꯔꯥꯕꯥꯗ (Secunderabad) and the model wrote
  ꯁꯤꯀꯟꯗ꯭ꯔꯕꯥꯗ. With the CTC decoder the character error rate on names is 14.9 %, against 3.5 %
  overall. The older, Manipuri-only model does better on names (58.1 WER) and worse on everything else.
* The folded score, which merges the two spellings of final I, is 0.9 points lower here (15.6 WER for
  the CTC decoder): the Rasa transcripts use both.
* MeiteiLon STT is 1.5 points behind the 600M model on Rasa (17.9 against 16.4; folded 17.0 against
  15.6), but the best of all systems on names (57.7). Rasa is careful studio reading by actors, and
  MeiteiLon STT has trained only on IndicVoices' natural speech.

### The first GPU run

[`results/meiteilon_stt_omni1b_r1_summary.json`](results/meiteilon_stt_omni1b_r1_summary.json) holds the
notebook's summary.
* Omnilingual CTC 1B on one A100 80 GB: 320 s of audio per batch, 5,395 batches per epoch, two epochs
  (10,790 steps), about 0.96 s per step, so about 2.9 hours of training.
* Dev WER (650 held-out training clips, greedy) every 1,000 steps: 35.6, 31.9, 29.3, 27.5, 27.9, 25.8,
  25.1, 24.3, 23.8, 23.9, and 23.6 at the last step, which is the model kept.
* Decoder, chosen on dev: the character 8-gram with weight 0.35, no insertion bonus, beam 32 (dev WER
  20.1). The best word 3-gram setting reached 20.9.

## Training data

| corpus | what | used for |
|---|---|---|
| IndicVoices Manipuri `train` | 224,274 clips, 432.1 h, 1,134 speakers; natural speech: extempore 295.5 h, conversation 92.1 h, read 44.6 h; transcripts in Meitei Mayek (2.5 M words, 225,605 distinct) | acoustic model, language model; without the 60 held-out speakers (24.0 h), so 408 h |
| Rasa Manipuri `test` (AI4Bharat) | 2,611 clips, 5.14 h, two studio voice artists not in IndicVoices, 15 reading styles (news, Wikipedia, conversation, names, six emotions, ...) | test only |
| MWirelabs Meitei monolingual corpus | 1.77 M sentences in Bengali script; converted to Meitei Mayek with MeiteiLon TTS's `scripts/beng2mtei.py` and filtered: 1.22 M sentences, 22.1 M words | not yet: it lowers the share of unseen test words only from 6.3 % to 5.3 % (alone it leaves 19.5 % unseen: written news, not speech). To be tried as a second language model once the acoustic model is trained |

Other corpora were checked and set aside:
* IndicTTS Manipuri: two studio voices, Bengali-script transcripts.
* IndicVoices-R: a restored copy of IndicVoices clips, so it would duplicate the training data.
* FLEURS: it has no Manipuri.

## The recipe

1. **Encoder:** Meta's Omnilingual ASR CTC 1B (v2, Apache-2.0).
   * It was pre-trained on 4.3 M hours in 1,600+ languages and fine-tuned for recognition in all of
     them, Manipuri included.
   * Its paper recommends starting language-specific fine-tuning from these CTC models.
2. **A Meitei Mayek output layer:** 57 symbols (CTC blank, space, the Meitei Mayek letters, signs
   and digits).
   * Each new row starts from the row of the letter the model already writes for that sound: ꯀ from
     ক, ꯃ from ম, and so on.
   * So the model writes Meitei Mayek from the first step. Untrained, it already writes ꯑꯁꯤꯒꯤ and
     ꯏꯃꯔꯖꯦꯅ꯭ꯁ (emergency) for ꯑꯁꯤꯒꯤ and ꯏꯃꯔꯖꯦꯟꯁꯤ.
3. **Fine-tuning** on the 408 h of IndicVoices left once the held-out speakers are out:
   * Speed perturbation (0.9x, 1.0x, 1.1x), gain changes, and SpecAugment-style time masking.
   * A tri-stage learning rate. The head trains alone for the first 300 steps.
   * bf16. On an A100 the 1B model, with up to 320 s of audio per batch. The 1B model does not fit a
     24 GB L4 (its weights, gradients and AdamW states alone take about 16 GB), so there the notebook
     trains the 300M model. Memory measured per training step: about 0.15 GB (1B) and 0.08 GB (300M)
     per second of audio in the batch, so the notebook sets the batch size from the GPU's memory.
   * The best checkpoint is chosen on dev clips held out of the training split (0.3 %, chosen by a hash
     of the clip id).
4. **Language model**, chosen on dev, never on the test set:
   * A word 3-gram or a character 8-gram, interpolated modified Kneser-Ney (`meiteilon_stt/lm.py`,
     pure Python), in a CTC prefix beam search (`meiteilon_stt/decode.py`).
   * The weights are tuned on dev, and the LM is kept only if it beats greedy decoding there.
   * On the training transcripts, 6.3 % of the test words are unseen; a character model has no unseen
     words.
   * Perplexity on the test transcripts: word 3-gram 1,611 per word; character 8-gram 4.13 per
     character.

## CPU trial

The whole pipeline was run here on a CPU, at toy scale:
* the 300M model, 120 steps of 30 s batches, on clips of at most 8 s from one training shard;
* about 0.8 h of audio seen, against about 860 h in the GPU run;
* then the decoder tuning, and 59 test clips.

| dev clips (40) | step 0 (new head, untrained) | step 40 | step 80 | step 120 | step 120 + character LM |
|---|---|---|---|---|---|
| WER | 101.5 % | 80.2 % | 69.2 % | 65.2 % | 46.6 % |
| CER | 57.7 % | 26.4 % | 21.7 % | 20.8 % | 14.9 % |

* On the 59 test clips the character language model took this toy model from 58.7 % to 37.4 % WER.
* Training memory on the CPU was steady at 7.5 to 7.8 GB once the encoder unfroze.
* These numbers only show that every step works and that the model learns. The GPU run trains a model
  three times larger on a thousand times more audio.

## Usage

```bash
pip install -e ".[baselines,test]"     # Python 3.10+; training also needs torch and transformers>=5.27

# transcribe a test set with a baseline, then score (seen and unseen speakers are scored apart)
python -m meiteilon_stt.transcribe --system indicconformer600m_official --split valid --out results/ic600.jsonl
python -m meiteilon_stt.transcribe --system indicconformer600m_official --corpus rasa --split test --out results/ic600_rasa.jsonl
python -m meiteilon_stt.evaluate results/ic600.jsonl results/ic600.jsonl@hyp_rnnt --json results/ic600_scores.json

# pack the corpora, train, then choose the decoder and transcribe the test sets
python -m meiteilon_stt.data.pack --split train --out packs/iv_train
python -m meiteilon_stt.data.pack --split valid --out packs/iv_valid --keep_all
python -m meiteilon_stt.data.pack --corpus rasa --split test --out packs/rasa_test --keep_all
python -m meiteilon_stt.train --packs packs/iv_train --out runs/r1          # leaves out the held-out speakers
python -m meiteilon_stt.tune --checkpoint runs/r1/best.pt --packs packs/iv_train --test_packs packs/iv_valid packs/rasa_test --out runs/r1/decode
python -m meiteilon_stt.evaluate runs/r1/decode/iv_valid_greedy.jsonl runs/r1/decode/iv_valid_lm.jsonl runs/r1/decode/rasa_test_lm.jsonl
```

IndicVoices and Rasa are gated on Hugging Face. Accept their terms once with the account of your token.

## Publish and the browser demo

The trained model is published to Hugging Face with `notebooks/MeiteiLon_STT_Publish_Colab.ipynb`
(Run all; it needs a write token as the Colab secret `HF_WRITE_TOKEN`). It uploads:

* **The model repo** `Chingkheinganba/meiteilon-stt`: float16 weights in the Transformers layout, the
  decoder settings, the character language model, a model card with the results, and an `onnx/` folder
  with the browser model.
* **A free static Space** `Chingkheinganba/meiteilon-stt`: record or upload Manipuri speech and read it
  in Meitei Mayek. **It runs in the visitor's browser** (ONNX Runtime Web, WebAssembly), so there is no
  server, no queue and no cost, and nobody's audio is uploaded. The first visit downloads about 1 GB,
  which the browser keeps. It needs a computer with 8 GB of memory or more.

```python
from meiteilon_stt.recognize import Recognizer
asr = Recognizer.from_pretrained("Chingkheinganba/meiteilon-stt")   # weights, language model, decoder settings
asr.transcribe_batch([(wav, 16000)])                                # wav: float32 mono samples
```

How the browser version is made (`scripts/publish_hf.py`):

* `meiteilon_stt/web_export.py`: the model to ONNX, with the matrix multiplications quantized to int8
  (per output channel; convolutions stay float32, because ONNX Runtime Web has no integer convolution).
  The result is one file under 2 GB, which a browser can load.
* `meiteilon_stt/web_lm.py`: the character language model as a compact binary (tens of MB gzipped,
  instead of a Python pickle), in back-off form with an exact conversion from the interpolated model.
* `web/`: the page. `ctc.js` is a line-for-line port of the beam search in `decode.py`; `lm.js` reads the
  binary. `tests/test_web.py` runs both in Node and checks them against Python: the language-model scores
  and the decoded text must agree.
* Before it uploads, the script scores the float16 model and the int8 file on 100 validation clips, decoded
  the same way, and prints the two. The model card states them. It stops if int8 costs more than 3 WER
  points. Browsers can differ a little from that CPU measurement: integer kernels are not bit-exact
  across devices.

`python scripts/publish_hf.py --run runs/r1 --dry_run` builds everything without uploading and leaves the
page in `hf_build/site/` to serve locally.

## Layout

| path | what |
|---|---|
| `meiteilon_stt/text.py`, `metrics.py`, `evaluate.py` | normalization, WER and CER, the scoring command |
| `meiteilon_stt/data/indicvoices.py`, `data/rasa.py`, `data/pack.py`, `data/dataset.py` | IndicVoices and Rasa download and reading; packing into one audio file and an index; batches and augmentation |
| `meiteilon_stt/data/holdout.py`, `data/heldout_speakers.txt` | the 60 test speakers kept out of training, and how they were chosen |
| `meiteilon_stt/vocab.py`, `model.py`, `train.py` | the output alphabet; the encoder with its Meitei Mayek head; fine-tuning |
| `meiteilon_stt/lm.py`, `decode.py`, `tune.py`, `recognize.py` | n-gram LM; greedy and beam decoding; choosing the decoder on dev; inference |
| `meiteilon_stt/transcribe.py`, `baselines/` | transcribe a test set with any system; the IndicConformer baselines |
| `meiteilon_stt/web_export.py`, `web_lm.py`, `scripts/publish_hf.py`, `hf/` | the browser model and language-model file; the publish script; model card and Space README templates |
| `web/` | the demo page: recorder, worker, ONNX Runtime Web session, CTC beam search with the language model, in JavaScript |
| `tests/` | `pytest` |

## Licences and credits

* **IndicVoices** (AI4Bharat, CC-BY-4.0): training and test data. Credit AI4Bharat and the
  IndicVoices paper wherever a model trained on it is shared.
* **Omnilingual ASR** (Meta, Apache-2.0): the pre-trained encoder.
* **Baselines:**
  * AI4Bharat IndicConformer (MIT): the OpenVoiceOS ONNX export.
  * AI4Bharat IndicConformer 600M (MIT): the official release, and the Docglasses-AI sherpa-onnx export.
* **Rasa** (AI4Bharat, CC-BY-4.0): the Manipuri test split, as a second test set.
* **ONNX Runtime Web** (MIT) runs the browser demo; **Noto Sans Meetei Mayek** (SIL Open Font License,
  `web/OFL.txt`) draws its text. The four example clips are IndicVoices validation recordings (CC BY 4.0).
* **MWirelabs Meitei monolingual corpus** (CC BY-SA 4.0): measured as language-model text; not used yet.
