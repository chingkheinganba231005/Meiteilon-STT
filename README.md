# MeiteiLon STT

Speech recognition for Manipuri, written in Meitei Mayek (ꯃꯩꯇꯩ ꯃꯌꯦꯛ).

This is the second step of the MeiteiLon roadmap, after
[MeiteiLon TTS](https://github.com/chingkheinganba231005/Manipuri-TTS): speech synthesis, speech
recognition, a Manipuri language model, and then a Manipuri voice assistant built from the three.

The aim is the most accurate Manipuri recognizer there is, measured openly on the same test set as
the systems it is compared with.

**Status.**
* Done:
  * The test set and the scoring.
  * Two tests of voices the recognizer never heard: 60 test speakers kept out of training, and the
    Rasa studio recordings (below).
  * Three open baselines are measured. The strongest, AI4Bharat's IndicConformer 600M, scores 19.7 WER.
  * The training recipe and its language-model decoder are written, and every step of the notebook has
    run on a CPU (see "CPU trial" below).
* Next: one GPU training run with
  [`notebooks/MeiteiLon_STT_Colab.ipynb`](notebooks/MeiteiLon_STT_Colab.ipynb) (Run all). It sizes the
  run to the GPU: the 1B model on an A100 (best), the 300M model on an L4.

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
| AI4Bharat IndicConformer 600M multilingual, official release, CTC decoder | 20.0 | **5.8** | **6.1** | **30.3** | 15.5 | 15.0 |
| AI4Bharat IndicConformer 600M multilingual, official release, RNN-T decoder | **19.7** | 6.2 | 6.4 | 31.0 | **14.8** | **14.7** |
| **MeiteiLon STT** | GPU run next | | | | | |

* The official 600M release (`baselines/indicconformer600m_official.py`, run as the authors' own code
  runs it) is the strongest: 19.7 WER with its RNN-T decoder, close to its published 18.7. **This is the
  bar to beat.**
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
| AI4Bharat IndicConformer 600M, official, RNN-T | 30.8 / 32.2 | 14.7 / 15.1 | 14.8 / 14.2 | 20.2 / 18.2 |
| **MeiteiLon STT** | GPU run next | | | |

* The other systems were trained on IndicVoices, so to them all 293 speakers are familiar. Their two
  numbers show only how hard the two groups are: about equally hard, within 1.4 points in conversation
  and in extempore speech. (The read group is small: 30 clips, 400 words.)
* For MeiteiLon STT the gap between the two numbers is the cost of a voice it never heard.

**2. Rasa's Manipuri test split** (AI4Bharat, `meiteilon_stt/data/rasa.py`):
* 2,611 clips, 5.14 h. A woman and a man, both professional voice artists, recorded in a studio.
* Neither voice is in IndicVoices, and Rasa is not in MeiteiLon STT's training data. So this tests new
  voices, a new microphone and a new way of speaking: careful reading, and acting.
* 15 styles: Wikipedia, conversation, names, news, books, six emotions, assistant prompts.

WER and CER in %, greedy decoding:

| system | WER | CER | emotions WER | names WER | other styles WER |
|---|---|---|---|---|---|
| AI4Bharat IndicConformer, Manipuri | 21.6 | 6.8 | 13.0 | **58.1** | 22.2 |
| AI4Bharat IndicConformer 600M, official, CTC | 16.5 | **3.5** | 9.9 | 65.7 | **15.4** |
| AI4Bharat IndicConformer 600M, official, RNN-T | **16.4** | 3.9 | **9.8** | 65.3 | **15.4** |
| **MeiteiLon STT** | GPU run next | | | | |

* Names are the hard part: 465 clips of train, company, place and person names, most of them not
  Manipuri. Most errors there are near misses of a letter or two, on names that have no fixed Meitei
  Mayek spelling. For example, the reference has ꯁꯤꯀꯟꯗꯔꯥꯕꯥꯗ (Secunderabad) and the model wrote
  ꯁꯤꯀꯟꯗ꯭ꯔꯕꯥꯗ. With the CTC decoder the character error rate on names is 14.9 %, against 3.5 %
  overall. The older, Manipuri-only model does better on names (58.1 WER) and worse on everything else.
* The folded score, which merges the two spellings of final I, is 0.9 points lower here (15.6 WER for
  the CTC decoder): the Rasa transcripts use both.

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

## Layout

| path | what |
|---|---|
| `meiteilon_stt/text.py`, `metrics.py`, `evaluate.py` | normalization, WER and CER, the scoring command |
| `meiteilon_stt/data/indicvoices.py`, `data/rasa.py`, `data/pack.py`, `data/dataset.py` | IndicVoices and Rasa download and reading; packing into one audio file and an index; batches and augmentation |
| `meiteilon_stt/data/holdout.py`, `data/heldout_speakers.txt` | the 60 test speakers kept out of training, and how they were chosen |
| `meiteilon_stt/vocab.py`, `model.py`, `train.py` | the output alphabet; the encoder with its Meitei Mayek head; fine-tuning |
| `meiteilon_stt/lm.py`, `decode.py`, `tune.py`, `recognize.py` | n-gram LM; greedy and beam decoding; choosing the decoder on dev; inference |
| `meiteilon_stt/transcribe.py`, `baselines/` | transcribe a test set with any system; the IndicConformer baselines |
| `tests/` | `pytest` |

## Licences and credits

* **IndicVoices** (AI4Bharat, CC-BY-4.0): training and test data. Credit AI4Bharat and the
  IndicVoices paper wherever a model trained on it is shared.
* **Omnilingual ASR** (Meta, Apache-2.0): the pre-trained encoder.
* **Baselines:**
  * AI4Bharat IndicConformer (MIT): the OpenVoiceOS ONNX export.
  * AI4Bharat IndicConformer 600M (MIT): the official release, and the Docglasses-AI sherpa-onnx export.
* **Rasa** (AI4Bharat, CC-BY-4.0): the Manipuri test split, as a second test set.
* **MWirelabs Meitei monolingual corpus** (CC BY-SA 4.0): measured as language-model text; not used yet.
