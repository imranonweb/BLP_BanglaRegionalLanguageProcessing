# Pretrained ASR Model Selection, Audio-Transcript Alignment, and Low-Resource Evaluation Strategy

**Project:** Evaluating Automatic Speech Recognition Models for Regional Bangla Speech  
**Document Status:** Phase 3 Pre-Experiment Technical & Methodological Report (No Training Executed)  
**Date:** December 26, 2026  

---

## 1. Executive Summary & Dataset Context

This report evaluates three candidate pretrained Automatic Speech Recognition (ASR) checkpoints for benchmarking—and potentially adapting—on regional Bangla speech:

1. **`openai/whisper-small`** — Multilingual sequence-to-sequence Transformer encoder–decoder [1], [2].
2. **`bengaliAI/BanglaConformer`** — Native Bengali Conformer-CTC subword model trained on 1,177.94 hours of crowdsourced Bangla speech [3], [4].
3. **`arijitx/wav2vec2-large-xlsr-bengali`** — Self-supervised multilingual Wav2Vec 2.0 Large backbone fine-tuned with character-level CTC on Bangladeshi Bengali speech [5]–[7].

### Grounding in Our Inspected Dataset (`BLP-Research`)
Before comparing model requirements, a read-only header and file inspection of our local dataset (`dataset/raw_audio/`, `dataset/transcripts/`, and `dataset/metadata/metadata - Sheet1.csv`) established the following empirical constraints:

- **Sample Count:** 8 speaker recordings (`S01`–`S08`) paired with 8 complete document-level UTF-8 `.txt` transcripts.
- **Total Audio Duration:** **4,207.00 seconds (70 minutes 7.0 seconds, or ~1.17 hours)** across all 8 files, ranging from **5m 26.7s** (`S08.wav`) to **10m 57.6s** (`S07.wav`).
- **Raw Audio Format:** Uncompressed **16-bit PCM WAV, 48,000 Hz (48 kHz) sample rate, 2 channels (stereo)**.
- **Regional Distribution:** 8 speakers spanning **7 districts/varieties**—Kushtia (`S01`), Rangpur (`S02`), Narayanganj (`S03`, `S04`), Bhola (`S05`), Khulna (`S06`), Jhenaidah (`S07`), and Chandpur (`S08`). Only Narayanganj currently has two speakers; the remaining six regions have $N = 1$ speaker each.
- **Transcript & Discourse Structure:** Read-only inspection of `S01.txt` and `S08.txt` shows **spontaneous, multi-turn interview dialogues** containing both interviewer prompts (mostly Standard Colloquial Bangla) and regional participant responses, frequent English code-switching written in Bangla script (e.g., *ওয়ার্কশপ*, *কমিউনিকেট*, *সপ্ট স্কিল*), regional lexical/phonological forms (e.g., Kushtia *কোনে যাচ্ছিস*, *কদু*, *লাইছিস*; Chandpur *হারলেই*, *পোলাপাইন*, *সিনিয়রের গো লগে*), minimal punctuation, and **no utterance-level timestamps or speaker-turn tags**.
- **Local Compute Environment:** Windows workstation without an NVIDIA CUDA GPU (`nvidia-smi` unavailable).

Because **all three candidate models require 16 kHz mono audio** and **cannot be trained directly on unsegmented 5–11 minute recordings**, preprocessing, speaker-turn awareness, and forced alignment are mandatory prerequisites prior to model experimentation.

---

## 2. Side-by-Side Technical Comparison Matrix

| Dimension | `openai/whisper-small` [1], [2] | `bengaliAI/BanglaConformer` [3], [4] | `arijitx/wav2vec2-large-xlsr-bengali` [5]–[7] |
| :--- | :--- | :--- | :--- |
| **Architecture Paradigm** | Transformer Encoder–Decoder (Autoregressive Seq2Seq) | Conformer Encoder + Linear CTC Decoder (`EncDecCTCModelBPE`) | CNN Feature Extractor + Transformer Encoder + Character CTC (`Wav2Vec2ForCTC`) |
| **Parameter Count** | ~244M (12 enc + 12 dec layers, $d_{\text{model}}=768$) | ~121M (NeMo Conformer-Large CTC config) | ~315M–317M (7 CNN blocks + 24 Transformer layers, $d_{\text{model}}=1024$) |
| **Tokenizer / Output Unit** | Multilingual byte-level BPE (`vocab_size = 51,865`) | BanglaBERT-Large WordPiece subwords (`vocab_size = 32,000`) [8] | Character-level Bengali CTC vocabulary (`vocab_size = 111`) |
| **Bengali Training Data** | ~1.3 hrs native `bn` ASR + ~1,988 hrs `bn`$\rightarrow$`en` translation (out of 680k hrs) [1] | **1,177.94 hrs** native crowdsourced Bangla across 22,645 speakers (`OOD-Speech`) [4] | **40,000 utterances** (~45–55 hrs subset) from OpenSLR SLR53 Bangladeshi Bengali [5], [7] |
| **Reported Bengali WER** | Poor zero-shot WER (often >100% in original paper without fine-tuning) [1] | **22.4%** (in-domain val) / **69.25%** (17-domain OOD test; CER 42.13%) [3], [4] | **32.45%** on ~4,200 held-out SLR53 test utterances (greedy CTC, no LM) [5] |
| **Required Audio Input** | 16 kHz, mono; converted to 80-channel log-Mel spectrogram (30s window) | 16 kHz, mono WAV (preprocessed via `sox` / resampler; 80-dim Mel features) | 16 kHz, mono raw float waveform (zero-mean, unit-variance normalized) |
| **Primary Framework** | Hugging Face `transformers` (`WhisperForConditionalGeneration`) + `peft` | NVIDIA NeMo (`nemo_toolkit['all']==1.19.0`, PyTorch Lightning) [3] | Hugging Face `transformers` (`Wav2Vec2ForCTC`, `Wav2Vec2Processor`) |
| **Max Segment Length (Training)** | Hard cap: **30.0 s** audio and **448 target BPE tokens** [1], [2] | Recommended **2–20 s** per manifest entry (long files trigger $O(T^2)$ OOM) | Recommended **2–15 s** per clip (50 Hz × 24 Large layers causes OOM >20–25 s) |
| **License** | **Apache-2.0** (Permissive) [2] | **MIT** (Permissive) [3] | **CC-BY-SA-4.0** (Attribution + ShareAlike copyleft) [5] |
| **Windows Local Usability** | High (CPU inference possible; GPU recommended for fine-tuning) | Low on native Windows (NeMo 1.19 build deps favor Linux / Google Colab) | Medium–High (runs cleanly via `transformers`; GPU needed for training) |

---

## 3. Detailed Investigation of Candidate Checkpoints

### 3.1 `openai/whisper-small`

#### Architecture
`openai/whisper-small` is an autoregressive sequence-to-sequence Transformer encoder–decoder introduced by Radford et al. [1]. Input audio is converted into an 80-channel log-magnitude Mel spectrogram computed on 25 ms windows with a 10 ms stride [1]. Two 1D convolutional layers (filter width 3, GELU activation, second conv stride 2) downsample the spectrogram by $2\times$ (from 3,000 frames per 30 s chunk to 1,500 encoder positions), add sinusoidal positional embeddings, and pass representations through **12 encoder Transformer blocks** ($d_{\text{model}} = 768$, 12 attention heads, feed-forward dimension 3,072) [1], [2]. The **12-layer Transformer decoder** uses learned positional embeddings (`max_target_positions = 448`), cross-attends to encoder states, and predicts byte-level Byte-Pair Encoding (BPE) tokens (`vocab_size = 51,865`, including special task/language/timestamp control tokens such as `<|bn|>`, `<|transcribe|>`, `<|notimestamps|>`) [1], [2].

#### Pretraining and Fine-Tuning History
Whisper was pretrained via weak supervision on **680,000 hours** of web-scraped audio–transcript pairs, of which 117,000 hours covered 96 non-English languages and 125,000 hours covered $X \rightarrow \text{English}$ speech translation [1]. `openai/whisper-small` is a foundational multitask checkpoint and has **not** been domain-fine-tuned specifically for Bengali [2].

#### Bengali Language Support
Bengali (`bn`) is officially supported via the `<|bn|>` language tag, but native Bengali ASR supervision in OpenAI's pretraining mix was severely limited: Appendix E of Radford et al. reports roughly **1.3 hours** of Bengali-to-Bengali transcription data alongside **~1,988 hours** of Bengali-to-English translation audio [1]. Consequently, out-of-the-box zero-shot `whisper-small` exhibits very high Word Error Rates on standard Bengali benchmarks (exceeding 100% WER on FLEURS/Common Voice zero-shot tables in [1]) and occasionally suffers from script confusion (e.g., outputting Devanagari or Latin transliteration unless constrained with `language="bn"` and `task="transcribe"`). However, its acoustic encoder benefits from cross-lingual transfer and adapts strongly when fine-tuned on Bengali speech.

#### Input Audio Requirements
- **Format:** 16,000 Hz, single-channel (mono) float32 waveform [1], [2].
- **Windowing:** `WhisperFeatureExtractor` pads or truncates every training clip to **exactly 30.0 seconds** (3,000 Mel frames) [2]. For long-form inference (e.g., our 5–11 minute files), Whisper relies either on its native seek-and-timestamp buffered decoding algorithm [1] or Hugging Face's chunked pipeline (`chunk_length_s=30`).
- **Required Action for Our Dataset:** Convert 48 kHz stereo WAVs to 16 kHz mono working copies without altering raw files.

#### Model Size and Hardware Requirements
- **Size:** **244M parameters** (~967 MB in FP32; ~484 MB in FP16) [1], [2].
- **Inference Hardware:** Runs on CPU (slow for 70 minutes of audio—typically 0.5×–2× real-time depending on CPU cores and `faster-whisper`/PyTorch backend) or comfortably within **2–3 GB VRAM** on GPU in FP16.
- **Fine-Tuning Hardware:** Full FP16 fine-tuning requires **~8–12 GB GPU VRAM** (batch size 4–8 with gradient checkpointing); LoRA/PEFT fine-tuning reduces memory to **~4–6 GB VRAM**, fitting easily on a free Google Colab Tesla T4 (16 GB VRAM) [9], [10].

#### Fine-Tuning Framework
- Hugging Face ecosystem: `transformers` (`WhisperProcessor`, `WhisperForConditionalGeneration`, `Seq2SeqTrainer`, `Seq2SeqTrainingArguments`), `datasets`, `evaluate` (`jiwer`), and `peft` (for LoRA adaptation) [2], [9], [10].

#### Dataset Preparation Requirements
- Audio–transcript pairs segmented to **$\le 30$ seconds** (ideally **5–20 seconds** for Bengali; see Known Limitations below).
- Tokenized target transcript length **strictly $< 448$ tokens** (`max_target_positions = 448`), including special prompt tokens [2].
- Consistent Unicode NFC normalization of Bengali text prior to tokenization.

#### Licensing
- **Apache License 2.0** — Permissive open-source license permitting academic research, modification, redistribution of fine-tuned weights, and commercial use with attribution [2].

#### Known Limitations
1. **High Bengali Token Fertility & 448-Token Truncation:** Because Whisper uses a GPT-2-derived byte-level BPE tokenizer trained predominantly on English/Latin text, single Bengali UTF-8 characters (3 bytes each) and conjuncts (*যুক্তবর্ণ*) fragment into multiple BPE tokens. Fast conversational Bengali in a 25–30 s window can exceed `max_target_positions = 448`, causing silent target truncation during training or premature cutoffs during inference. Keeping segments to **5–15 seconds** prevents token overflow.
2. **Autoregressive Hallucination & Repetition Loops:** On background noise, long pauses, or dialectal disfluencies, Seq2Seq decoders can enter degenerate repetition loops (repeating a phrase dozens of times) [1].
3. **Weak Zero-Shot Baseline on Regional Bangla:** Due to only ~1.3 hours of native Bengali pretraining transcription data [1], zero-shot `whisper-small` acts as a lower-bound multilingual baseline rather than a strong Bangla specialist prior to fine-tuning.

---

### 3.2 `bengaliAI/BanglaConformer`

#### Architecture
`bengaliAI/BanglaConformer` is a **Conformer-CTC** model built with the NVIDIA NeMo ASR toolkit (`nemo.collections.asr.models.EncDecCTCModelBPE`) [3], [4]. Based on Gulati et al.'s Conformer (*Convolution-augmented Transformer*) architecture [11], each encoder block sandwiches a depthwise separable convolution module and multi-head self-attention module between two macaron-style feed-forward half-step modules. This hybrid design captures both **global acoustic context** (via self-attention) and **local phonetic/articulatory transitions** (via convolution)—a notable advantage for regional pronunciation shifts. Instead of an autoregressive text decoder, it projects encoder frames directly through a linear layer trained with **Connectionist Temporal Classification (CTC)** [12] over a **32,000-token WordPiece subword vocabulary** inherited directly from `csebuetnlp/banglabert_large` [3], [8].

#### Pretraining and Fine-Tuning History
Released by **Bengali.AI** alongside the *OOD-Speech* benchmark paper (Rakib et al., 2023 [4]), `BanglaConformer` was trained for **164 epochs** on the primary training split of **OOD-Speech**, comprising **1,177.94 hours** of crowdsourced read speech recorded by **22,645 native Bengali speakers** [3], [4]. In NeMo nomenclature, it uses the `conformer_ctc_bpe` large recipe trained via multi-GPU Distributed Data Parallel (DDP) [3].

#### Bengali Language Support
Among the three candidates, `bengaliAI/BanglaConformer` has by far the strongest **native Bengali acoustic and lexical foundation**:
- Trained on **>1,177 hours** of native Bengali audio (over $20\times$ more labeled Bengali hours than `arijitx/wav2vec2-large-xlsr-bengali` and ~$900\times$ more native Bengali transcription hours than `whisper-small`) [1], [4], [5].
- Reusing the `banglaBERT-large` tokenizer (32k subwords pretrained on 27.5 GB of diverse Bengali text [8]) gives broad coverage of Bengali morphology and common transliterated loanwords.
- On the in-distribution validation split, the model card reports **22.4% WER**; however, on the challenging 23.03-hour, 17-domain Out-of-Distribution (`OOD-Speech`) test benchmark (spanning TV dramas, talk shows, sermons, and spontaneous speech), it achieved **69.25% WER** and **42.13% CER** [3], [4]—directly illustrating why spontaneous/regional speech remains an open research problem in Bangla ASR.

#### Input Audio Requirements
- **Format:** **16,000 Hz, single-channel (mono) WAV** files [3]. The original authors resampled all recordings to 16 kHz mono using `sox` prior to feature extraction (80-band log-Mel filterbanks computed internally by NeMo's `AudioToMelSpectrogramPreprocessor`) [3].
- **Inference Input:** NeMo's `asr_model.transcribe(paths2audio_files=[...])` reads paths to 16 kHz mono WAV files on disk [3]. Passing 10-minute WAV files directly into a single forward pass causes excessive memory allocation in Conformer self-attention layers; audio must be chunked into utterance-level WAV segments first.

#### Model Size and Hardware Requirements
- **Size:** **~121M parameters** (~460–490 MB `.nemo` checkpoint archive containing model weights, YAML config, and tokenizer) [3], [4].
- **Inference Hardware:** Very fast non-autoregressive CTC inference (~1.5–2.5 GB VRAM on GPU; feasible on CPU inside Linux/WSL2/Colab for short segments).
- **Fine-Tuning Hardware:** ~6–10 GB GPU VRAM for short utterances (5–15 s) in mixed precision (FP16) on a single T4/L4 GPU.

#### Fine-Tuning Framework
- **NVIDIA NeMo Toolkit** + **PyTorch Lightning** (`nemo_toolkit['all']==1.19.0` with `torchmetrics==0.9.2` and `Cython`, as explicitly documented on the official Hugging Face model card [3]).
- Fine-tuning is configured via Hydra/OmegaConf YAML configs (`speech_to_text_ctc_bpe.py`) or programmatically updating `asr_model.setup_training_data(...)`, `asr_model.setup_validation_data(...)`, and passing the model to a PyTorch Lightning `pl.Trainer` [3].

#### Dataset Preparation Requirements
- NeMo requires **newline-delimited JSON (`.json` / `.jsonl`) manifest files** where each line represents one segmented utterance:
  ```json
  {"audio_filepath": "/path/to/S01_seg001.wav", "duration": 8.42, "text": "কুষ্টিয়া নিজস্ব আঞ্চলিক ভাষায় এটা বলার কথা"}
  ```
- Each `audio_filepath` must point to an already-resampled **16 kHz mono WAV** segment (typically **2–20 seconds**), with UTF-8 normalized Bengali text free of out-of-alphabet control characters.

#### Licensing
- **MIT License** — Highly permissive open-source license allowing unrestricted academic and commercial use, modification, and redistribution with copyright notice preservation [3].

#### Known Limitations
1. **Strict Dependency Pinning & Windows Incompatibility:** The official model card pins `nemo_toolkit['all']==1.19.0` and `torchmetrics==0.9.2` [3]. NeMo's ASR dependencies (such as `youtokentome` C++ extensions and `sox` bindings) frequently fail to build on native Windows and conflict with bleeding-edge Python versions (e.g., Python 3.13–3.15). **Linux (Google Colab, Kaggle, or WSL2 Ubuntu with Python 3.10)** is strongly recommended for running `BanglaConformer` reliably.
2. **Spontaneous / Out-of-Domain Degradation:** Because OOD-Speech's 1,178-hour training set consists primarily of prompted/crowdsourced read utterances, spontaneous conversational speech and dialectal phonology still induce substantial degradation (69.25% OOD WER in [4]).
3. **Conditional Independence of Greedy CTC:** Without an external n-gram beam-search language model (e.g., KenLM), greedy CTC predicts subword tokens conditionally independently per frame [12], which can yield phonetically plausible subword sequences that form misspelled regional words.

---

### 3.3 `arijitx/wav2vec2-large-xlsr-bengali`

#### Architecture
`arijitx/wav2vec2-large-xlsr-bengali` is a `Wav2Vec2ForCTC` acoustic model operating directly on **raw 16 kHz audio waveforms** [5], [6], [13]. Its architecture comprises three stages:
1. **Multi-layer 1D Convolutional Feature Encoder:** 7 temporal convolution blocks (512 channels, strides `(5,2,2,2,2,2,2)`) that map raw 16 kHz samples into latent speech representations at a **20 ms frame stride (50 frames/second)** with a 25 ms receptive field [6], [13].
2. **Transformer Context Network:** **24 Transformer encoder layers** (`num_hidden_layers = 24`, `hidden_size = 1024`, feed-forward inner dimension `4096`, `16` attention heads) using relative positional convolutional embeddings [5], [6].
3. **Character-Level Linear CTC Head:** A linear projection mapping 1,024-dim context vectors onto **`vocab_size = 111`** character tokens (covering Bengali Unicode vowels, consonants, *kar* vowel diacritics, *hasant*/virama `্`, word-delimiter token `|`, `[UNK]`, and `[PAD]`), trained with Connectionist Temporal Classification (CTC) loss [5], [12].

#### Pretraining and Fine-Tuning History
- **Self-Supervised Base (`facebook/wav2vec2-large-xlsr-53`):** Pretrained by Conneau et al. [6] via contrastive masked latent speech representation learning on **~56,000 hours** of unlabeled speech across **53 languages** (drawn from MLS, CommonVoice, and BABEL—including Bengali telephone speech in BABEL).
- **Supervised Bengali Fine-Tuning (`arijitx`):** Fine-tuned on a **40,000-utterance subset** of the Google/OpenSLR **SLR53 Large Bengali ASR Training Data** corpus (~196,000 total crowdsourced Bangladeshi Bengali utterances introduced by Kjartansson et al. [7]) and evaluated on **~4,200 held-out utterances** [5].

#### Bengali Language Support
- Specifically fine-tuned on **Bangladeshi Bengali** (`SLR53`) rather than exclusively West Bengal varieties [5], [7], achieving **32.45% test WER** on held-out SLR53 sentences using pure greedy CTC decoding without a language model [5].
- Because its output head is **character-level (`vocab_size = 111`)**, it is structurally capable of spelling novel **regional dialect words** phoneme-by-phoneme (unlike fixed word-level systems), provided the acoustics map cleanly to Bengali graphemes. However, any character absent from its 111-token `vocab.json` (e.g., certain punctuation marks, Latin characters, or unnormalized Unicode variants) maps to `[UNK]` unless normalized first.

#### Input Audio Requirements
- **Format:** **16,000 Hz, single-channel (mono)** raw float waveform [5].
- `Wav2Vec2Processor` normalizes each input array to zero mean and unit variance before passing `input_values` to the CNN encoder [5]. Unlike Whisper, it does **not** resample automatically if raw NumPy tensors are passed at 48 kHz—explicit resampling from 48 kHz stereo to 16 kHz mono is mandatory [5].

#### Model Size and Hardware Requirements
- **Size:** **~315M–317M parameters** (~1.26 GB in FP32; the largest of the three models) [5], [6].
- **Inference Hardware:** Runs in `transformers` on CPU (moderate speed on short 5–15 s chunks) or **~2.5–4 GB GPU VRAM** in FP16. Note: Hugging Face's `pipeline("automatic-speech-recognition", chunk_length_s=15, stride_length_s=2)` must be used for long audio; feeding a full 10-minute recording (~30,000 Transformer frames at 50 Hz) directly into 24 Large self-attention layers will immediately exhaust 16–24 GB of GPU RAM.
- **Fine-Tuning Hardware:** Requires **~10–16 GB GPU VRAM** even with `model.freeze_feature_encoder()`, FP16 mixed precision, `gradient_checkpointing=True`, and small per-device batch sizes (2–4) with gradient accumulation on 5–12 s clips. Fits on a 16 GB Colab T4 GPU only when utterance durations are strictly capped ($\le 12\text{--}15\text{ s}$).

#### Fine-Tuning Framework
- Hugging Face `transformers` (`Wav2Vec2ForCTC`, `Wav2Vec2Processor`, `Trainer`, `TrainingArguments`) with a custom `DataCollatorCTCWithPadding` that dynamically pads `input_values` and replaces label padding with `-100` for PyTorch `CTCLoss` [5], [13].

#### Dataset Preparation Requirements
- Short segmented audio clips (**2–15 seconds**, 16 kHz mono).
- Exact character-level text hygiene: inspect `processor.tokenizer.get_vocab()` (111 tokens), apply Unicode NFC normalization, strip punctuation/symbols not in `vocab.json`, normalize spaces to the word delimiter `|`, and verify that CTC's hard length constraint ($T_{\text{frames}} > L_{\text{characters}}$) holds for every segment.

#### Licensing
- **Creative Commons Attribution-ShareAlike 4.0 International (`CC-BY-SA-4.0`)** [5] (inherited from OpenSLR SLR53's `CC-BY-SA-4.0` dataset license [7]).
- **Research Impact:** Permitted for academic research and publication with proper attribution, **provided** that if we publicly release fine-tuned derivative weights of this checkpoint, those weights must also be shared under `CC-BY-SA-4.0` (ShareAlike).

#### Known Limitations
1. **Trained on Read Speech Subset Only:** Fine-tuned on only ~20% (40k / 196k utterances) of SLR53, which consists of short, clean, read-aloud prompts [5], [7]. Spontaneous conversational speech, overlapping interviewer turns, faster speaking rates, and regional phoneme lenition (such as Chandpur `/p/` $\rightarrow$ `/h/`) represent a sharp acoustic shift.
2. **No Built-In Language Model:** Pure greedy character-level CTC lacks lexical/syntactic priors [5], [12]; minor acoustic ambiguity frequently produces single-character substitutions or split words (making **CER** essential to report alongside **WER**).
3. **High Memory Footprint on Long Clips:** 24 Transformer layers with $d_{\text{model}}=1024$ at 50 frames/s scale quadratically with clip length, requiring strict duration filtering ($\le 15\text{ s}$) during fine-tuning.

---

## 4. Segmenting and Aligning Long Audio with Complete Transcripts

### 4.1 Why Unaligned 10-Minute Files Cannot Be Used Directly for Training
Our dataset provides **speaker-level recordings (~5.5 to 11 minutes each)** paired with **single continuous TXT transcripts** (roughly 9 KB to 20 KB of UTF-8 Bengali text per file). We **cannot** train ASR models directly on these pairs, nor can we slice them naively:

1. **Architectural & Memory Ceilings:** Whisper's encoder accepts at most **30 seconds** (and 448 target tokens) per example [1], [2]. Conformer-CTC and Wav2Vec2-Large have $O(T^2)$ self-attention memory complexity—a 10-minute recording produces ~30,000 frames in Wav2Vec2, requiring tens of gigabytes of VRAM for a single sample and causing numerical underflow in CTC forward–backward trellis computation.
2. **Why Naive Proportional Slicing Fails:** Cutting audio every 15 seconds and dividing the transcript text into equal word chunks fails catastrophically because human speech contains variable speaking rates, hesitations, laughter, pauses, and interviewer interruptions. Even a 1–2 second boundary mismatch teaches the model false acoustic-to-text mappings and destroys gradient updates.
3. **Critical Discourse Discovery in Our Files (Two-Voice Interviews):** Inspection of `S01.txt` and `S08.txt` revealed that our files contain **both an interviewer (speaking Standard Colloquial Bangla prompts) and the regional participant**, without speaker labels in the `.txt` file. Furthermore, our WAV headers show **2-channel stereo (`ch=2`)** audio at 48 kHz.
   - *Action for Phase 2 (Exploratory Audio Analysis):* Inspect Left vs. Right stereo channels first! If the interviewer and participant were recorded on separate stereo channels (or panned), channel separation aids speaker diarization; if both channels are identical dual-mono mixes, downmixing to 16 kHz mono is straightforward, and interviewer turns should be annotated during alignment.

### 4.2 Candidate Alignment & Segmentation Methodologies

We evaluated three scientifically established pipelines for turning ~70 minutes of long Bengali audio + complete transcripts into clean **5–15 second utterance-level pairs**:

#### Method A: CTC-Segmentation (*Kürzinger et al., 2020* [14]) — *Recommended Primary Automated Method*
- **How It Works:** Originally designed to align long German audio recordings with unsegmented full transcripts [14] (and natively implemented in NVIDIA NeMo's `ctc_segmentation` tool as well as `torchaudio` workflows):
  1. Split the reference `.txt` file into candidate short clauses/phrases (5–15 words each) using pauses/line breaks and heuristic Bengali clause markers.
  2. Run a pretrained **Bengali CTC acoustic model** (`bengaliAI/BanglaConformer` or `arijitx/wav2vec2-large-xlsr-bengali`) over sliding windows of the 16 kHz mono audio to obtain frame-wise log-posterior character/subword probabilities.
  3. Compute a linear-memory trellis path across the entire 10-minute recording to determine exact start and end timestamps $(t_{\text{start}}, t_{\text{end}})$ for every transcript segment, along with a **logarithmic alignment confidence score** [14].
- **Strengths:** Linear memory scaling; specifically engineered for long recordings with unpunctuated or loosely segmented transcripts; outputs a confidence score that automatically flags misaligned spans or untranscribed audio noise for removal.

#### Method B: Meta MMS Forced Aligner (`torchaudio.pipelines.MMS_FA` / `ctc-forced-aligner` [15])
- **How It Works:** Uses Meta's Massively Multilingual Speech (`MMS`, Pratap et al., 2024 [15]) 300M CTC acoustic model supporting 1,100+ languages (including Bengali, ISO `ben`), typically paired with `uroman` universal romanization and TorchAudio's Viterbi forced alignment (`torchaudio.functional.forced_align`) with `<star>` wildcard tokens to absorb pauses or untranscribed speech.
- **Strengths & Caveats:** Works zero-shot across scripts and yields word-level timestamps, which can then be grouped at Silero Voice Activity Detection (VAD) silence boundaries ($\ge 300\text{ ms}$) into 5–15 second clips. However, `uroman` romanization can lose subtle Bengali orthographic distinctions if non-speech regions occur mid-recording, requiring sliding-window chunking for 10-minute files.

#### Method C: VAD + ASR Anchor Alignment + Human Verification Gate
- **How It Works:**
  1. Run **Silero VAD** to detect natural speech pauses ($\ge 350\text{ ms}$) and split each 10-minute recording into natural acoustic utterances of **5–15 seconds** (never cutting mid-syllable).
  2. Run our strongest baseline Bengali ASR model on each VAD chunk to obtain a draft hypothesis.
  3. Use dynamic programming local/global text alignment (Smith–Waterman / Levenshtein anchor matching, following the LibriSpeech alignment principle [16]) to align the ASR hypothesis tokens against the human ground-truth `.txt` transcript and project human ground-truth text spans onto each VAD audio segment.

### 4.3 Recommended Hybrid Pipeline for Our 70-Minute Corpus
Because our entire dataset totals **only ~70.1 minutes across 8 files** (roughly **300–420 segments** of 10–14 seconds each), we have a major scientific advantage: **100% human boundary & speaker verification is completely practical** after automated alignment!

1. **Step 1 (Non-Destructive Working Copy):** Resample `raw_audio/*.wav` (48 kHz stereo) to `dataset/processed_16k_mono/*.wav` (16 kHz mono PCM) after verifying stereo channel content in Phase 2.
2. **Step 2 (Automated Forced Alignment):** Apply **CTC-Segmentation** [14] (or `MMS_FA` word-timestamp alignment [15] snapped to Silero VAD silence boundaries) to generate candidate **5–15 second** segments (`< 250` Whisper BPE tokens, well below the 448-token ceiling).
3. **Step 3 (Confidence Filtering & Speaker-Turn Tagging):** Audit low-confidence segments in a lightweight review table/Praat/Label Studio pass to:
   - Fix any boundary drift, and
   - Tag each segment as `target_regional_speaker` vs. `interviewer` (or `overlap`), ensuring interviewer Standard Bangla prompts do **not** contaminate regional dialect metrics or leak across speaker splits!

---

## 5. Fine-Tuning Strategy for a Very Small Regional Speech Dataset

### 5.1 Scientific Priority: Zero-Shot Benchmarking First, Adaptation Second
In accordance with our project's benchmarking research design, **Experiment Track 1 (Primary Study)** must evaluate all three pretrained checkpoints **zero-shot (without fine-tuning)** on the validated regional segments. Only after establishing rigorous zero-shot baselines (RQ1–RQ4) should we conduct **Experiment Track 2 (Low-Resource Regional Adaptation)**—and only with extreme parameter restraint.

### 5.2 Why Full Fine-Tuning Fails on ~50 Minutes of Training Audio
Updating 100% of weights in models with **121M to 317M parameters** on less than 1 hour of speech (e.g., 5–6 training speakers $\approx 45\text{--}55$ minutes) violates statistical capacity bounds:
- Gradients rapidly overwrite general Bengali phonetic representations learned from 1,178 hours (`BanglaConformer`) or 56,000 hours (`XLSR-53`)—a phenomenon known as **catastrophic forgetting**.
- Validation loss typically diverges within 2–5 epochs while training loss drops near zero.

### 5.3 Recommended Low-Resource Adaptation Protocol

1. **Parameter-Efficient Fine-Tuning (PEFT / LoRA) & Backbone Freezing:**
   - **For `openai/whisper-small` (Top Fine-Tuning Candidate via PEFT):** Freeze the convolutional stem and base weights, and apply **Low-Rank Adaptation (LoRA)** (Hu et al., 2022 [9]) via Hugging Face `peft` [10] targeting attention projection matrices (`q_proj`, `v_proj`, and optionally `k_proj`, `out_proj`) with low rank $r \in \{8, 16\}$, $\alpha = 2r$, `lora_dropout = 0.1`. This reduces trainable parameters from **244M down to ~0.9M–2.4M (<1% of total weights)**, adapting regional acoustic-to-Bangla script mapping while preserving pretrained representations.
   - **For `arijitx/wav2vec2-large-xlsr-bengali`:** Call `model.freeze_feature_encoder()` (mandatory for Wav2Vec 2.0 fine-tuning [13]) **and** freeze the bottom 16–18 of the 24 Transformer encoder layers (or inject LoRA adapters into the top 6–8 layers + CTC head), keeping trainable weights drasticallly constrained.
   - **For `bengaliAI/BanglaConformer`:** Freeze the spectrogram preprocessor and bottom 12+ Conformer blocks, fine-tuning only the top 2–4 Conformer layers and linear CTC projection head.

2. **Acoustic Regularization (SpecAugment):**
   - Enable **SpecAugment** time and frequency masking (Park et al., 2019 [17]) directly on log-Mel spectrograms (Whisper / Conformer) or latent CNN features (`mask_time_prob = 0.05`, `mask_feature_prob = 0.05` in Wav2Vec2). Do **not** apply pitch-shifting or aggressive speed perturbation recklessly without validating that regional vowel formants remain natural.

3. **Conservative Optimization & Early Stopping:**
   - Small learning rate ($1 \times 10^{-5}$ to $3 \times 10^{-5}$ for frozen-backbone/CTC; $1 \times 10^{-4}$ for LoRA adapters only), linear warmup over 10% of steps, weight decay `0.01`, gradient clipping (`max_grad_norm = 1.0`).
   - Evaluate every 25–50 steps on a **strictly speaker-disjoint validation speaker** and apply **Early Stopping** (patience = 3 evaluations) based on validation **CER/WER** rather than training loss.

---

## 6. Risks of Overfitting and Speaker Leakage

### 6.1 Three Distinct Overfitting Modes in Small Speech Datasets
1. **Speaker & Recording-Channel Memorization:** With only 8 recordings, each speaker is confounded with a unique vocal tract profile (fundamental frequency $F_0$, formant spacing), microphone frequency response, and room background acoustics. An over-parameterized model learns speaker/room shortcuts rather than generalizable regional phonology.
2. **Topic & Lexical Memorization (Especially in Seq2Seq Decoders):** Because each participant recounts personal stories (e.g., Kushtia college life and curd in `S01`; university club politics in `S08`), an overfitted Whisper decoder memorizes speaker-specific n-grams in its self-attention decoder and hallucinates training vocabulary on test audio.
3. **Catastrophic Forgetting of Standard Bangla Vocabulary:** Aggressive updates on a few thousand regional words cause the CTC/BPE projection layer to drift away from common Bangla subwords not spoken in the 50-minute training subset, *increasing* WER on unseen speakers.

### 6.2 Speaker Leakage: How It Happens and Why It Invalidates Research
**Speaker leakage** occurs whenever utterance segments from the **same human voice** appear in both the training set and the validation/test set:

- **Common Beginner Mistake:** Segmenting 8 recordings into ~360 short clips (`S01_01.wav` … `S08_45.wav`) and running `train_test_split(all_clips, test_size=0.2, random_state=42)`. Every speaker (`S01`–`S08`) ends up with ~80% of their sentences in Train and ~20% in Test!
- **Hidden Interviewer Leakage (Specific to Our Dataset!):** Even if `S01` is placed in Train and `S08` is placed in Test, **if the same interviewer voice asks questions inside both `S01.wav` and `S08.wav`** and interviewer turns are left inside the dataset, the interviewer's voice and repeated prompt phrases (*"বিএলপি ... আপনাকে স্বাগতম"*) leak across splits!
- **Scientific Consequence:** Speaker leakage produces artificially low WERs (often 15–25 percentage points better than true unseen-speaker WER) that completely collapse in real-world deployment and lead to immediate desk/peer-review rejection at IEEE venues.

---

## 7. Recommended Speaker-Independent Evaluation Strategy

### 7.1 Structural Constraint of Our Current Metadata
Inspecting `dataset/metadata/metadata - Sheet1.csv` reveals **8 speakers across 7 regions**:

| Speaker ID | Region / Dialect | Actual WAV Duration | Broad Dialect Zone |
| :--- | :--- | :--- | :--- |
| `S01` | Kushtia | 8m 57.7s (537.72 s) | Southwestern / Central-Western Bangla |
| `S02` | Rangpur (Rangpuri) | 9m 48.0s (587.96 s) | Northern / Rangpuri |
| `S03` | Narayanganj | 8m 30.1s (510.12 s) | Central / Dhaka-Adjacent |
| `S04` | Narayanganj | 9m 49.1s (589.08 s) | Central / Dhaka-Adjacent |
| `S05` | Bhola | 8m 55.1s (535.12 s) | Southern Coastal / Barishal Zone |
| `S06` | Khulna | 7m 42.8s (462.76 s) | Southwestern Bangla |
| `S07` | Jhenaidah | 10m 57.6s (657.56 s) | Southwestern / Central-Western Bangla |
| `S08` | Chandpur | 5m 26.7s (326.68 s) | Southeastern / Meghna Basin |

> **Important Statistical Observation:** Because 6 out of 7 districts have **$N = 1$ speaker**, a single fixed 6-train / 1-val / 1-test split cannot test regional adaptation on the 6 singleton districts simultaneously—if `S02` (Rangpur) is in Test, zero Rangpuri speakers remain in Train! We must explicitly acknowledge speaker–region confounding ($N=1$ per district except Narayanganj) as a dataset limitation in the IEEE paper.

### 7.2 Two-Tier Speaker-Independent Evaluation Design

#### Tier 1 — Primary Pretrained Benchmarking (Zero-Shot Evaluation, Phases 4–7)
- **Evaluation Set:** **All 8 speakers (`S01`–`S08`, 100% of verified target-speaker utterances, ~70.1 minutes raw)** are evaluated as an untouched held-out test set across all three pretrained checkpoints.
- **Why This Is Scientifically Optimal First:** Zero parameters are trained on our corpus, so there is **zero speaker leakage**, **maximum statistical coverage across all 8 speakers and 7 districts**, and an exact apple-to-apples comparison of pretrained model robustness.
- **Metric Computation:** Compute both **Speaker-level WER & CER** (reporting mean, median, standard deviation, and min–max across `S01`–`S08`) and **Corpus-level WER & CER** via micro-aggregation:
  $$\text{Corpus WER} = \frac{\sum_{i=1}^{8} (S_i + D_i + I_i)}{\sum_{i=1}^{8} N_i}$$
  where $S_i, D_i, I_i$ are word substitutions, deletions, and insertions for speaker $i$, and $N_i$ is total reference words for speaker $i$.

#### Tier 2 — Low-Resource Fine-Tuning Evaluation (If Adaptation Experiments Are Conducted)
To evaluate fine-tuning without speaker leakage on $N=8$ speakers, we recommend **Leave-One-Speaker-Out Cross-Validation (LOSO-CV)** as the primary protocol, or a **Strict Speaker-Disjoint Fixed Split** if compute budget permits only one training run:

1. **Option A (Recommended Gold Standard for $N=8$): 8-Fold Nested Leave-One-Speaker-Out Cross-Validation (6 Train / 1 Val / 1 Test Speakers per Fold)**
   - In Fold $k \in \{1, \dots, 8\}$:
     - **Test Set (1 Speaker, ~12.5% data):** Speaker $S_k$ (completely unseen during training and hyperparameter selection).
     - **Validation Set (1 Speaker, ~12.5% data):** Speaker $S_{(k \bmod 8) + 1}$ (strictly unseen during gradient updates; used solely for early stopping).
     - **Training Set (6 Speakers, ~75% data, ~52 minutes):** The remaining 6 speakers.
   - **Why LOSO-CV Wins for IEEE Publication:** Every single speaker (`S01`–`S08`) receives out-of-sample test predictions from a model that **never heard their voice**, allowing us to compare **Pretrained Zero-Shot WER vs. Fine-Tuned Speaker-Independent WER** across all 8 speakers (including paired non-parametric Wilcoxon signed-rank comparison at the speaker/utterance level, while noting $N=8$ cluster sample size limits).
   - *Compute Feasibility:* With LoRA on `openai/whisper-small` (~52 minutes of training audio per fold), a single fold takes only ~8–15 minutes on a free Colab T4 GPU (~1.5–2 hours total for all 8 folds).

2. **Option B (Compute-Constrained Fallback): Fixed Speaker-Disjoint Split (5 Train / 1 Val / 2 Test Speakers)**
   - If running 8 folds is infeasible for heavier models:
     - **Train (5 Speakers, ~44.6 min):** `S01` (Kushtia), `S02` (Rangpur), `S03` (Narayanganj-1), `S05` (Bhola), `S06` (Khulna).
     - **Validation (1 Speaker, ~11.0 min):** `S07` (Jhenaidah — shares Southwestern continuum traits with `S01`/`S06` for meaningful early-stopping validation without leaking test speakers).
     - **Test (2 Speakers, ~15.3 min):** `S04` (Narayanganj-2 — tests **seen-dialect, unseen-speaker** generalization against `S03`) and `S08` (Chandpur — tests **unseen-dialect, unseen-speaker** generalization).
   - **Mandatory Rule:** In both Option A and Option B, **all interviewer segments must be excluded** before splitting so that a recurring interviewer voice never crosses Train/Val/Test boundaries.

---

## 8. Concrete Model Recommendation for Our Project

1. **Retain All Three Checkpoints for Zero-Shot Benchmarking (Track 1):**
   Comparing `openai/whisper-small` (multilingual Seq2Seq BPE), `bengaliAI/BanglaConformer` (native 1,178-hr Bangla Conformer-CTC subword), and `arijitx/wav2vec2-large-xlsr-bengali` (multilingual self-supervised Wav2Vec 2.0 character-CTC) provides an **ideal architectural triad** for an IEEE benchmarking paper—contrasting **Seq2Seq vs. CTC**, **multilingual weak/self-supervision vs. large-scale native Bangla supervision**, and **byte-BPE vs. WordPiece vs. character vocabularies**.
2. **Execution Environment Strategy:**
   - Run dataset validation, exploratory audio analysis, normalization, and evaluation locally in Python, while executing **ASR inference and any PEFT fine-tuning on a Linux GPU notebook (Google Colab T4 / Kaggle GPU)** so that `bengaliAI/BanglaConformer` (`nemo_toolkit==1.19.0`) and `wav2vec2-large-xlsr-bengali` run cleanly without Windows build conflicts or CPU bottlenecks.
3. **If Conducting Low-Resource Fine-Tuning (Track 2):**
   - Prioritize **`openai/whisper-small` with LoRA (`peft`)** and **`arijitx/wav2vec2-large-xlsr-bengali` (frozen CNN + frozen lower Transformer layers)** under **8-fold Leave-One-Speaker-Out Cross-Validation**, as Hugging Face `transformers` + `peft` offers deterministic reproducibility and low VRAM usage on 5–15 s aligned target-speaker utterances.

---

## 9. Verified References

[1] A. Radford, J. W. Kim, T. Xu, G. Brockman, C. McLeavey, and I. Sutskever, "Robust Speech Recognition via Large-Scale Weak Supervision," in *Proc. 40th International Conference on Machine Learning (ICML)*, PMLR, vol. 202, 2023, pp. 28492–28518. (arXiv:2212.04356, Dec. 2022). Available: https://arxiv.org/abs/2212.04356

[2] OpenAI, "Whisper Small Model Card (`openai/whisper-small`) and Configuration (`config.json`)," Hugging Face Model Hub. Available: https://huggingface.co/openai/whisper-small

[3] Bengali.AI, "BanglaConformer Model Card (`bengaliAI/BanglaConformer`)," Hugging Face Model Hub, 2023. Available: https://huggingface.co/bengaliAI/BanglaConformer

[4] F. R. Rakib, S. S. Dip, S. Alam, N. Tasnim, M. I. H. Shihab, M. N. Ansary, S. M. Hossen, M. H. Meghla, M. Mamun, F. Sadeque, S. S. Chowdhury, T. Reasat, A. Sushmit, and A. I. Humayun, "OOD-Speech: A Large Bengali Speech Recognition Dataset for Out-of-Distribution Benchmarking," *arXiv preprint arXiv:2305.09688*, May 2023. Available: https://arxiv.org/abs/2305.09688

[5] A. Mukherjee (`arijitx`), "Wav2Vec2-Large-XLSR-Bengali Model Card (`arijitx/wav2vec2-large-xlsr-bengali`) and Configuration (`config.json`)," Hugging Face Model Hub. Available: https://huggingface.co/arijitx/wav2vec2-large-xlsr-bengali

[6] A. Conneau, A. Baevski, R. Collobert, A. Mohamed, and M. Auli, "Unsupervised Cross-Lingual Representation Learning for Speech Recognition," in *Proc. Interspeech 2021*, 2021, pp. 2426–2430. (arXiv:2006.13979, 2020; Base checkpoint: https://huggingface.co/facebook/wav2vec2-large-xlsr-53).

[7] O. Kjartansson, S. Sarin, K. Pipatsrisawat, M. Jansche, and L. Ha, "Crowd-Sourced Speech Corpora for Javanese, Sundanese, Sinhala, Nepali, and Bangladeshi Bengali," in *Proc. 6th International Workshop on Spoken Language Technologies for Under-Resourced Languages (SLTU)*, Gurugram, India, Aug. 2018, pp. 52–55. (OpenSLR SLR53: https://www.openslr.org/53/).

[8] A. Bhattacharjee, T. Hasan, W. U. Ahmad, K. Samin, M. S. Islam, A. Iqbal, M. S. Rahman, and R. Shahriyar, "BanglaBERT: Language Model Pretraining and Benchmarks for Low-Resource Language Understanding Evaluation in Bangla," in *Findings of the Association for Computational Linguistics: NAACL 2022*, Seattle, USA, Jul. 2022, pp. 1318–1327. (Checkpoint: https://huggingface.co/csebuetnlp/banglabert_large).

[9] E. J. Hu, Y. Shen, P. Wallis, Z. Allen-Zhu, Y. Li, S. Wang, L. Wang, and W. Chen, "LoRA: Low-Rank Adaptation of Large Language Models," in *Proc. International Conference on Learning Representations (ICLR)*, 2022. Available: https://arxiv.org/abs/2106.09685

[10] S. Mangrulkar, S. Gugger, L. Debut, Y. Belkada, S. Paul, and B. Bossan, "PEFT: State-of-the-art Parameter-Efficient Fine-Tuning methods," Hugging Face GitHub Repository, 2022. Available: https://github.com/huggingface/peft

[11] A. Gulati, J. Qin, C.-C. Chiu, N. Parmar, Y. Zhang, J. Yu, W. Han, S. Wang, Z. Zhang, Y. Wu, and R. Pang, "Conformer: Convolution-augmented Transformer for Speech Recognition," in *Proc. Interspeech 2020*, 2020, pp. 5036–5040. Available: https://arxiv.org/abs/2005.08100

[12] A. Graves, S. Fernández, F. Gomez, and J. Schmidhuber, "Connectionist Temporal Classification: Labelling Unsegmented Sequence Data with Recurrent Neural Networks," in *Proc. 23rd International Conference on Machine Learning (ICML)*, 2006, pp. 369–376.

[13] A. Baevski, Y. Zhou, A. Mohamed, and M. Auli, "wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 33, 2020, pp. 12449–12460.

[14] L. Kürzinger, D. Winkelbauer, L. Li, T. Watzel, and G. Rigoll, "CTC-Segmentation of Large Corpora for German End-to-End Speech Recognition," in *Speech and Computer (SPECOM 2020)*, Lecture Notes in Computer Science, vol. 12335, Springer, 2020, pp. 267–278. Available: https://arxiv.org/abs/2007.09127

[15] V. Pratap, A. Tjandra, B. Shi, P. Tomasello, A. Babu, S. Kundu, A. Elkahky, Z. Ni, A. Vyas, M. Fazel-Zarandi, A. Baevski, Y. Adi, X. Zhang, W.-N. Hsu, A. Conneau, and M. Auli, "Scaling Speech Technology to 1,000+ Languages," *Journal of Machine Learning Research (JMLR)*, vol. 25, no. 97, pp. 1–52, 2024. (TorchAudio Forced Alignment Tutorial: https://pytorch.org/audio/stable/tutorials/forced_alignment_for_multilingual_data_tutorial.html).

[16] V. Panayotov, G. Chen, D. Povey, and S. Khudanpur, "LibriSpeech: An ASR Corpus Based on Public Domain Audio Books," in *Proc. IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)*, 2015, pp. 5206–5210.

[17] D. S. Park, W. Chan, Y. Zhang, C.-C. Chiu, B. Zoph, E. D. Cubuk, and Q. V. Le, "SpecAugment: A Simple Data Augmentation Method for Automatic Speech Recognition," in *Proc. Interspeech 2019*, 2019, pp. 2613–2617.
