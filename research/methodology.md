# Phase 3 — Pre-Registered Experimental & Evaluation Methodology

**Project:** Evaluating Automatic Speech Recognition Models for Regional Bangla Speech  
**Status:** Locked Prior to ASR Model Inference (Preventing Post-Hoc Metric Manipulation)  

---

## 1. End-to-End Experimental Pipeline Overview

```text
Raw Recordings (48 kHz, 2-ch Stereo PCM-16; S01–S08; 70.12 min)
        │  [src/validate_dataset.py] -> Phase 1 Integrity & Pairing Audit
        ▼
Working Audio (16 kHz, 1-ch Mono PCM-16; exact 3:1 polyphase FIR anti-aliasing)
        │  [src/exploratory_audio_analysis.py] -> Phase 2 Acoustic & Pause EDA
        ▼
Deterministic Pause-Aligned Chunks (~10–20 s windows cut at >=350 ms silence midpoints)
        │  [src/pause_chunker.py] -> results/metrics/inference_chunks_manifest.csv
        ▼
Reproducible Multi-Model ASR Inference (Identical Audio Chunks Fed to All 3 Models)
        ├── openai/whisper-small               (Seq2Seq Byte-BPE, lang='bn', task='transcribe')
        ├── bengaliAI/BanglaConformer          (NeMo Conformer-CTC, BanglaBERT 32k WordPiece)
        └── arijitx/wav2vec2-large-xlsr-bengali (Wav2Vec2-Large-XLSR-53, 111-char CTC)
        │  [src/run_asr_inference.py] -> results/predictions/<model>/S01.txt ... S08.txt
        ▼
Pre-Registered Bangla Text Normalization + Exact Levenshtein WER & CER Computation
        │  [src/evaluation.py] -> Corpus micro-WER/CER + Speaker WER/CER
        ▼
Linguistic Error Taxonomy & Statistical / Visual Synthesis -> IEEE Conference Paper
```

---

## 2. Deterministic Pause-Guided Long-Audio Chunking Protocol

### Why Deterministic Pause-Guided Chunking Is Required
Our recordings last between `326.68 s` (`5m 26.7s`) and `657.56 s` (`10m 57.6s`). Feeding an unsegmented 10-minute waveform directly into `Wav2Vec2-Large` or `BanglaConformer` causes quadratic self-attention $O(T^2)$ Out-Of-Memory failures, while feeding 30-second dense Bengali audio into `Whisper-Small` risks exceeding its hard **`max_target_positions = 448` byte-level BPE token ceiling** due to high Bengali token fertility. Conversely, naive fixed-interval slicing (e.g., cutting strictly at `15.00 s`, `30.00 s`) cuts words mid-syllable and introduces artificial boundary errors.

### Algorithm (`src/pause_chunker.py`)
1. Detect natural pauses ($\ge 350\text{ ms}$) using our Phase 2 energy-adaptive Voice Activity Detector (`25 ms` frame, `10 ms` hop).
2. Accumulate consecutive speech bursts until adding the next burst would exceed the **target chunk ceiling of `18.0 s`** (hard cap `22.0 s`).
3. Place chunk cut boundaries strictly at the **midpoint of the inter-utterance silence gap**, guaranteeing smooth natural room-tone padding on both edges of every word.
4. **Monologue Safeguard (for `S08`/`S07` continuous stretches >20 s):** If a single rapid speech burst exceeds `20.0 s` without a `350 ms` pause, search `[10.0 s, 20.0 s]` for the **minimum short-term RMS energy valley** (`120 ms` sliding breath window) and place the split at that local acoustic minimum.
5. **Strict Partition Invariant:** Every recording $[0, T_{\text{total}}]$ is partitioned into contiguous, non-overlapping intervals $\{[t_0, t_1), [t_1, t_2), \dots, [t_{K-1}, t_K]\}$ with $t_0 = 0$ and $t_K = T_{\text{total}}$ ($\sum_k \Delta t_k = T_{\text{total}}$), ensuring **100% of the recording is transcribed exactly once** by every model with zero dropped or duplicated audio.

---

## 3. ASR Inference Configuration Standards

To guarantee fair, zero-shot out-of-the-box evaluation across all three pretrained checkpoints:
- **Consistent Input:** Every model receives the exact same ordered list of 16 kHz mono chunks defined in `results/metrics/inference_chunks_manifest.csv`.
- **Model-Specific Decoding Settings:**
  1. **`openai/whisper-small`:** Loaded via `WhisperProcessor` and `WhisperForConditionalGeneration`. Forced decoder prompt IDs set explicitly to `language="bn"` and `task="transcribe"` (preventing accidental English translation or Devanagari script drift). Greedy decoding (`num_beams=1`, `do_sample=False`, `temperature=0.0`) for deterministic baseline comparability, with `no_repeat_ngram_size=4` fallback only if degenerate autoregressive token looping hits `max_new_tokens=440`.
  2. **`bengaliAI/BanglaConformer`:** Loaded via `nemo.collections.asr.models.EncDecCTCModelBPE.from_pretrained("bengaliAI/BanglaConformer")` in evaluation mode (`model.eval()`), using standard greedy CTC subword decoding (no external rescoring language model, matching `arijitx` and `Whisper` standalone evaluation).
  3. **`arijitx/wav2vec2-large-xlsr-bengali`:** Loaded via `Wav2Vec2Processor` and `Wav2Vec2ForCTC.from_pretrained(...)` in evaluation mode (`model.eval()`), using standard `argmax` greedy CTC decoding with `[PAD]` token collapsing.
- **Speaker-Level Reconstruction:** Chunk transcriptions $\{h_{i,1}, \dots, h_{i,K_i}\}$ for speaker $i$ are stripped of leading/trailing whitespace and joined with a single space (`" "`) to form the complete speaker prediction `results/predictions/<model>/S0i.txt`, while preserving timestamped chunk outputs in `chunks_S0i.jsonl` for granular error analysis.

---

## 4. Pre-Registered Bangla Text Normalization Rules

A read-only Unicode audit of `dataset/transcripts/S01.txt`–`S08.txt` revealed **929 decomposed nukta sequences** (`ড/ঢ/য` + `U+09BC`) and **0 precomposed nukta codepoints** (`U+09DC/U+09DD/U+09DF`), along with punctuation (`।`, `,`, `?`, `-`) and 1 Zero-Width Joiner (`U+200D`). Crucially, Python's `unicodedata.normalize("NFC", ...)` alone **does not** unify `U+09A1 U+09BC` (`ড়`) with `U+09DC` (`ড়`) due to Unicode Canonical Composition Exclusions!

To prevent visually identical Unicode encodings or unpredicted punctuation from inflating error rates—while **strictly preserving all regional dialect words and phonetic spellings**—both reference and hypothesis texts undergo the exact same 6-step deterministic normalization pipeline prior to WER/CER scoring:

1. **Two-Pass Unicode Canonicalization (`NFD` $\rightarrow$ `NFC`):**  
   Apply `unicodedata.normalize("NFC", unicodedata.normalize("NFD", text))`.  
   - *Effect:* Decomposes precomposed `ড়` (`U+09DC`), `ঢ়` (`U+09DD`), and `য়` (`U+09DF`) into canonical base + nukta (`U+09A1/A2/AF + U+09BC`), while recomposing split two-part Bengali vowel signs (`ে` + `া` $\rightarrow$ `ো` `U+09CB`; `ে` + `ৗ` $\rightarrow$ `ৌ` `U+09CC`).
2. **Zero-Width Format Character Removal:**  
   Remove Zero-Width Joiner (`U+200D`), Zero-Width Non-Joiner (`U+200C`), and Byte-Order Mark (`U+FEFF`), which vary arbitrarily across keyboard IMEs without changing spoken words.
3. **Assamese/Variant Ra & Khanda-Ta Hygiene (Standard Bangla Script Equivalence):**  
   Map Assamese `ৰ` (`U+09F0`) $\rightarrow$ Bengali `র` (`U+09B0`) and `ৱ` (`U+09F1`) $\rightarrow$ `ব` (`U+09AC`) if emitted by multilingual tokenizers (e.g., Whisper). Preserve Bengali `ৎ` (`U+09CE`) and `ং` (`U+0982`) as distinct characters.
4. **Punctuation Stripping:**  
   Replace all punctuation symbols—including Bengali *dari* `।` (`U+0964`), double *dari* `॥` (`U+0965`), ASCII/Unicode commas, periods, question marks, exclamation marks, hyphens, dashes, quotes, and brackets—with spaces. *(Rationale: CTC models `Wav2Vec2-XLSR` and `BanglaConformer` do not emit punctuation marks, and human interview transcripts are minimally punctuated).*
5. **Numeral & Script Consistency:**  
   Convert any ASCII digits (`0`–`9`) to Bengali digits (`০`–`৯`, `U+09E6`–`U+09EF`) and lowercase any Latin characters if emitted by Whisper. *(Note: Human reference transcripts contain 100% Bengali script/digits; we also report whether digit-to-word discrepancies occur in error analysis without hand-tuning rules to favor any model).*
6. **Whitespace Normalization:**  
   Collapse all consecutive spaces, tabs, and newlines into a single ASCII space `" "` and strip leading/trailing spaces.

> **Strict Scientific Non-Manipulation Rule:** We **do NOT** stem words, **do NOT** map regional spellings (e.g., *কদু*, *হেরা*, *হারলেই*, *আইতাছি*) to Standard Bangla, and **do NOT** "fix" orthographic variations in human transcripts or model outputs to artificially lower WER.

---

## 5. Evaluation Metrics Specification

Let $R_i$ and $H_i$ denote the normalized reference and hypothesis strings for speaker $i \in \{\text{S01}, \dots, \text{S08}\}$.

### 5.1 Word Error Rate (WER)
Tokenizing $R_i$ and $H_i$ on single spaces yields word sequences of length $N_i^w$ and $M_i^w$. Using minimum Levenshtein edit distance (`jiwer.process_words`), let $S_i^w, D_i^w, I_i^w$ denote word-level substitutions, deletions, and insertions:

$$\text{WER}_i = \frac{S_i^w + D_i^w + I_i^w}{N_i^w}$$

The **Corpus-Level WER** is computed strictly via **micro-aggregation** over all speakers (summing total edit operations before dividing by total reference words—**never** an unweighted mean of $\text{WER}_i$):

$$\text{WER}_{\text{corpus}} = \frac{\sum_{i=1}^{8} \left(S_i^w + D_i^w + I_i^w\right)}{\sum_{i=1}^{8} N_i^w}$$

### 5.2 Character Error Rate (CER)
Treating normalized strings $R_i$ and $H_i$ (including inter-word single spaces so word-boundary merges/splits are properly penalized) as sequences of Unicode codepoints of length $N_i^c$ and $M_i^c$ (`jiwer.process_characters`), let $S_i^c, D_i^c, I_i^c$ denote character substitutions, deletions, and insertions:

$$\text{CER}_i = \frac{S_i^c + D_i^c + I_i^c}{N_i^c}, \qquad \text{CER}_{\text{corpus}} = \frac{\sum_{i=1}^{8} \left(S_i^c + D_i^c + I_i^c\right)}{\sum_{i=1}^{8} N_i^c}$$

Both micro-aggregated Corpus WER/CER and speaker-level summary statistics (Mean $\pm$ SD, Median, IQR, Min, Max across `S01`–`S08`) will be reported.
