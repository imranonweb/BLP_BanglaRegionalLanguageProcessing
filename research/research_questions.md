# Phase 3 — Research Questions and Scope Boundaries

**Project:** Evaluating Automatic Speech Recognition Models for Regional Bangla Speech  
**Working Title:** *Evaluating Pretrained Automatic Speech Recognition Models on Spontaneous Regional Bangla Speech*  

---

## 1. Primary Research Questions

Grounded in our validated 8-speaker (`70.12`-minute, `8,093`-word) spontaneous interview corpus spanning 7 Bangladeshi districts (Kushtia, Rangpur, Narayanganj, Bhola, Khulna, Jhenaidah, and Chandpur) and our three selected pretrained architectures (`openai/whisper-small`, `bengaliAI/BanglaConformer`, and `arijitx/wav2vec2-large-xlsr-bengali`), this study investigates four empirical research questions:

### RQ1: Baseline Regional Recognition Accuracy
> **How accurately do existing pretrained ASR models recognize spontaneous conversational regional Bangla speech out-of-the-box?**
- **Operational Metrics:** Micro-aggregated Corpus-level Word Error Rate ($\text{WER}_{\text{corpus}}$) and Character Error Rate ($\text{CER}_{\text{corpus}}$), decomposed into substitution ($S$), deletion ($D$), and insertion ($I$) rates across the complete `8,093`-word corpus.
- **Why Both WER and CER Matter:** Because Bangla is morphologically rich and regional dialects alter verb suffixes or single phonemes (e.g., *পারলেই* $\rightarrow$ *হারলেই*), a single character substitution penalizes WER by 100% on that word while CER captures partial phonetic recognition fidelity.

### RQ2: Cross-Architecture Comparative Performance
> **Which evaluated ASR paradigm—multilingual Seq2Seq byte-BPE (`openai/whisper-small`), large-scale native Bangla Conformer WordPiece-CTC (`bengaliAI/BanglaConformer`), or multilingual self-supervised Wav2Vec 2.0 character-CTC (`arijitx/wav2vec2-large-xlsr-bengali`)—performs best on regional Bangla interviews, and what trade-offs emerge between accuracy and inference efficiency?**
- **Operational Metrics:** Pairwise model comparison across Corpus WER, Corpus CER, speaker-level win counts, error-type profiles (hallucination insertions vs. phonetic substitutions vs. deletions), and computational Real-Time Factor ($\text{RTF} = T_{\text{inference}} / T_{\text{audio}}$).

### RQ3: Speaker-Level and Dialectal Variability
> **How does ASR performance vary across individual speakers (`S01`–`S08`), speaking rates, acoustic conditions (SNR / noise gating), and the represented regional backgrounds?**
- **Operational Metrics:** Speaker-wise WER and CER distributions (mean, median, SD, min–max across `S01`–`S08`), consistency between the two Narayanganj speakers (`S03` vs. `S04`), and exploratory correlation checks against acoustic covariates measured in Phase 2 (`estimated_snr_db`, `overall_wpm`, `active_speech_wpm`, `speech_ratio_pct`).

### RQ4: Linguistic and Conversational Error Drivers
> **What specific regional speech and spontaneous-discourse characteristics—such as dialectal lexicon, phonological shifts, regional verb inflections, Bangla–English code-switching, proper nouns, and conversational disfluencies—contribute most heavily to recognition errors across different tokenization strategies?**
- **Operational Analysis:** Systematic qualitative and quantitative error taxonomy constructed from aligned reference–hypothesis diffs across representative speaker utterances, contrasting how subword (`BanglaBERT` WordPiece), byte-BPE (`Whisper`), and character-level (`Wav2Vec2`) decoders handle out-of-vocabulary dialect words and transliterated English loanwords.

---

## 2. Scientific Scope & Explicit Methodological Boundaries

To maintain strict scientific honesty in our analysis and IEEE manuscript:

1. **Exploratory Sample Size ($N = 8$ Speakers, `70.12` Minutes):**  
   While `8,093` words across `~70` minutes provide substantial utterance-level observations (`>300` chunks) for model benchmarking and linguistic error analysis, **$N = 8$ speakers** is an exploratory speaker sample.
2. **Speaker–Region Confounding on Singleton Districts:**  
   Six of the seven represented districts (Kushtia, Rangpur, Bhola, Khulna, Jhenaidah, Chandpur) have **$N = 1$ speaker**, while Narayanganj has **$N = 2$ speakers** (`S03`, `S04`). Therefore, differences observed on `S01` or `S08` reflect **combined speaker, recording-environment, and regional-dialect variation** and must **never** be overstated as population-wide rankings of entire districts.
3. **Two-Voice Interview Format:**  
   All 8 recordings are natural interviews containing both interviewer prompts (predominantly Standard Colloquial Bangla) and regional participant narratives, mirroring realistic field-interview collection protocols. Both full-recording evaluation (matching the complete ground-truth `.txt` transcripts) and targeted qualitative inspection of regional participant turns vs. interviewer prompts will be clearly documented.
