# Phase 3 — Literature Review: Automatic Speech Recognition for Standard and Regional Bangla

**Project:** Evaluating Automatic Speech Recognition Models for Regional Bangla Speech  
**Purpose:** Synthesize verified peer-reviewed literature to position our benchmarking study and inform the *Related Work* section of our IEEE conference manuscript.  

---

## 1. Evolution of Modern End-to-End ASR Architectures

Modern Automatic Speech Recognition has transitioned from hybrid Hidden Markov Model–Deep Neural Network (HMM–DNN) pipelines requiring pronunciation lexicons toward end-to-end neural architectures trained directly on audio–text pairs. Three architectural paradigms dominate contemporary low- and medium-resource speech recognition:

1. **Self-Supervised Waveform Encoders with CTC (`wav2vec 2.0` / `XLSR` / `MMS`):**  
   Baevski et al. [1] introduced `wav2vec 2.0`, learning contextualized speech representations directly from raw 16 kHz waveforms via masked contrastive pretraining before fine-tuning with Connectionist Temporal Classification (CTC) loss [2]. Conneau et al. [3] extended this paradigm cross-lingually in `XLSR-53` across 56,000 hours in 53 languages, demonstrating that shared multilingual latent codebooks transfer phonetic representations effectively to under-resourced languages. Pratap et al. [4] subsequently scaled self-supervised `wav2vec 2.0` pretraining to over 1,100 languages in Meta's Massively Multilingual Speech (`MMS`) project, while Javed et al. [5] developed `IndicWav2Vec` across 17,000 hours covering 40 Indian subcontinent languages (including Bengali), showing strong cross-lingual phoneme sharing among Indic scripts.

2. **Convolution-Augmented Transformers (`Conformer-CTC`):**  
   While pure Transformers excel at modeling global acoustic dependencies, they are less parameter-efficient at capturing fine-grained local spectral transitions. Gulati et al. [6] proposed the **Conformer** architecture, combining macaron-style feed-forward modules, multi-head self-attention, and depthwise separable convolutions. Coupled with subword Byte-Pair Encoding (BPE) or WordPiece CTC heads, Conformer-CTC models achieve fast non-autoregressive inference and competitive accuracy when sufficient language-specific labeled speech (>500 hours) is available.

3. **Large-Scale Weakly Supervised Sequence-to-Sequence Transformers (`Whisper`):**  
   Radford et al. [7] trained OpenAI's **Whisper** encoder–decoder Transformer family on 680,000 hours of weakly supervised multilingual web audio. Unlike greedy CTC models—which assume conditional independence across output frames given encoder states [2]—Whisper's autoregressive decoder acts simultaneously as an acoustic-conditioned subword language model capable of punctuation restoration and multilingual transcription. However, Radford et al. [7] documented severe performance disparities for underrepresented languages: Bengali (`bn`) received only ~1.3 hours of native Bengali-to-Bengali transcription data (alongside ~1,988 hours of Bengali-to-English speech translation data), resulting in poor out-of-the-box zero-shot Bengali Word Error Rates (WER) compared to high-resource European languages.

---

## 2. Standard and Out-of-Distribution Bangla Speech Corpora

Historically, open-source Bangla ASR progressed slowly due to the scarcity of large public speech corpora:

- **Google / OpenSLR Bangladeshi Bengali (`SLR53`):** Kjartansson et al. [8] released one of the foundational open crowdsourced Bangladeshi Bengali corpora (~196,000 short read utterances recorded on mobile devices in quiet settings). Multiple open-source Hugging Face checkpoints—including `arijitx/wav2vec2-large-xlsr-bengali` [9], trained on a 40,000-utterance subset of `SLR53` (reporting 32.45% greedy CTC WER)—derive directly from this corpus.
- **`SUBAK.KO` Corpus:** Kibria et al. [10] developed `SUBAK.KO` (published in *Speech Communication*, 2022), explicitly highlighting acoustic and pronunciation variability between Standard Colloquial Bangla (SCB) and regional Bangladeshi accented speech within Large Vocabulary Continuous Speech Recognition (LVCSR).
- **`OOD-Speech` and `BanglaConformer`:** Rakib et al. [11] introduced `OOD-Speech`, comprising **1,177.94 hours** of crowdsourced native Bengali training speech across 22,645 speakers alongside a **23.03-hour Out-of-Distribution (OOD) benchmark** spanning 17 real-world domains (TV dramas, talk shows, online classes, sermons, and audiobooks). Using NVIDIA NeMo and the 32,000-token WordPiece vocabulary from `BanglaBERT-Large` [12], Rakib et al. trained `bengaliAI/BanglaConformer` (~121M parameters) [11], [13]. Crucially, while `BanglaConformer` achieved **22.4% WER** on in-distribution validation data, its error rate surged to **69.25% WER (42.13% CER)** on the 17-domain OOD test split [11], [13]—proving that models trained on >1,100 hours of clean read Bangla still degrade sharply under spontaneous domain and acoustic shifts.

---

## 3. Recent Research on Regional & Dialectal Bangla ASR (2024–2025)

Bangla exhibits rich geographical dialect variation across Bangladesh—spanning Northern (*Rangpuri/Rajbanshi*), Southwestern/Central-Western (*Kushtia, Jhenaidah, Khulna*), Central (*Dhaka–Narayanganj*), Southern Coastal (*Barishal/Bhola*), Southeastern (*Noakhali/Chandpur/Chattogram*), and Northeastern (*Sylheti*) varieties. Regional varieties diverge from Standard Colloquial Bangla across three simultaneous axes:
1. **Phonological shifts** (e.g., `/p/` $\rightarrow$ `/h/` or `/f/` spirantization/lenition, deaspiration, epenthesis, and vowel raising),
2. **Inflectional morphology** (e.g., regional verb endings such as *আইতাছি*, *করতাছে*, *খাইছিস*, *কইছিল*, and genitive/dative clitics like *সিনিয়রের গো লগে*), and
3. **Region-specific lexicon** (e.g., *কদু* vs. *লাউ*, *কোনে* vs. *কোথায়*, *লাইছিস* vs. *গোসল করছিস*, *পোলাপাইন*).

Very recent peer-reviewed studies have begun quantifying this dialect gap:
- **Foundation Model Generalization on `Ben-10` (*Dipto et al., IJCNLP-AACL 2025* [14]):** Investigated whether modern ASR foundation models generalize adequately to regional Bangladeshi dialects using the 78-hour `Ben-10` multi-dialect corpus, demonstrating persistent degradation when models pretrained on Standard Bangla encounter strong regional phonology and non-standard morphology.
- **Dialect-Aware Real-Time Assistance (`BanglaTalk` / `BRDialect`, *Hasan & Dipta, BLP Workshop @ ACL 2025* [15]):** Fine-tuned `IndicWav2Vec` across ten regional dialects (`Ben-10` and `RegSpeech12`) to support real-time regional Bangla transcription, noting the heavy computational and data demands of covering diverse dialect zones.
- **Multi-Variety Error Profiling (*Hassan et al., 2025* [16]; *Samin et al., 2024* [17]):** Analyzed substitution, deletion, and insertion patterns across regional varieties (`RegSpeech12` and Noakhali-focused Whisper pipelines), observing that word-level error rates (WER) frequently exaggerate failure on morphologically inflected dialect words where character-level recognition (CER) captures partial phonetic matches.

---

## 4. Identified Research Gap & Positioning of Our Study

Based on the reviewed literature, three clear empirical gaps motivate our investigation:

1. **Spontaneous Multi-Turn Conversational Regional Speech vs. Short Prompted Clips:** Much of the existing Bangla ASR ecosystem evaluates short, isolated utterances (`SLR53`), whereas real-world field interviews contain **long-form spontaneous monologues (`5–11 minutes`)**, conversational fillers, hesitations, variable room acoustics (`15.6 dB` to noise-gated silence), and natural **Bangla–English code-switching** spoken in regional accents.
2. **Cross-Paradigm Comparison Under Identical Regional Input:** Prior works frequently focus on adapting a single model family (e.g., only Whisper [17] or only Wav2Vec2 [15]). A controlled, head-to-head zero-shot comparison contrasting **Multilingual Seq2Seq Byte-BPE (`openai/whisper-small`)**, **Large-Scale Native Bangla Conformer WordPiece-CTC (`bengaliAI/BanglaConformer`)**, and **Multilingual Self-Supervised Character-CTC (`arijitx/wav2vec2-large-xlsr-bengali`)** directly tests how supervision source and output tokenization granularity (byte-BPE vs. 32k WordPiece vs. 111 characters) respond to regional dialect words and code-switching.
3. **Fine-Grained Qualitative Linguistic Error Attribution:** Beyond reporting aggregate WER/CER numbers, systematically categorizing **why** models fail on authentic spontaneous regional Bangla—separating regional lexicon errors, phonological lenition/inflection shifts, transliterated English loanwords, proper nouns, and conversational disfluencies—provides actionable diagnostic guidance for low-resource dialectal ASR engineering.

---

## 5. Verified References (IEEE Format)

[1] A. Baevski, Y. Zhou, A. Mohamed, and M. Auli, "wav2vec 2.0: A framework for self-supervised learning of speech representations," in *Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 33, 2020, pp. 12449–12460.

[2] A. Graves, S. Fernández, F. Gomez, and J. Schmidhuber, "Connectionist temporal classification: Labelling unsegmented sequence data with recurrent neural networks," in *Proc. 23rd Int. Conf. Mach. Learn. (ICML)*, 2006, pp. 369–376.

[3] A. Conneau, A. Baevski, R. Collobert, A. Mohamed, and M. Auli, "Unsupervised cross-lingual representation learning for speech recognition," in *Proc. Interspeech*, 2021, pp. 2426–2430.

[4] V. Pratap *et al.*, "Scaling speech technology to 1,000+ languages," *J. Mach. Learn. Res. (JMLR)*, vol. 25, no. 97, pp. 1–52, 2024.

[5] T. Javed *et al.*, "Towards building ASR systems for the next billion users," in *Proc. AAAI Conf. Artif. Intell. (AAAI)*, vol. 36, no. 10, 2022, pp. 10813–10821.

[6] A. Gulati *et al.*, "Conformer: Convolution-augmented Transformer for speech recognition," in *Proc. Interspeech*, 2020, pp. 5036–5040.

[7] A. Radford, J. W. Kim, T. Xu, G. Brockman, C. McLeavey, and I. Sutskever, "Robust speech recognition via large-scale weak supervision," in *Proc. 40th Int. Conf. Mach. Learn. (ICML)*, PMLR, vol. 202, 2023, pp. 28492–28518.

[8] O. Kjartansson, S. Sarin, K. Pipatsrisawat, M. Jansche, and L. Ha, "Crowd-sourced speech corpora for Javanese, Sundanese, Sinhala, Nepali, and Bangladeshi Bengali," in *Proc. 6th Int. Workshop Spoken Lang. Technol. Under-Resourced Lang. (SLTU)*, Gurugram, India, 2018, pp. 52–55.

[9] A. Mukherjee, "`arijitx/wav2vec2-large-xlsr-bengali` model card," Hugging Face Model Hub. [Online]. Available: https://huggingface.co/arijitx/wav2vec2-large-xlsr-bengali

[10] S. Kibria, A. M. Samin, M. H. Kobir, M. S. Rahman, M. R. Selim, and M. Z. Iqbal, "Bangladeshi Bengali speech corpus for automatic speech recognition research," *Speech Commun.*, vol. 136, pp. 84–97, Jan. 2022.

[11] F. R. Rakib *et al.*, "OOD-Speech: A large Bengali speech recognition dataset for out-of-distribution benchmarking," *arXiv preprint arXiv:2305.09688*, May 2023.

[12] A. Bhattacharjee *et al.*, "BanglaBERT: Language model pretraining and benchmarks for low-resource language understanding evaluation in Bangla," in *Findings Assoc. Comput. Linguist.: NAACL 2022*, Seattle, WA, USA, 2022, pp. 1318–1327.

[13] Bengali.AI, "`bengaliAI/BanglaConformer` model card," Hugging Face Model Hub, 2023. [Online]. Available: https://huggingface.co/bengaliAI/BanglaConformer

[14] T. T. Dipto *et al.*, "Are ASR foundation models generalized enough to capture features of regional dialects for low-resource languages?" in *Proc. 14th Int. Joint Conf. Natural Lang. Process. & 4th Conf. Asia-Pacific Chapter Assoc. Comput. Linguist. (IJCNLP-AACL)*, Dec. 2025, pp. 178–188. (arXiv:2510.23252).

[15] J. Hasan and S. R. Dipta, "BanglaTalk: Towards real-time speech assistance for Bengali regional dialects," in *Proc. 2nd Workshop Bangla Lang. Process. (BLP)*, ACL Anthology, Dec. 2025. (arXiv:2510.06188).

[16] M. R. Hassan *et al.*, "Beyond standard Bengali: A dialect-aware evaluation of automatic speech recognition across regional linguistic varieties," *Front. Artif. Intell.*, 2025.

[17] M. N. S. Samin *et al.*, "BanglaDialecto: An end-to-end AI-powered regional speech standardization," *arXiv preprint*, 2024.
