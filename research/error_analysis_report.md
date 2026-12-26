# Phase 6 — Qualitative & Linguistic Error Analysis Report

**Project:** Evaluating Automatic Speech Recognition Models for Regional Bangla Speech  
**Input Evidence:** `results/metrics/error_edit_distance_profile.csv`, `results/metrics/insertion_burst_diagnostics.csv`, `results/metrics/speaker_acoustic_error_table.csv`, and local-only aligned word-level diffs across `S01`–`S08` (`8,093` normalized reference words).  
**Privacy Standard:** All qualitative illustrations below are strictly de-identified short linguistic word/phrase pairs (`1–5` words) with zero participant personal identifiers or private biographical content.

---

## 1. Executive Synthesis: Observed Evidence vs. Interpretation

Raw Word Error Rate (`58.92%` for `tugstugi_whisper_medium`, `64.28%` for `tugstugi_regional_whisper_medium`, `70.51%` for `buzzasr_bengali`, `84.47%`–`100.00%` for the remaining five baselines) suggests severe transcription failure if read superficially. Deep inspection of aligned reference–hypothesis spans reveals a far more nuanced reality:

- **Observed Quantitative Evidence:**
  1. `tugstugi_regional_whisper_medium` actually matched **`4,447` exact words (`54.9%` word recall)** — **+231 more exact words** than #1 WER model `tugstugi_whisper_medium` (`4,216`, `52.1%`) — and achieved the lowest deletion rate (`5.39%`, only `436` deleted words across the entire 70-minute corpus).
  2. Among 1-to-1 word substitutions, **`62.6%`** in `tugstugi_regional_whisper_medium` (`38.0%` off by a **single character**, `24.6%` at `>=50%` similarity) and **`58.1%`** in `tugstugi_whisper_medium` (`29.2%` off by 1 character, `28.9%` at `>=50%` similarity) are **phonetically or orthographically close** rather than unintelligible lexical errors. By contrast, `74.6%` of `bangla_conformer`'s 1-to-1 substitutions are distant (`<50%` similarity), alongside `5,255` deleted words (`86.6%` occurring in `>=4`-word dropped bursts).
  3. On `S07` (Jhenaidah), **all three** top models independently generated large multi-word insertion bursts (`50.3%` of `312` insertions in `tugstugi_whisper_medium`, `57.7%` of `470` in `tugstugi_regional_whisper_medium`, `63.8%` of `260` in `buzzasr_bengali`) with near-zero 3-gram repetition loops (`0`, `1`, and `0` respectively). Conversely, `buzzasr_bengali` exhibited **`44` consecutive 3-gram repetitions** specifically on `S05` (Bhola).
- **Evidence-Based Interpretation:**  
  Apparent WER on spontaneous regional Bangla interviews reflects **two distinct components**: (A) **genuine ASR failure modes** (regional phonological shifts, dialectal lexicon, code-switching loanwords, proper nouns, CTC deletion collapse, and Whisper byte-BPE truncation/script collapse), and (B) **evaluation-reference mismatch artifacts** (orthographic standardization in human `.txt` files, non-standardized Bangla spelling variants, minor human typos, and spoken clauses/interviewer turns omitted from document-level transcripts).

---

## 2. Eight-Category Linguistic & System Error Taxonomy

Every illustrative pair below (`Reference → Hypothesis`) is taken verbatim from verified local alignment outputs across our 8 speakers (`S01`–`S08`).

### Category 1: Dialect-to-Standard Erasure vs. Regional Orthography Mismatch
*Pretrained standard-Bangla decoders frequently "correct" authentic regional words into Standard Colloquial Bangla (SCB), whereas the Ben-10 regional decoder (`tugstugi_regional`) frequently outputs closer regional forms even when the human annotator normalized the reference to SCB.*

| Speaker (District) | Model | Reference (`TXT`) → Hypothesis (`ASR`) | Linguistic Mechanism |
| :--- | :--- | :--- | :--- |
| `S01` (Kushtia) | `tugstugi_regional` | `কোনে` → `কোথায়` | **Dialect erasure:** Southwestern *kone* ("where") rewritten to SCB *kothay*. |
| `S04` (Narayanganj) | `tugstugi_medium` | `পারমু` → `পারব` | **Morphological erasure:** Eastern future suffix `-মু` standardized to SCB `-ব`. |
| `S08` (Chandpur) | `tugstugi_medium` | `পোলাপাইন` → `প্রলোভন` | **Dialect lexical collapse:** Colloquial *polapain* ("youths/peers") misrecognized as unrelated SCB noun *prolobhon* ("temptation"), whereas `tugstugi_regional` preserved `পোলাপান`. |
| `S06` / `S08` | `tugstugi_medium` | `দিছি` → `দিচ্ছি`, `দিছেন` → `দিচ্ছেন` | Colloquial/regional perfective aspect mapped to SCB continuous aspect. |
| `S02` (Rangpur) | `tugstugi_regional` | `আমরা` → `হামরা`, `আমরার` → `হামার` | **Inverse mismatch (faithfulness penalty):** Model captured authentic Northern/Rangpuri pronoun *hamra/hamar*, penalized because human `.txt` used SCB *amra*. |
| `S03` (Narayanganj) | `tugstugi_regional` | `খেয়েছ` → `খাইছো`, `করে` → `কইরা`, `ছোট` → `ছুডু` | **Inverse mismatch:** Model captured actual spoken vowel harmony & retroflex voicing, penalized against SCB-leaning human transcription. |
| `S05` (Bhola) | Both `tugstugi` | `আগো` → `আঙ্গো`, `মগো` → `মোগো`, `টেগা` → `টায়গা` | **Lack of codified dialect orthography:** Southern coastal pronouns/lexemes lack a single canonical Bangla spelling. |

### Category 2: Regional Phonological Shifts (Deaspiration, Lenition, H-Dropping, Epenthesis)
*Consistent phonetic divergences from SCB trigger single-character substitutions that flip lexical meaning under strict WER.*

- **Stop Deaspiration (`/Cʰ/ → /C/`):**
  - `S08` (Chandpur): `ভাষায়` ("in language") → `বাসায়` ("at home") (`tugstugi_medium`); `ঠিকঠাক` → `ঠিকটাক`.
  - `S05` (Bhola): `বিভিন্ন` → `বিবিন্ন`.
  - `S02` (Rangpur): `কথা` → `কতা`; `জোল` ↔ `ঝোল`.
- **Bilabial Spirantization / Fricativization (`/p, bʰ/ → /f/`):**
  - `S01` (Kushtia): `পারেন` → `ফারেন`; `S02` (Rangpur): `পরিচিত` → `ফরিচিত`, `ভাতের` → `ফাতের`; `S03` (Narayanganj): `পরে` → `ফরে`.
- **Prothetic Vowel Epenthesis (`ই-` before `/sC/` consonant clusters):**
  - Observed systematically across four districts (`S01`, `S03`, `S06`, `S08`): `স্কুলে` → `ইস্কুলে`, `স্কুল` → `ইস্কুল`, `স্কুলের` → `ইস্কুলের`.
- **Word-Initial Glottal/H-Dropping (`/h/ → Ø`):**
  - `S04` (Narayanganj): `হয়েছে` → `অইছে`, `এখনো` → `এহন`; `S08` (Chandpur): `হইল` → `অইলো`, `হইলে` → `অইলে`, `হইছে` → `ওইছে`.

### Category 3: Bangla–English Code-Switching & Transliterated Loanwords
*Spontaneous student/youth interviews contain dense English loanwords written phonetically in Bangla script (and sometimes inflected with Bangla dialect suffixes). Because Bangla lacks standardized loanword transliteration, both genuine acoustic confusion and orthographic disagreement occur:*

- **Acoustic/Lexical Corruption:** `S08`: `কমিউনিকেট` → `কম্মিকেট` / `কম্নিক্যাট`; `স্যারগো` (*sir* + dialectal plural genitive `-গো`) → `সার্কোর`; `S07`: `টুর্নামেন্টে` → `কোনোমাইন`, `হাট ফ্যান` (*hard fan*) → `হার্ট প্যান`; `S06`: `সেমিস্টারের` → `মিস্টারে`, `ভার্সিটিতে` → `বাসেটের`; `S05`: `লঞ্চ` → `লক্ষ` / `লগ্স`, `টাওয়ার` → `ডাওয়ার`.
- **Transliteration Variants (Phonetically Valid):** `S08`: `ইউনিভারসিটির` → `ইউনিভার্সিটির`, `লিসটেড` → `লিস্টেড`, `সেলিব্রেটি` → `সেলিব্রিটি`, `ভয়েজ` → `ভয়েস`; `S07`: `হাইলাইটস` → `হাইলাইট্স`, `চ্যাম্পিয়নস লীগ` → `চ্যাম্পিয়ন লিগ`, `ইএসপিএন` → `ইয়েসপিএন`; `S04`: `প্রাইজ` → `প্রাইস`.

### Category 4: Proper Nouns & Local Toponyms
*District names, neighborhood names, local rivers, and international sports entities incur high substitution rates:*

- `S03` (Narayanganj): `tugstugi_medium` misrecognized `নারায়ণগঞ্জে` as `অনায়ন বছরে`, whereas `tugstugi_regional` recognized **`নারায়ণগঞ্জে`** accurately.
- `S04` (Narayanganj): local area `চাষাড়া` → `চাষারা` ("farmers").
- `S05` (Bhola): local river `তেতুলিয়া` → `আর`.
- `S07` (Jhenaidah): sports entities `রিয়েল` → `রিয়াল`, `মাদ্রিদ` → `হাসি`, `রোনালদো` → `রোনালদোকে`.

### Category 5: Bengali Orthographic Equivalence & Word-Boundary Split/Merge Errors
*Many 1-character substitutions (`29.2%` in `tugstugi_medium`, `38.0%` in `tugstugi_regional`) reflect **pronunciation-identical Bangla spelling variants** or compound-word spacing:*

- **O-kar (`ো`) and Vowel/Consonant Variants:** `ছিল` ↔ `ছিলো`, `দিব` ↔ `দিবো`, `গেল` ↔ `গেলো`, `কোন` ↔ `কোনো`, `মত` ↔ `মতো`, `ভালো` ↔ `ভাল`, `কি` ↔ `কী`, `আরো` ↔ `আরও`, `ওই` ↔ `ঐ`, `এখনও` ↔ `এখনো`, `নেয়ার` ↔ `নেওয়ার`.
- **Word-Boundary Splits/Merges:** `সব সময়` ↔ `সবসময়`, `বেশিরভাগ` ↔ `বেশির ভাগ`, `এক মাস` ↔ `একমাস`, `বেস্টফ্রেন্ড` ↔ `বেস্ট ফ্রেন্ড`, `সে ক্ষেত্রে` ↔ `সেক্ষেত্রে`. Each split or merge creates **two simultaneous WER errors** (`1 sub + 1 ins` or `1 sub + 1 del`) while contributing only **1 space edit in CER**.

### Category 6: Conversational Disfluencies, Fillers & Repetitions
- Human reference transcripts contain **`123` immediate 1-gram word repetitions** (spontaneous stutters/emphasis, highest on `S02` Rangpur = `33`).
- `tugstugi_whisper_medium` smooths out some repetitions (`78` 1-gram repeats; `21.9%` of its deletions are discourse fillers), whereas `tugstugi_regional_whisper_medium` transcribes disfluencies and backchannels verbatim (`173` 1-gram repeats; `18.1%` of its insertions are fillers such as *হ্যাঁ, তো, আচ্ছা, মানে, ওই*, peaking at `31.8%` on `S03`).

### Category 7: Reference-Transcript Artifacts (Omitted Clauses & Minor Typos)
*Cross-model consensus provides objective evidence separating **human transcript gaps** from **ASR hallucinations**:*

- **Omitted Spoken Clauses / Interviewer Turns:**
  - On `S08`, **both** `tugstugi_medium` and `tugstugi_regional` independently transcribed an interviewer time-remaining cue (*"আরো নয় মিনিট বাকি আছে ... আমি প্রশ্ন করি"*) absent from `S08.txt`.
  - On `S07` (Jhenaidah), **all three** top models (`tugstugi_medium`, `tugstugi_regional`, `buzzasr_bengali`) independently produced long coherent speech bursts (`18`, `23`, and `13` spans of `>=4` words; `50.3%–63.8%` of their insertions) with **`0–1` 3-gram repeats** — including specific domain nouns (*"অ্যাথেটিকো মাদ্রিদ বিলারিয়াল"*) absent from `S07.txt`.
  - On `S05`, both `tugstugi` models independently recovered an identical omitted clause about river proximity (*"বাড়িতে নদী বেশি দূরে না গ্রামে..."*).
- **Human Spelling Typos Penalizing Correct ASR Output:** Observed examples where ASR wrote standard correct Bangla while the human `.txt` contained typos: `চেস্টা` → `চেষ্টা` (`S01`), `কিসু` → `কিছু` (`S02`), `আচ্ছ` → `আচ্ছা` (`S07`), `ভয়েজ` → `ভয়েস` (`S01`, `S08`).

### Category 8: Architecture-Specific System Failure Modes
Distinct from linguistic variation, four **model/decoding mechanisms** drove extreme degradation in the lower-ranked architectures:
1. **Cross-Script Zero-Shot Collapse (`openai/whisper-small`):** `0.00%` Bengali script (`14,120` Devanagari phonetic transliteration chars + `13,128` Kannada + `3,208` Telugu from `225/278` retry loops), yielding `100.00%` WER / `92.16%` CER (`103.11%` no-space).
2. **Default Byte-BPE Token Fertility Truncation (`whisper_large_v3_turbo_bn`, `bangla_asr_whisper_small`):** OpenAI's default BPE requires `11.87–12.46` tokens per Bengali word (vs. `3.73–4.29` in `tugstugi` and `BuzzASR`), causing `65.5%` (`182/278`) and `50.0%` (`139/278`) of 15–18 s chunks to truncate at `max_new_tokens=300` (explaining their `21.9%` and `32.1%` deletion rates).
3. **Aggressive CTC `<blank>` Deletion Collapse (`bangla_conformer`):** `64.93%` deletions (`5,255` words dropped; `86.6%` in `>=4`-word bursts), collapsing to `12–16%` output length ratio on digitally noise-gated `S03`/`S04` (`L10 = -89 dBFS`), whereas `wav2vec2_xlsr_bn` (111-char CTC) retained `62.3%` length ratio (`55.87%` CER vs. `72.10%`).
4. **Isolated Seq2Seq Hallucination Loops (`buzzasr_bengali` on `S05`, rare in `tugstugi`):** `buzzasr_bengali` triggered `22/278` anti-loop retries and exhibited **`44` consecutive 3-gram repeats on `S05`** (pushing its `S05` WER to `81.97%` and CER to `57.26%`), whereas `tugstugi_whisper_medium` (`1` total 3-gram repeat across all 8 speakers) and `tugstugi_regional` (`5` total) were highly loop-resistant.

---

## 3. Why `tugstugi_whisper_medium` vs. `tugstugi_regional_whisper_medium` Split WER and CER

| Diagnostic Dimension | `tugstugi_whisper_medium` | `tugstugi_regional_whisper_medium` | Takeaway |
| :--- | :---: | :---: | :--- |
| **Exact Word Recall (`equal_words / 8,093`)** | `4,216` (`52.1%`) | **`4,447` (`54.9%`, +231)** | Regional model recognizes **more** spoken words! |
| **Word Deletion Rate (`Del %`)** | `12.55%` (`1,016` words) | **`5.39%` (`436` words)** | Regional model drops **57% fewer words**. |
| **Word Insertion Rate (`Ins %`)** | **`11.01%` (`891` words)** | `19.23%` (`1,556` words) | Regional model transcribes more omitted clauses, fillers (`18.1%`), and stutters (`173` repeats), inflating WER. |
| **1-Char Near-Misses (`dist=1` of 1-to-1 subs)** | `29.2%` | **`38.0%`** | Regional orthographic variants (*ছিলো, হামরা, খাইছো*) count as full word errors in WER but minimal edits in CER. |
| **Speaker Wins (`WER` / `CER`)** | **8 / 8 WER** · 3 / 8 CER | 0 / 8 WER · **5 / 8 CER** | **General wins strict WER** (closer to SCB orthography & fewer insertions); **Regional wins speaker-majority CER** (stronger phonetic/dialectal fidelity). |
