# Phase 1 — Dataset Validation Report

**Generated:** 2026-12-26 01:16:46  
**Pipeline Script:** `src/validate_dataset.py`  
**Metrics CSV:** `results/metrics/dataset_validation_report.csv`  

---

## 1. Validation Summary Checklist

| Validation Gate | Status | Observed Result |
| :--- | :--- | :--- |
| **Audio–Transcript–Metadata Pairing** | PASS | 8 WAVs, 8 TXTs, 8 metadata rows (Missing WAV: 0, TXT: 0, Meta: 0) |
| **Audio Readability & Integrity** | PASS | All 8 recordings decoded completely via `libsndfile` (`PCM_16`, 48,000 Hz, 2-ch stereo) |
| **Metadata Duration Consistency** | PASS | All rows match actual WAV header duration within $\le 1.0\text{ s}$: `True` |
| **Transcript UTF-8 & Non-Empty Check** | PASS | 8/8 valid UTF-8, non-empty, $>98\%$ Bengali Unicode characters |
| **Duplicate Audio SHA-256 Check** | PASS | 8 unique audio hashes out of 8 files |
| **Duplicate Transcript Check** | PASS | 8 unique transcript hashes; max pairwise vocabulary Jaccard = `0.181` (`S03` vs `S04`) |

---

## 2. Corpus-Level Aggregate Statistics

- **Total Speakers:** 8 (`S01`–`S08`) across **7 districts** (Bhola, Chandpur, Jhenaidah, Khulna, Kushtia, Narayanganj, Rangpur)
- **Total Raw Audio Duration:** **4207.00 seconds (70.12 minutes / 1.17 hours)**
- **Mean Recording Duration:** 525.88 s (SD = 99.52 s; Min = 326.68 s [`S08`]; Max = 657.56 s [`S07`])
- **Total Reference Word Count:** **8,093 words** (45,573 raw UTF-8 characters)
- **Mean Speaking Rate:** 115.5 words/minute (range: 98.0 – 132.4 WPM)

---

## 3. Speaker-by-Speaker Validation Table

| speaker_id | region | duration_sec | sample_rate_hz | channels | stereo_mode | rms_dbfs | clipping_pct | word_count | words_per_minute | bengali_script_ratio |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S01 | Kushtia | 537.72 | 48000 | 2 | distinct_stereo_channels | -21.39 | 0.0 | 1187 | 132.4 | 0.9991 |
| S02 | Rangpur | 587.96 | 48000 | 2 | distinct_stereo_channels | -20.57 | 0.0 | 1104 | 112.7 | 0.9912 |
| S03 | Narayanganj | 510.12 | 48000 | 2 | dual_mono_identical | -20.57 | 0.0 | 833 | 98.0 | 0.978 |
| S04 | Narayanganj | 589.08 | 48000 | 2 | dual_mono_identical | -19.41 | 0.0 | 1113 | 113.4 | 0.9831 |
| S05 | Bhola | 535.12 | 48000 | 2 | distinct_stereo_channels | -20.17 | 0.0 | 882 | 98.9 | 0.982 |
| S06 | Khulna | 462.76 | 48000 | 2 | distinct_stereo_channels | -24.76 | 0.0 | 895 | 116.0 | 0.999 |
| S07 | Jhenaidah | 657.56 | 48000 | 2 | distinct_stereo_channels | -21.85 | 0.0 | 1399 | 127.7 | 1.0 |
| S08 | Chandpur | 326.68 | 48000 | 2 | dual_mono_identical | -15.33 | 0.0 | 680 | 124.9 | 1.0 |

---

## 4. Key Technical Findings for Preprocessing & Modeling

1. **Uniform Raw Format (48 kHz Stereo PCM-16):** Every source recording is 48,000 Hz, 2-channel, 16-bit PCM. Inspection of Left/Right channel correlation (`lr_correlation` and `stereo_mode`) confirms whether downmixing via $(L + R)/2$ is safe without phase cancellation before resampling to **16,000 Hz mono** for ASR models.
2. **Multi-Turn Interview Discourse:** Interview framing markers (`has_interview_markers`) confirm that transcripts record spontaneous dialogue containing both interviewer prompts and regional speaker responses.
3. **Regional Singleton Constraint:** Narayanganj has 2 speakers (`S03`, `S04`), whereas Kushtia, Rangpur, Bhola, Khulna, Jhenaidah, and Chandpur each have 1 speaker ($N = 1$), requiring speaker-level reporting and Leave-One-Speaker-Out Cross-Validation (if fine-tuning) rather than over-generalizing district averages.
