# Dataset Card: Dreaddit (Leakage-Resistant Split)

## 1. Provenance & Licensing
- **Dataset:** Dreaddit (*Dreaddit: A Reddit Dataset for Stress Analysis in Social Media*)
- **Source Loaded:** `andreagasparini/dreaddit` (Hugging Face Hub mirror of the public ACL 2019 benchmark)
- **Original Authors:** Elsbeth Turcan and Kathleen McKeown (Columbia University, ACL 2019)
- **Domain:** Public Reddit posts across stress-related communities (`r/ptsd`, `r/anxiety`, `r/relationships`, `r/assistance`, `r/almosthomeless`, `r/survivorsofabuse`, `r/stress`, `r/domesticviolence`, `r/homeless`, `r/food_pantry`).
- **Task:** Binary classification of stress-related language patterns (`0 = No Stress`, `1 = Stress`), annotated via crowdsourcing.
- **Usage & Ethics:** Used strictly for non-diagnostic academic research and education in accordance with Reddit data usage norms and institutional ethics.

## 2. Leakage Audit & Split Protocol
Raw counts from source: **2,838** train / **715** test.
Our `ml/prepare_data.py` pipeline performs deterministic auditing:
1. Removes empty texts after minimal normalization.
2. Deduplicates normalized text within train (`19` duplicates removed) and within test (`0` removed).
3. Audits and removes cross-split normalized text or `post_id` overlaps (`3` exact text overlaps found between raw train and raw test and removed from test).
4. Splits the clean training pool (`2,819` samples) into **train (2,403)** and **validation (416)** via `GroupShuffleSplit(group=post_id, val_size=0.15, seed=42)` so multiple segments from the same Reddit post never span train and validation.
5. Untouched clean **test** partition: **712** samples across **584** unique `post_id`s.

## 3. Limitations & Biases
- **Platform & Language Bias:** English-only Reddit posts from specific support/advice subreddits; does not generalize to all demographics, languages, or social media platforms.
- **Crowdsourced Labels:** Labels reflect human annotator perceptions of stress-related language in isolated text segments, not clinical psychiatric diagnoses.
- **Shortcut Risk:** Subreddit jargon, handles, and URLs can act as spurious shortcuts; our primary `minimal` preprocessing strips URLs, HTML entities, user handles (`u/...`, `@...`), and subreddit tags (`r/...`).
