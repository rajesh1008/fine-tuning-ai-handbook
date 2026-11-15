# Dataset card: juniper_notes_v1
**Summary.** Juniper triage and consult notes, cleaned, de-duplicated, pseudonymised and decontaminated
against the Juniper test set. Synthetic: every record is invented for teaching.
**Intended use.** Fine-tuning and evaluating Juno-Triage. **Not for** clinical use or for training on doses.
**Rows.** encoder_train.jsonl: 3197, encoder_dev.jsonl: 400, encoder_test.jsonl: 400
**Profile.** median 30 words (p5 19, p95 42); species {'dog': 0.543, 'cat': 0.365, 'rabbit': 0.092}; labels {'urgent': 0.367, 'emergency': 0.335, 'routine': 0.298}
**Processing.** {"minhash_threshold": 0.7, "ngram": 8, "pii": "hmac-pseudonym"}; MinHash LSH 32x4; splits by duplicate cluster.
**Known gaps.** PII recall below 1.0 for names not on the client table and invented phone formats;
labels carry ~6% clinician disagreement; one clinic network (north of England, Scottish Borders).
**Files and hashes.** encoder_train.jsonl f442936a02dd; encoder_dev.jsonl e8c5d1fd4a28; encoder_test.jsonl 5df54fdcd597; decoder_train.jsonl e58761eeb382; decoder_dev.jsonl ac8996e3a035; decoder_test.jsonl ccc13558342d; retrieval_train.jsonl 890a41b22eb9; retrieval_dev.jsonl fef20471fd07; retrieval_test.jsonl c103679fe2cc
