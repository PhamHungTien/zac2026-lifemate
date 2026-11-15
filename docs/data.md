# Data

## Rules we followed

Only the official **TRAIN** split (1,545 samples: audio, labels, per-sample environments reached through `ToolEnv`) and data we generated
ourselves were used. Nothing from the public or private test sets — utterances, audio, contexts, environments, tool catalogs or simulators — was
used for training, data generation, rule design or hyper-parameter tuning; public scores were only read from the leaderboard. Synthetic samples
that mention an app whose name exists only in the public catalog were removed.

The competition data is not redistributable; put it under `train+public_test/train/` (`train.jsonl`, `audio/`, `train_tools_catalog.json`,
`zaic_tools/`, `train_environment/`). Split files with sample IDs are in `configs/splits/` (`splits_train.txt` 1,093 / `splits_dev452.txt` 452 /
`splits_all.txt` 1,545; `fold0.txt`, `fold1.txt` for cross-fitting).

## Sources

1. **TRAIN, two views of real ASR.** For every sample: one row with both out-of-fold transcripts (PhoWhisper cross-fitted on two folds + Gipformer)
   and one row with the gold text plus consistent renaming of apps/tools/arguments (`rename.py`) to discourage memorizing names. Additional rows
   use other ASR configurations of the same audio (beam 5, speed 0.9/1.1 test-time augmentation) — `build_v26.py`.
2. **Teacher trajectories on TRAIN states.** A teacher solves TRAIN requests; trajectories are replayed in `ToolEnv` and kept only when they reach
   the gold state (`distill/`).
3. **syn2 — new fictional apps.** An LLM is shown the TRAIN app list and three TRAIN apps as examples and designs new apps (schema + simulator
   code + state); 56 apps passed validation (`newapp_gen.py`). Conversations are then generated on top of TRAIN contexts outside the dev split with
   1–3 new apps installed (`newapp_samples_clean.py`): the teacher writes the request and the call chain, **a second independent solution must
   produce the same write-call signature**, the chain is executed in `ToolEnv`, and every ID must come from an earlier tool result
   (`provenance_ok`). Two waves: GPT-5.5 via API (1,447 rows after filtering) and a self-hosted Qwen3.6-27B-FP8 (Apache-2.0) teacher
   (`llm_local.py`, 1,339 samples).
4. **syn — request variants on TRAIN states** (`syn_gen.py`, 3,228 rows).

Label normalization (`syn_norm.py`) removes optional arguments that have no support, using statistics computed only from TRAIN labels (1,093
training samples).

## Augmentation

Synthetic utterances have no audio, so `build_sft.py --aug_map` can replace them with paraphrases (Qwen3-4B-Instruct, `para/para_gen.py`,
filtered by `para/vi_check.py`) and with simulated ASR pairs produced by a noise channel trained only on (gold, out-of-fold ASR) pairs from TRAIN
(`noise/`). In the final data only a handful of generic sentences hit the map, so its effect is small.

## Mixes used by the 10 soup members

| Mix | Content | Rows |
|---|---|---|
| v25 | TRAIN two views + teacher trajectories on TRAIN | 3,470 |
| v26 | v25 + one extra ASR variant per row | 5,161 |
| v27 | v25 + syn2 wave 1 | 4,917 |
| v28 | v27 + syn | 8,145 |
| v29 | v28 + syn2 wave 2 | 9,484 |
| v30 | v27 + syn2 wave 2 with the empty-label ratio balanced to 11 % | 6,066 |
| v32 | v26 + both syn2 waves | 7,757 |
