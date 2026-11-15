# Results and ablations

## Public leaderboard

| Configuration | Public LB |
|---|---|
| 8-LoRA soup (v25, v25s2, v26, v27, v27b, v27c, v28, v29) + Gipformer 1.5 base | 73.34 |
| same + Gipformer 1.5 fine-tuned on TRAIN audio | 73.70 |
| 6 core members + 2 × r16 members + Gipformer fine-tuned | 73.03 |
| **8-LoRA soup + 2 × r16 members (10 total) + Gipformer fine-tuned — final** | **74.51** |
| final + PhoWhisper multi-seed checkpoint soup as ASR view 1 | 73.66 |

## What helped

- **In-domain Gipformer fine-tuning** — dev WER 16.03 → 8.79; agent score +1.3 to +1.5 on the internal dev split, +0.36 on the public board.
- **Two complementary transcripts in the prompt** instead of a single ASR hypothesis.
- **Weight averaging of LoRA members** trained on different data mixes and seeds; adding two low-rank (r16) members on top of the eight r64
  members gave the final +0.81 on the public board.
- **Deterministic guards** derived from TRAIN failure analysis (ID provenance, repeated writes, balance limits, computed hints).

## What did not help (not adopted)

- Rescaling LoRA deltas to equalize Frobenius norms between r16 and r64 members before averaging (−1.36 on dev).
- Swapping members in/out of the soup, or replacing a member with a newer-generation one (−0.3 to −1.0 on dev).
- Averaging several PhoWhisper fine-tuning seeds/epochs: WER 10.52 → 9.58 on the final turn and +0.93 on dev (not significant), but −0.85 on the
  public board — the policy is sensitive to the style of ASR view 1.
- Hotword biasing for Gipformer, WiSE-FT interpolation of the ASR models, swapping the two ASR slots in the prompt.

The internal dev split (452 TRAIN samples never used for training the evaluated members) was scored with the official scorer logic; paired
bootstrap confidence intervals were used to compare variants.
