# Training

All steps use fixed seeds. Base models come from Hugging Face and are not part of this repository. Commands are run from `lifemate/` unless
stated otherwise; paths such as `../sft/…` and `../ckpt/…` are relative to the repository root.

## 0. Environment

- Python 3.12 with `torch`, `transformers`, `peft`, `vllm==0.32.0` (generation / evaluation), `soundfile`, `librosa`, `sherpa-onnx==2.0.1`.
- Gipformer fine-tuning uses a separate environment: `torch==2.8.0+cu128`, `k2==1.24.4.dev20250807+cuda12.8.torch2.8.0`,
  `kaldifeat==1.25.5.dev20250807+cuda12.8.torch2.8.0`, `sentencepiece==0.2.1`, `pypinyin==0.50.0`, `onnx`, `onnxruntime`, and the k2-fsa
  `icefall` code (zipformer recipe), as in the Gipformer repository. `gip_setup.sh` shows the setup we used.
- Hardware used: 2 × RTX 5880 Ada 48 GB.

## 1. ASR 1 — PhoWhisper-large

```bash
python asr_train.py --model vinai/PhoWhisper-large --train_ids ../configs/splits/splits_all.txt --out ../ckpt/asr_all_e5 \
    --epochs 5 --lr 1.5e-5 --bs 16 --aug
```

Out-of-fold transcripts for SFT data: train on `fold0.txt`, decode `fold1.txt` and vice versa (`asr.py`, `asr_tta.py` for speed 0.9/1.1).

## 2. ASR 2 — Gipformer 1.5 fine-tuning

```bash
# pick the number of epochs on the dev split (best = 4)
python gip_ft.py --icefall $ICEFALL --model_dir $GIPFORMER_HF --train_ids ../configs/splits/splits_train.txt \
    --dev_ids ../configs/splits/splits_dev452.txt --out ../ckpt/gip_ft_tr --epochs 12 --select best
# final model: all 1,545 TRAIN samples, exactly 4 epochs
python gip_ft.py --icefall $ICEFALL --model_dir $GIPFORMER_HF --train_ids ../configs/splits/splits_all.txt \
    --dev_ids ../configs/splits/splits_dev452.txt --out ../ckpt/gip_ft_all --epochs 4 --select 4
bash ../scripts/export_gipformer.sh ../ckpt/gip_ft_all ../saved_models/gipformer $ICEFALL $GIPFORMER_HF
```

Targets are the organizer `audio_text` of every user turn with audio (upper-cased, punctuation removed, digits verbalized; utterances that mix
digits and words are dropped). ScaledAdam, lr 0.002, simple SpecAugment, seed 0. Dev WER: 16.03 (base) → 8.79 (fine-tuned on the train split).

## 3. SFT data

See [data.md](data.md). The main entry points:

```bash
python build_sft.py --ids ../configs/splits/splits_all.txt --asr ../asr/xf_all.json --asr2 ../asr/all_gipformer15.json \
    --variants dual:orig,dualgold:aug --out ../sft/v25_train.jsonl
python build_v26.py --v25 ../sft/v25_train.jsonl --xf ../asr/xf_all.json \
    --variants ../asr/xf2_b5.json ../asr/xf2_tta09.json ../asr/xf2_tta11.json --out ../sft/v26_train.jsonl
python newapp_gen.py --n 60                                   # design new apps (syn2 catalog + simulators)
LOCAL_LLM=1 python newapp_samples_clean.py --ids ../configs/splits/splits_train.txt --reps 1 --rep_start 1 --out ../sft/syn2_w2.jsonl
python syn_norm.py --inp ../sft/syn2_w2.jsonl --split syn2 --out ../sft/syn2_w2_norm.jsonl
python build_sft.py --ids /dev/null --asr2 ../asr/all_gipformer15.json --extra ../sft/syn2_w2_norm.jsonl:syn2 --extra_dual \
    --aug_map para/aug_map.json --seed 290 --out ../sft/syn2_w2_sft.jsonl
```

`llm_api.py` reads the endpoint and key from `LLM_API_BASE` / `LLM_API_KEY`; `llm_local.py` talks to a local vLLM server.

## 4. LoRA SFT members

Common recipe: `--model Qwen/Qwen3.5-4B --epochs 1 --lr 2e-4 --single --accum 8 --pad_to 1024 --save_every 100`, loss on assistant turns only.

| Member | Data | Rank / α | Seed |
|---|---|---|---|
| q35_v25 | v25 | 64 / 128 | 23 |
| q35_v25s2 | v25 | 64 / 128 | 123 |
| q35_v26 | v26 | 64 / 128 | 26 |
| q35_v27 | v27 | 64 / 128 | 27 |
| q35_v27b | v27 | 64 / 128 | 127 |
| q35_v27c | v27 | 64 / 128 | 227 |
| q35_v28 | v28 | 64 / 128 | 28 |
| q35_v29 | v29 | 64 / 128 | 29 |
| q35_v30r16_301 | v30 | 16 / 32 | 301 |
| q35_v32r16 | v32 | 16 / 32 | 132 |

```bash
bash scripts/train_lora_member.sh q35_v25 sft/v25_train.jsonl 23            # r64 / α128
bash scripts/train_lora_member.sh q35_v32r16 sft/v32_train.jsonl 132 16 32  # r16 / α32
```

## 5. Model soup

`W = W0 + Σ_i (1/N) · (α_i / r_i) · B_i A_i`, accumulated tensor by tensor in bf16 (deterministic). The recipe, member list and adapter SHA-256
hashes are in [`configs/soup_m1.json`](../configs/soup_m1.json).

```bash
bash scripts/build_soup.sh saved_models/llm ckpt/q35_v25 ckpt/q35_v25s2 ckpt/q35_v26 ckpt/q35_v27 ckpt/q35_v27b ckpt/q35_v27c \
    ckpt/q35_v28 ckpt/q35_v29 ckpt/q35_v30r16_301 ckpt/q35_v32r16
```
