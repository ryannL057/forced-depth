# Fine-tuning the Ouro models

`ouro_lora.py` fine-tunes Ouro-1.4B or Ouro-2.6B with LoRA and attaches the answer loss at a loop you choose. `evaluate.py` scores a model after each of its 32 loops on the paper's 520 held-out ARC-Easy questions.

With Python 3.10 or later, run these commands from the repository root to train one model with early supervision and one with late supervision.

```bash
python -m pip install -r training/requirements.txt
python training/ouro_lora.py --loss-loop 4 --lr 2e-4 --seed 20260821 --out output/early.pt
python training/ouro_lora.py --loss-loop 32 --lr 2e-4 --seed 20260821 --out output/late.pt
python training/evaluate.py --adapter output/early.pt
python training/evaluate.py --adapter output/late.pt
```

The first run downloads Ouro-1.4B and ARC-Easy from Hugging Face at pinned revisions, and the scripts execute the model code published with the weights. On an RTX 4090, training takes about three minutes with early supervision and six with late supervision, and scoring a model takes about three. Each step needs less than 4 GB of GPU memory. Without a CUDA GPU both scripts fall back to the CPU, where training is impractical and a single question takes about 40 seconds to score. Add `--items 5` to score only the first five questions.

The paper's adapters for this seed give the following held-out accuracy.

| | Loss at loop 4 | Loss at loop 32 |
| --- | ---: | ---: |
| Loop 1 | 59.0% | 59.6% |
| Loop 2 | 82.1% | 80.6% |
| Loop 4 | 85.4% | 86.0% |
| Loop 8 | 84.2% | 85.0% |
| Loop 16 | 78.5% | 84.2% |
| Loop 32 | 40.6% | 81.0% |
| Correct at some loop | 95.4% | 93.7% |

The two models are nearly level after loops 4 and 8 and 40 points apart after loop 32.

## Trained adapters

The 12 Ouro adapters used in the paper are in the [`ouro-adapters` release](https://github.com/ryannL057/forced-depth/releases/tag/ouro-adapters). This scores one of them without any training.

```bash
curl -L --create-dirs -o output/ouro-1.4b-late-20260821.pt https://github.com/ryannL057/forced-depth/releases/download/ouro-adapters/ouro-1.4b-late-20260821.pt
python training/evaluate.py --adapter output/ouro-1.4b-late-20260821.pt
```

## Loss placement

Both placements send gradients through four loops, loops 1 to 4 for early supervision and loops 29 to 32 for late supervision. Loops 1 to 28 of a late run carry no gradients. In the paper's early runs, the model also executed loops 5 to 32 so that both arms did the same amount of computation. Those loops come after the loss and cannot change it, so this script leaves them out.

## Settings used in the paper

The paper trains each placement with seeds 20260821, 20260822 and 20260823. The Ouro-2.6B runs use half the learning rate and need less than 7 GB of GPU memory.

```bash
python training/ouro_lora.py --model ByteDance/Ouro-2.6B --loss-loop 32 --lr 1e-4 --seed 20260821 --out output/late-2.6b.pt
python training/evaluate.py --model ByteDance/Ouro-2.6B --adapter output/late-2.6b.pt
```

All other settings are defaults of `ouro_lora.py`.

The original runs used a longer harness, which is kept in `data/validation-evidence.zip` at `evidence/records/analysis/ouro_retention/ouro_repair_harness.py`. We repeated the four runs with seed 20260821, early and late for both model sizes, on an RTX 4090 with Python 3.12 and the versions in `requirements.txt`. The scripts here give the same LoRA weights as the original runs, bit for bit, and `evaluate.py` returns every prediction saved for these adapters in `data/heldout/`. Files written by `ouro_lora.py` have different hashes from those in `protocol/CHECKPOINTS.sha256`, because the original harness stored more metadata.

The maze models were fine-tuned with a separate script. A snapshot is in the same archive at `evidence/records/analysis/finetune_clamp.py`.
