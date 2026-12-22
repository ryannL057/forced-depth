"""Fine-tune an Ouro model with LoRA, attaching the answer loss at a chosen loop.

Ouro applies one stack of transformer layers over and over. Early and late
supervision both send gradients through four loops, which end at loop 4 or at
loop 32.
"""

import argparse
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_REVISIONS = {
    "ByteDance/Ouro-1.4B": "fcfcfbc429c7b10ee73dfc718033351d8936d2a8",
    "ByteDance/Ouro-2.6B": "1ed04250da1a9936042725d302e81c8fa2ab5abd",
}
ARC_REVISION = "210d026faf9955653af8916fad021475a3f00453"


class LoRALinear(nn.Module):
    """A frozen linear layer plus a trainable low-rank update kept in float32."""

    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base = base
        self.scale = alpha / rank
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        out = self.base(x)
        update = F.linear(F.linear(x.float(), self.lora_A), self.lora_B)
        return out + update.to(out.dtype) * self.scale


def add_lora(model, rank, alpha, targets):
    """Freeze the model and wrap every linear layer whose name is in `targets`."""
    model.requires_grad_(False)
    names = [name for name, module in model.named_modules()
             if isinstance(module, nn.Linear) and name.split(".")[-1] in targets]
    for name in names:
        parent, _, child = name.rpartition(".")
        parent = model.get_submodule(parent)
        setattr(parent, child, LoRALinear(getattr(parent, child), rank, alpha))
    return [p for p in model.parameters() if p.requires_grad]


def save_adapter(path, model, spec, metadata):
    weights = {k: v.cpu() for k, v in model.state_dict().items() if k.endswith(("lora_A", "lora_B"))}
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"adapter_spec": spec, "metadata": metadata, "state_dict": weights}, path)


def load_adapter(path, model):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    add_lora(model, **saved["adapter_spec"])
    expected = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    if saved["state_dict"].keys() != expected:
        raise ValueError(f"{path} does not match this model")
    model.load_state_dict(saved["state_dict"], strict=False)


def load_model(name):
    revision = MODEL_REVISIONS[name]
    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    tokenizer.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(
        name, revision=revision, trust_remote_code=True, dtype=torch.bfloat16)
    return model, tokenizer


def load_questions(split):
    """ARC-Easy questions whose answer key matches one of the listed options."""
    data = load_dataset("allenai/ai2_arc", "ARC-Easy", split=split, revision=ARC_REVISION)
    return [row for row in data if row["answerKey"] in row["choices"]["label"]]


def encode(tokenizer, pairs, device):
    """Tokenize (question, answer) pairs and mark the positions that predict answer tokens."""
    prefixes = [f"Question: {question}\nAnswer:" for question, _ in pairs]
    texts = [f"{prefix} {answer}" for prefix, (_, answer) in zip(prefixes, pairs)]
    batch = tokenizer(texts, add_special_tokens=False, padding=True, return_tensors="pt")
    answer = batch["attention_mask"][:, 1:].bool()
    for row, prefix in enumerate(prefixes):
        answer[row, :len(tokenizer(prefix, add_special_tokens=False)["input_ids"]) - 1] = False
    return {"input_ids": batch["input_ids"].to(device),
            "attention_mask": batch["attention_mask"].to(device),
            "answer": answer.to(device)}


def run_loops(model, hidden, attention_mask, loops):
    """Continue from `hidden` and return the state after each of the next `loops` loops."""
    model.model.total_ut_steps = loops
    _, states, _ = model.model(inputs_embeds=hidden, attention_mask=attention_mask, use_cache=False)
    return states


def answer_logprob(model, hidden, batch):
    """Mean log-probability of the answer tokens, one value per row."""
    mask = batch["answer"]
    logits = model.lm_head(hidden[:, :-1][mask]).float()
    logprob = -F.cross_entropy(logits, batch["input_ids"][:, 1:][mask], reduction="none")
    total = torch.zeros(len(mask), device=mask.device).index_add(0, mask.nonzero()[:, 0], logprob)
    return total / mask.sum(1)


def loss_at_loop(model, batch, loss_loop, grad_loops):
    """Answer loss at `loss_loop`, with gradients through the last `grad_loops` loops only."""
    hidden = model.get_input_embeddings()(batch["input_ids"])
    if loss_loop > grad_loops:
        with torch.no_grad():
            hidden = run_loops(model, hidden, batch["attention_mask"], loss_loop - grad_loops)[-1]
    hidden = run_loops(model, hidden, batch["attention_mask"], grad_loops)[-1]
    return -answer_logprob(model, hidden, batch).mean()


def batches(n, size, steps, seed):
    """Shuffled index batches. A new permutation starts when fewer than `size` items remain."""
    rng = np.random.default_rng(seed)
    order, start = rng.permutation(n), 0
    for _ in range(steps):
        if start + size > n:
            order, start = rng.permutation(n), 0
        yield order[start:start + size]
        start += size


def train(model, tokenizer, questions, args):
    spec = {"rank": args.rank, "alpha": args.alpha, "targets": ["q_proj", "v_proj"]}
    parameters = add_lora(model, **spec)
    model.to(args.device).train()
    model.gradient_checkpointing_enable({"use_reentrant": False})  # same gradients, less memory
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=0.0)
    pairs = [(q["question"], q["choices"]["text"][q["choices"]["label"].index(q["answerKey"])])
             for q in questions]
    losses, start = [], time.time()
    for step, index in enumerate(batches(len(pairs), args.batch_size, args.steps, args.seed), 1):
        batch = encode(tokenizer, [pairs[i] for i in index], args.device)
        loss = loss_at_loop(model, batch, args.loss_loop, args.grad_loops)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(parameters, 1.0)
        optimizer.step()
        losses.append(loss.item())
        if step == 1 or step % 50 == 0 or step == args.steps:
            print(f"step {step:4d}  loss {np.mean(losses[-10:]):.4f}  {(time.time() - start) / 60:.1f} min", flush=True)
    return spec, losses


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=MODEL_REVISIONS, default="ByteDance/Ouro-1.4B")
    parser.add_argument("--loss-loop", type=int, required=True, help="4 for early supervision, 32 for late")
    parser.add_argument("--grad-loops", type=int, default=4, help="loops that receive gradients")
    parser.add_argument("--lr", type=float, required=True, help="2e-4 for Ouro-1.4B, 1e-4 for Ouro-2.6B")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--alpha", type=float, default=16.0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, required=True, help="adapter file to write (.pt)")
    args = parser.parse_args()
    if not 1 <= args.grad_loops <= args.loss_loop:
        parser.error("--grad-loops must be between 1 and --loss-loop")
    if args.out.exists():
        parser.error(f"{args.out} already exists")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    model, tokenizer = load_model(args.model)
    spec, losses = train(model, tokenizer, load_questions("train"), args)
    metadata = {name: value for name, value in vars(args).items() if name != "out"}
    metadata.update(model_revision=MODEL_REVISIONS[args.model], dataset_revision=ARC_REVISION, losses=losses)
    save_adapter(args.out, model, spec, metadata)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
