"""Score an Ouro model after every loop on the paper's held-out ARC-Easy questions."""

import argparse
from pathlib import Path

import numpy as np
import torch

from ouro_lora import MODEL_REVISIONS, answer_logprob, encode, load_adapter, load_model, load_questions, run_loops

HELD_OUT = slice(1856, 2376)


@torch.inference_mode()
def predict(model, tokenizer, question, loops, device):
    """Option ranked first after each loop, by mean log-probability of the answer tokens."""
    pairs = [(question["question"], option) for option in question["choices"]["text"]]
    batch = encode(tokenizer, pairs, device)
    hidden = model.get_input_embeddings()(batch["input_ids"])
    states = run_loops(model, hidden, batch["attention_mask"], loops)
    return [answer_logprob(model, state, batch).argmax().item() for state in states]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODEL_REVISIONS, default="ByteDance/Ouro-1.4B")
    parser.add_argument("--adapter", type=Path, help="omit to score the unmodified model")
    parser.add_argument("--loops", type=int, default=32)
    parser.add_argument("--items", type=int, help="score only the first N questions")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, help="save per-question predictions (.npz)")
    args = parser.parse_args()

    model, tokenizer = load_model(args.model)
    if args.adapter:
        load_adapter(args.adapter, model)
    model.to(args.device).eval()

    questions = load_questions("test")[HELD_OUT][:args.items]
    predictions = np.array([predict(model, tokenizer, q, args.loops, args.device) for q in questions])
    gold = np.array([q["choices"]["label"].index(q["answerKey"]) for q in questions])
    correct = predictions == gold[:, None]

    print(f"{len(questions)} questions\nloop  accuracy")
    for loop in sorted({1, 2, 4, 8, 16, 32, args.loops}):
        if loop <= args.loops:
            print(f"{loop:4d}  {100 * correct[:, loop - 1].mean():7.1f}%")
    print(f"correct at some loop: {100 * correct.any(axis=1).mean():.1f}%")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.out, item_ids=[q["id"] for q in questions], predictions=predictions, correct=correct)


if __name__ == "__main__":
    main()
