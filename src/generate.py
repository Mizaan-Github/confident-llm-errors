"""Generate answers and extract hidden states for TriviaQA (rc.nocontext, validation).

For each question we store:
  - one greedy answer (the answer we evaluate),
  - K sampled answers at temperature T (used for consistency / semantic entropy),
  - token-level log-probabilities and entropies of the greedy answer,
  - hidden states of every layer at two positions:
      * 'prompt': last token of the prompt (before any answer token is produced),
      * 'answer': last token of the greedy answer.

Usage:
  python src/generate.py --model Qwen/Qwen2.5-0.5B-Instruct --n 2000 --temperature 0.7 --out data/qwen0.5b
"""

import argparse
import json
import os
import time

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

SYSTEM = "You are a trivia expert. Answer with the shortest possible answer: a name, a number or a few words. No explanation."


def build_prompt(tok, question):
    msgs = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"Question: {question}\nAnswer:"},
    ]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--n", type=int, default=2000)
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max_new_tokens", type=int, default=16)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = (
        "mps"
        if torch.backends.mps.is_available()
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    dtype = torch.bfloat16 if device != "cpu" else torch.float32
    if (
        device == "cuda" and not torch.cuda.is_bf16_supported()
    ):  # GPUs without (emulated) bf16 support
        dtype = torch.float16

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=dtype, device_map=device, low_cpu_mem_usage=True
    ).eval()

    # Fixed, seeded subset of the validation split, identical for every model.
    ds = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="validation")
    # A fixed permutation: the first n questions form the subset, so subsets are nested across n.
    idx = np.sort(np.random.RandomState(1234).permutation(len(ds))[: args.n])
    ds = ds.select(idx.tolist())

    t0 = time.time()
    # Stop tokens: union of every end-of-sequence marker the model or tokenizer may emit.
    eos_ids = model.generation_config.eos_token_id
    stop_ids = set(eos_ids if isinstance(eos_ids, list) else [eos_ids]) | {
        tok.eos_token_id,
        tok.pad_token_id,
    }
    for t in ("<|im_end|>", "<|endoftext|>"):
        if t in tok.get_vocab():
            stop_ids.add(tok.convert_tokens_to_ids(t))
    stop_ids = sorted(i for i in stop_ids if i is not None)
    # Disable the repetition penalty that Qwen's generation_config sets by default (1.1):
    # we want the model's own distribution, so greedy = argmax and samples = plain temperature.
    common = dict(
        eos_token_id=stop_ids,
        pad_token_id=tok.pad_token_id,
        repetition_penalty=1.0,
        max_new_tokens=args.max_new_tokens,
    )

    n_layers, d = model.config.num_hidden_layers + 1, model.config.hidden_size
    H_prompt = np.lib.format.open_memmap(
        os.path.join(args.out, "H_prompt.npy"),
        mode="w+",
        dtype=np.float16,
        shape=(len(ds), n_layers, d),
    )
    H_answer = np.lib.format.open_memmap(
        os.path.join(args.out, "H_answer.npy"),
        mode="w+",
        dtype=np.float16,
        shape=(len(ds), n_layers, d),
    )
    with open(os.path.join(args.out, "records.jsonl"), "w") as record_file:
        for start in range(0, len(ds), args.batch):
            records = []
            batch = ds.select(range(start, min(start + args.batch, len(ds))))
            prompts = [build_prompt(tok, q) for q in batch["question"]]
            enc = tok(prompts, return_tensors="pt", padding=True).to(device)
            prompt_length = enc["input_ids"].shape[1]

            with torch.no_grad():
                greedy = model.generate(
                    **enc,
                    do_sample=False,
                    output_logits=True,
                    return_dict_in_generate=True,
                    **common,
                )
                s = model.generate(
                    **enc,
                    do_sample=True,
                    temperature=args.temperature,
                    top_p=1.0,
                    top_k=0,
                    num_return_sequences=args.k,
                    **common,
                )

            gen = greedy.sequences[:, prompt_length:].clone()
            # Process raw logits one step at a time to avoid stacking the full vocabulary across time.
            lp_steps, ent_steps = [], []
            for t, sc in enumerate(greedy.logits):
                lp = torch.log_softmax(sc.float(), -1)
                lp_steps.append(lp.gather(-1, gen[:, t : t + 1]).squeeze(-1))
                ent_steps.append(torch.special.entr(lp.exp()).sum(-1))
                del lp
            tok_lp, tok_ent = torch.stack(lp_steps, 1), torch.stack(ent_steps, 1)
            del greedy

            samples = tok.batch_decode(s[:, prompt_length:], skip_special_tokens=True)
            for i in range(len(batch)):
                ids = gen[i].tolist()
                n_ans, truncated = len(ids), True
                for j, t in enumerate(ids):
                    if t in stop_ids:
                        n_ans, truncated = j, False
                        break
                empty = n_ans == 0
                n_ans = max(n_ans, 1)  # empty answers are flagged and excluded downstream
                ans = tok.decode(ids[:n_ans], skip_special_tokens=True)
                lp = tok_lp[i, :n_ans].cpu().numpy()
                en = tok_ent[i, :n_ans].cpu().numpy()
                records.append(
                    {
                        "qid": batch[i]["question_id"],
                        "question": batch[i]["question"],
                        "aliases": batch[i]["answer"]["aliases"],
                        "normalized_aliases": batch[i]["answer"]["normalized_aliases"],
                        "truncated": bool(truncated),
                        "empty": bool(empty),
                        "greedy": ans.strip(),
                        "samples": [x.strip() for x in samples[i * args.k : (i + 1) * args.k]],
                        "n_tokens": int(n_ans),
                        "mean_logprob": float(lp.mean()),
                        "min_logprob": float(lp.min()),
                        "sum_logprob": float(lp.sum()),
                        "mean_entropy": float(en.mean()),
                        "max_entropy": float(en.max()),
                    }
                )

            # Strip left padding before indexing the last prompt and answer tokens.
            for i in range(len(batch)):
                n_ans = records[i]["n_tokens"]
                row = enc["input_ids"][i][enc["attention_mask"][i].bool()]
                full = torch.cat([row, gen[i, :n_ans]]).unsqueeze(0)
                with torch.no_grad():
                    out = model(full, output_hidden_states=True)
                hs = torch.stack(out.hidden_states, 0)[:, 0]  # L+1, T, d
                p_last = row.shape[0] - 1
                H_prompt[start + i] = hs[:, p_last].float().cpu().numpy().astype(np.float16)
                H_answer[start + i] = hs[:, -1].float().cpu().numpy().astype(np.float16)
            for r in records:
                record_file.write(json.dumps(r) + "\n")
            record_file.flush()
            H_prompt.flush()
            H_answer.flush()

            done = start + len(batch)
            elapsed = time.time() - t0
            print(
                f"{done}/{len(ds)}  {elapsed / 60:.1f} min  eta {(elapsed / done) * (len(ds) - done) / 60:.1f} min",
                flush=True,
            )

    del H_prompt, H_answer
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(
            vars(args)
            | {
                "device": device,
                "system_prompt": SYSTEM,
                "dataset": "mandarjoshi/trivia_qa rc.nocontext validation",
                "subset_seed": 1234,
                "stop_ids": stop_ids,
                "repetition_penalty": 1.0,
                "dtype": str(dtype),
            },
            f,
            indent=2,
        )
    print("saved", args.out)


if __name__ == "__main__":
    main()
