"""Assignment 5: supervised GPT-2 QA fine-tuning followed by true RL post-training.

Module 9: SFT on ranked Nectar answers (or a tiny labeled demo dataset).
Module 11: sampled policy-gradient REINFORCE with frozen reference and KL cost.
Run: python -m assignment5.train --stage all --dataset nectar
"""
import argparse
import json
import random
from pathlib import Path

import torch
from assignment5.reward import START_MARKER, END_MARKER, format_reward
from assignment5.rl_core import completion_log_probability, completion_mask, reinforce_loss
from assignment5.data import load_nectar

MODEL_ID = "openai-community/gpt2"
HELD_OUT = [
    "What is gradient descent?",
    "Why should we split data into training and validation sets?",
    "What does regularization do?",
    "What is a neural network?",
    "Why is data normalization useful?",
    "What is overfitting?",
    "What is a probability distribution?",
    "What is supervised learning?",
    "How does cross-validation work?",
    "What is a loss function?"
]

def load_qa(dataset, limit, seed):
    """Load question-answer pairs from Nectar, preferring smallest answer rank."""
    if dataset == "demo":
        rows = json.loads(Path(__file__).with_name("qa_examples.json").read_text())
        random.Random(seed).shuffle(rows)
        return rows[:limit]
    if dataset != "nectar":
        raise ValueError("dataset must be demo or nectar")
    from datasets import load_dataset
    stream = load_dataset("berkeley-nest/Nectar", split="train", streaming=True)
    rows = []
    for item in stream:
        prompt = str(item.get("prompt") or "").strip()
        answers = [x for x in (item.get("answers") or []) if isinstance(x, dict) and x.get("answer")]
        if prompt and answers:
            best = min(answers, key=lambda x: float(x.get("rank", 999)))
            rows.append({"question": prompt, "answer": str(best["answer"]).strip()})
        if len(rows) >= limit:
            break
    if not rows:
        raise RuntimeError("No usable Nectar question-answer rows were found")
    return rows

def prompt_for(question):
    """Use identical question context for training and deployment."""
    return f"Question: {question.strip()}\nResponse:\n"

def completion_for(answer):
    """Supervised target, never a postprocessing wrapper at inference."""
    return answer.strip()

def model_and_tokenizer(source, device):
    """Load a pretrained or previously saved Hugging Face causal language model."""
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tokenizer = AutoTokenizer.from_pretrained(source)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(source).to(device)
    model.config.pad_token_id = tokenizer.pad_token_id
    return model, tokenizer

def supervised_train(model, tokenizer, data, device, steps, lr, max_tokens, format_share):
    """Causal LM loss masks question prompt; only answer tokens are trained."""
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    losses = []
    for index in range(steps):
        item = data[index % len(data)]
        question_ids = tokenizer.encode(prompt_for(item["question"]), add_special_tokens=False)[:max_tokens//2]
        answer = completion_for(item["answer"])
        if random.random() < format_share:
            answer = f"{START_MARKER} {answer} {END_MARKER}"
        answer_ids = tokenizer.encode(answer, add_special_tokens=False)
        answer_ids = answer_ids[:max_tokens-len(question_ids)-1] + [tokenizer.eos_token_id]
        ids = torch.tensor([question_ids + answer_ids], device=device)
        labels = torch.tensor([[-100]*len(question_ids) + answer_ids], device=device)
        optimizer.zero_grad(set_to_none=True)
        loss = model(input_ids=ids, labels=labels).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.detach()))
        if index == 0 or (index+1) % 10 == 0 or index+1 == steps:
            print(f"SFT {index+1}/{steps}: loss {losses[-1]:.4f}", flush=True)
    return losses

def generate_raw(model, tokenizer, question, device, max_input, max_new, sample=False):
    """Sample or greedily decode raw tokens, without forcing the target format."""
    ids = tokenizer(prompt_for(question), return_tensors="pt", truncation=True,
                    max_length=max_input)["input_ids"].to(device)
    params = dict(input_ids=ids, max_new_tokens=max_new, do_sample=sample,
                  pad_token_id=tokenizer.eos_token_id)
    if sample:
        params.update(top_p=1.0, top_k=0, temperature=1.0)
    model.eval()
    with torch.no_grad():
        sequence = model.generate(**params)
    raw = tokenizer.decode(sequence[0, ids.shape[1]:], skip_special_tokens=True)
    return sequence.detach(), ids.shape[1], raw

def evaluate(model, tokenizer, questions, device, max_input, max_new):
    """Compare actual raw text on held-out questions, no format injection."""
    samples = []
    for question in questions:
        _, _, response = generate_raw(model, tokenizer, question, device, max_input, max_new)
        samples.append(dict(question=question, raw_completion=response,
                            reward=format_reward(response)))
    return dict(mean_reward=sum(x["reward"] for x in samples)/len(samples),
                full_format_rate=sum(x["reward"] >= 0.999 for x in samples)/len(samples),
                samples=samples)

def exploration_reward(text):
    """Dense training-only shaping; evaluation still uses format_reward."""
    candidate = text.strip()
    prefix = max(i for i in range(len(START_MARKER)+1)
                 if candidate.startswith(START_MARKER[:i]))
    suffix = max(i for i in range(len(END_MARKER)+1)
                 if candidate.endswith(END_MARKER[:i]))
    return format_reward(text) + 0.3 * prefix / len(START_MARKER) + 0.3 * suffix / len(END_MARKER)

def post_train(policy, reference, tokenizer, questions, device, steps, lr,
               kl_weight, max_input, max_new):
    reference.eval()
    policy.eval()
    optimizer = torch.optim.AdamW(policy.parameters(), lr=lr)
    history = []
    for index in range(steps):
        question = random.choice(questions)
        prompt = tokenizer(prompt_for(question), return_tensors="pt", truncation=True,
                           max_length=max_input).to(device)
        length = prompt["input_ids"].shape[1]
        with torch.no_grad():
            tokens = policy.generate(**prompt, max_new_tokens=max_new, do_sample=True,
                top_k=0, top_p=1.0, temperature=1.0, num_return_sequences=8,
                pad_token_id=tokenizer.eos_token_id)
        texts = tokenizer.batch_decode(tokens[:, length:], skip_special_tokens=True)
        rewards = torch.tensor([exploration_reward(t) for t in texts], device=device)
        mask = completion_mask(tokens[:, length:], tokenizer.eos_token_id)
        logp = completion_log_probability(policy, tokens, length, mask)
        with torch.no_grad():
            ref = completion_log_probability(reference, tokens, length, mask)
        loss = reinforce_loss(logp, ref, rewards, kl_weight)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        optimizer.step()
        history.append(sum(format_reward(t) for t in texts) / len(texts))
        if (index+1) % 10 == 0:
            print(f"RL {index+1}/{steps}: mean reward {history[-1]:.3f}", flush=True)
    return history

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["sft","rl","all","evaluate"], default="all")
    parser.add_argument("--dataset", choices=["nectar","demo"], default="nectar")
    parser.add_argument("--base-model", default=MODEL_ID)
    parser.add_argument("--sft-dir", default="assignment5/checkpoints/sft")
    parser.add_argument("--rl-dir", default="assignment5/checkpoints/rl")
    parser.add_argument("--examples", type=int, default=400)
    parser.add_argument("--format-share", type=float, default=0.0)
    parser.add_argument("--test-examples", type=int, default=20)
    parser.add_argument("--sft-steps", type=int, default=400)
    parser.add_argument("--rl-steps", type=int, default=500)
    parser.add_argument("--sft-lr", type=float, default=5e-5)
    parser.add_argument("--rl-lr", type=float, default=5e-5)
    parser.add_argument("--kl-weight", type=float, default=0.005)
    parser.add_argument("--max-input", type=int, default=128)
    parser.add_argument("--max-new", type=int, default=64)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.examples, args.sft_steps, args.rl_steps) < 1:
        parser.error("examples and training steps must be positive")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else
                          "mps" if hasattr(torch.backends,"mps") and torch.backends.mps.is_available()
                          else "cpu")
    print("Using device", device)
    sft_dir, rl_dir = Path(args.sft_dir), Path(args.rl_dir)
    data, held_out = load_nectar(args.examples, args.test_examples, args.seed) if args.dataset == "nectar" else (load_qa(args.dataset, args.examples, args.seed), [{"question": q} for q in HELD_OUT])
    test_questions = [r["question"] for r in held_out]
    if args.stage in ("sft","all"):
        policy, tokenizer = model_and_tokenizer(args.base_model, device)
        losses = supervised_train(policy, tokenizer, data, device,
                                  args.sft_steps, args.sft_lr, args.max_tokens, args.format_share)
        sft_dir.mkdir(parents=True, exist_ok=True)
        policy.save_pretrained(sft_dir)
        (sft_dir/"training_config.json").write_text(json.dumps(vars(args), indent=2))
        tokenizer.save_pretrained(sft_dir)
        (sft_dir/"sft_loss.json").write_text(json.dumps(losses))
        if args.stage == "sft":
            print("Saved supervised checkpoint:", sft_dir)
            return
    else:
        if not (sft_dir/"config.json").exists():
            raise FileNotFoundError(f"Module 9 fine-tuned checkpoint missing: {sft_dir}")
        policy, tokenizer = model_and_tokenizer(str(sft_dir), device)
    if args.stage == "evaluate":
        print(json.dumps(evaluate(policy, tokenizer, test_questions, device,
                                  args.max_input, args.max_new), indent=2))
        return
    questions = [r["question"] for r in data]
    before = evaluate(policy, tokenizer, test_questions, device, args.max_input, args.max_new)
    reference, _ = model_and_tokenizer(str(sft_dir), device)
    history = post_train(policy, reference, tokenizer, questions, device,
                         args.rl_steps, args.rl_lr, args.kl_weight,
                         args.max_input, args.max_new)
    after = evaluate(policy, tokenizer, test_questions, device, args.max_input, args.max_new)
    rl_dir.mkdir(parents=True, exist_ok=True)
    policy.half().save_pretrained(rl_dir)
    tokenizer.save_pretrained(rl_dir)
    (rl_dir/"metrics.json").write_text(json.dumps(
        {"configuration":vars(args),"before":before,"after":after,"rl_history":history},
        indent=2), encoding="utf-8")
    print(f"Reward: {before['mean_reward']:.3f} -> {after['mean_reward']:.3f}")
    print(f"Full format rate: {before['full_format_rate']:.1%} -> {after['full_format_rate']:.1%}")
    print("Saved checkpoint and evaluation to", rl_dir)

if __name__ == "__main__":
    main()
