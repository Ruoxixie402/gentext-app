"""Short question-answer pairs from Nectar."""
import random
import re
SKIPPED_SOURCES = ("anthropic-hh", "lmsys", "sharegpt")
REFUSALS = ("as an ai", "i'm sorry", "i am sorry", "sorry,", "i apologize", "i cannot", "i can't")

def parse_question(prompt):
    if prompt.count("Human:") != 1:
        return None
    question = prompt.split("Human:", 1)[1].split("Assistant:", 1)[0].strip()
    if "\n" in question or not 3 <= len(question.split()) <= 40:
        return None
    return question

def first_sentence(answer):
    sentence = re.split(r"(?<=[.!?])\s+", answer.strip(), maxsplit=1)[0]
    if "\n" in sentence or not sentence.endswith((".", "!", "?")):
        return None
    if not 5 <= len(sentence.split()) <= 25 or sentence.lower().startswith(REFUSALS):
        return None
    return sentence

def to_pair(item):
    if any(name in str(item.get("source", "")).lower() for name in SKIPPED_SOURCES):
        return None
    question = parse_question(str(item.get("prompt") or ""))
    answers = [a for a in (item.get("answers") or []) if a.get("answer")]
    if not question or not answers:
        return None
    best = min(answers, key=lambda a: float(a.get("rank", 999)))
    answer = first_sentence(best["answer"])
    return {"question": question, "answer": answer} if answer else None

def load_nectar(train_size, test_size, seed=42):
    from datasets import load_dataset
    pairs, seen = [], set()
    for item in load_dataset("berkeley-nest/Nectar", split="train", streaming=True):
        pair = to_pair(item)
        if pair and pair["question"] not in seen:
            seen.add(pair["question"])
            pairs.append(pair)
        if len(pairs) == train_size + test_size:
            break
    if len(pairs) <= test_size:
        raise RuntimeError("Too few usable Nectar examples were found")
    random.Random(seed).shuffle(pairs)
    return pairs[test_size:], pairs[:test_size]
