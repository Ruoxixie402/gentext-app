"""Optional GPT-2/RL inference endpoint. No model is fabricated at runtime."""
import os
from functools import lru_cache
from pathlib import Path
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from assignment5.reward import format_reward

router = APIRouter(tags=["assignment5"])

class LLMRequest(BaseModel):
    """User question and maximum number of new tokens."""
    start_word: str = Field(..., min_length=1)
    length: int = Field(default=48, ge=1, le=128)

@lru_cache(maxsize=1)
def load_rl_checkpoint():
    """Load actual saved post-trained checkpoint; never train on API requests."""
    directory = Path(os.environ.get("ASSIGNMENT5_MODEL_DIR", "assignment5/checkpoints/rl"))
    if not (directory / "config.json").is_file():
        raise FileNotFoundError(f"No trained RL checkpoint at {directory}")
    try:
        from transformers import AutoTokenizer, AutoModelForCausalLM
    except ImportError as error:
        raise RuntimeError("Install assignment5/requirements-training.txt") from error
    tokenizer = AutoTokenizer.from_pretrained(directory)
    model = AutoModelForCausalLM.from_pretrained(directory, torch_dtype=__import__('torch').float32).eval()
    return model, tokenizer

@router.post("/generate_with_llm")
def generate_with_llm(request: LLMRequest):
    """Return raw fine-tuned model completion and actual format reward."""
    if not request.start_word.strip():
        raise HTTPException(status_code=400, detail="start_word cannot be blank")
    try:
        model, tokenizer = load_rl_checkpoint()
    except (FileNotFoundError, RuntimeError) as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    import torch
    prompt = f"Question: {request.start_word.strip()}\nResponse:\n"
    encoded = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=128)
    with torch.no_grad():
        ids = model.generate(**encoded, max_new_tokens=request.length, do_sample=False,
                             pad_token_id=tokenizer.eos_token_id)
    raw_completion = tokenizer.decode(ids[0, encoded["input_ids"].shape[1]:],
                                       skip_special_tokens=True)
    score = format_reward(raw_completion)
    return {"question": request.start_word, "generated_text": raw_completion, "raw_completion": raw_completion,
            "format_reward": score, "format_correct": score == 1.0}
