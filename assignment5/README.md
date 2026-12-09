# Assignment 5 — Reinforcement Learning Post-Training

## Part 1: Practice

GPT-2 is supervised fine-tuned on the Nectar question-answer dataset and post-trained using REINFORCE with a KL penalty against the frozen supervised model.

The target response format is `Answer: [response content] [END]`. The reward assigns 0.4 to the opening marker, 0.4 to the closing marker, and 0.2 to a body containing at least three words.

### Training and evaluation

Prefer the original Module 9 checkpoint. Copy its Hugging Face model and tokenizer files into `assignment5/checkpoints/sft`, then run:

```bash
python -m assignment5.train --stage rl --dataset nectar --examples 30 --rl-steps 60
```

If that checkpoint is unavailable, the following command reconstructs the Module 9 QA fine-tuning workflow before RL. This is not proof of original checkpoint provenance. SFT targets are plain answers; RL rewards the requested format.

Run from the repository root using Python 3.12:

```bash
python -m pip install -r assignment5/requirements-training.txt
python -m assignment5.train --stage all --dataset nectar --examples 30 --sft-steps 40 --rl-steps 60
```

The script saves the trained model and evaluation metrics in `assignment5/checkpoints/rl/`. Evaluation compares format compliance and average reward before and after RL training. The full training run and its results have not yet been verified.

### API and Docker

After training, run:

```bash
docker build -f assignment5/Dockerfile -t gentext-assignment5 .
docker run --rm -p 8000:8000 -v "$PWD/assignment5/checkpoints/rl:/models/rl:ro" gentext-assignment5
```

Open http://localhost:8000/docs and select `POST /generate_with_llm`.

Example request:

```json
{"start_word": "What is reinforcement learning?", "length": 48}
```

The endpoint returns `generated_text` (Module 9 compatibility), `raw_completion`, `format_reward`, and `format_correct`. A trained checkpoint is required. No format markers are injected after generation.

Verify the running container with:

```bash
curl -f http://localhost:8000/health
curl -f -X POST http://localhost:8000/generate_with_llm -H 'Content-Type: application/json' -d '{"start_word":"What is reinforcement learning?","length":48}'
```

Retain the actual response and `assignment5/checkpoints/rl/metrics.json` for submission. The checkpoint must be supplied to the instructor or recreated using the commands above; it is not included in Git. Docker startup alone does not verify inference.

### Tests

```bash
python -m pip install pytest fastapi httpx
python -m pytest tests/test_assignment5.py -q
```

## Part 2: Theory

[Reinforcement learning theory solutions](theory_answers.md)

## References

- [GPT-2](https://huggingface.co/openai-community/gpt2)
- [Nectar dataset](https://huggingface.co/datasets/berkeley-nest/Nectar)
