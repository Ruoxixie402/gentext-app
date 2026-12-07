# Assignment 5 — Reinforcement Learning Post-Training

## Part 1: Practice

GPT-2 is supervised fine-tuned on the Nectar question-answer dataset and post-trained using REINFORCE with a KL penalty against the frozen supervised model.

The target response format is `Answer: [response content] [END]`. The reward assigns 0.4 to the opening marker, 0.4 to the closing marker, and 0.2 to a body containing at least three words.

### Training and evaluation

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

The endpoint returns the generated response, format reward, and format compliance indicator. A trained checkpoint is required.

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
