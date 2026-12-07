# Assignment 5 — Reinforcement Learning Post-Training

This submission addresses both the practice and theory portions of Assignment 5.

## Practice: GPT-2 SFT and RL

The selected response format is **a raw generated response that starts with "Answer:" and ends with "[END]"**, with at least three content words in between. The reward function in reward.py gives 0.4 for the beginning marker, 0.4 for the ending marker, and 0.2 for a nontrivial body; it gives full reward 1.0 only for complete compliance.

The training sequence follows the activities: first supervised fine-tuning of **openai-community/gpt2** on QA data from **berkeley-nest/Nectar** (Module 9), then **REINFORCE policy-gradient post-training** (Module 11). The frozen supervised model serves as a KL reference. Each RL step samples output tokens, evaluates their *unmodified* completion, computes a differentiable log probability for the chosen actions, and updates the weights using reward-minus-baseline and KL cost.

This is a small class demonstration and not a production RLHF pipeline. The format reward does not measure factual correctness. The model checkpoints are too large for Git and deliberately excluded from version control; the provided code creates them on execution. No model quality improvement is claimed without a run's actual metrics.

### Install

From the repository root with Python 3.12:

\`\`\`bash
python -m pip install -r assignment5/requirements-training.txt
\`\`\`

Initial model and Nectar download require a network connection. Review Nectar's dataset license/terms.

### Run full experiment

\`\`\`bash
python -m assignment5.train --stage all --dataset nectar --examples 30 --sft-steps 40 --rl-steps 60
\`\`\`

For a tiny **smoke test only**, using bundled demonstration QA rows:

\`\`\`bash
python -m assignment5.train --stage all --dataset demo --examples 6 --sft-steps 2 --rl-steps 2
\`\`\`

To use an already fine-tuned Module 9 GPT-2 model, copy a Hugging Face save_pretrained() checkpoint into assignment5/checkpoints/sft and run:

\`\`\`bash
python -m assignment5.train --stage rl --dataset nectar --examples 30 --rl-steps 60
\`\`\`

Results are written to assignment5/checkpoints/rl/metrics.json with before/after held-out raw completions, format compliance rates, reward averages and the reward trajectory. The trained model and tokenizer are in the same directory.

### FastAPI endpoint and Docker

The original API is preserved, and POST **/generate_with_llm** is added. Input:

\`\`\`json
{"start_word":"What is reinforcement learning?","length":48}
\`\`\`

The response contains raw_completion, format_reward and format_correct. The API never adds the format markers itself. If a genuine RL checkpoint is missing, the endpoint returns HTTP 503 with an explanation.

Optional dedicated Docker image:

\`\`\`bash
docker build -f assignment5/Dockerfile -t gentext-assignment5 .
docker run --rm -p 8000:8000 -v "$PWD/assignment5/checkpoints/rl:/models/rl:ro" -e ASSIGNMENT5_MODEL_DIR=/models/rl gentext-assignment5
\`\`\`

Navigate to http://localhost:8000/docs and try POST /generate_with_llm.

### Tests

Install the training requirements and test tools, then run:

\`\`\`bash
python -m pip install pytest fastapi httpx
python -m pytest tests/test_assignment5.py -q
\`\`\`

The unit tests validate the reward, token likelihood, gradient propagation, bad inputs and missing-checkpoint handling. These do **not** constitute a verified large-model training run.

### Files

- assignment5/train.py — Module 9 SFT and genuine Module 11 post-training, evaluation and saving
- assignment5/reward.py — import-safe pure-Python format reward
- assignment5/rl_core.py — log-probability and policy-gradient code
- assignment5/qa_examples.json — explicitly labeled local demo only (not Nectar)
- assignment5/theory_answers.md — all theoretical derivations
- app/assignment5_api.py — optional post-trained LLM endpoint
- tests/test_assignment5.py — no-download correctness tests
- assignment5/Dockerfile — extended Docker runtime for Transformer inference

References: https://huggingface.co/openai-community/gpt2 ; https://huggingface.co/datasets/berkeley-nest/Nectar .
