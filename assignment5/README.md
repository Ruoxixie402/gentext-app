# Assignment 5 — RL post-training

Open [Colab training notebook](https://colab.research.google.com/github/Ruoxixie402/gentext-app/blob/main/assignment5/train_colab.ipynb), select T4 GPU and run all. Prefer the original Module 9 checkpoint using `--stage rl --sft-dir PATH`; otherwise the notebook reconstructs GPT-2 SFT on Nectar with 20% formatted examples before RL. The batched REINFORCE stage uses eight samples, a batch baseline and KL cost. Held-out greedy evaluation and reward history are saved in metrics.json. Format reward does not measure factual accuracy.

After training, upload rl_model.zip to the GitHub release tagged assignment5-model. The root Dockerfile downloads this asset at build time.

```bash
docker build -t gentext-app .
docker run --rm -p 8000:8000 gentext-app
```

```bash
curl -f -X POST http://localhost:8000/generate_with_llm -H 'Content-Type: application/json' -d '{"start_word":"What is a neural network?","length":64}'
```

Before the release exists, build with `--build-arg DOWNLOAD_MODEL=0` and mount the actual checkpoint at /models/rl. No trained model is bundled in Git. Training and inference must be verified before claiming success.

[Theory answers](theory_answers.md)
