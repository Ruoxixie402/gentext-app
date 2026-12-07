"""Differentiable REINFORCE objective for a causal language model."""
import torch
from assignment5.reward import START_MARKER, END_MARKER, format_reward

def completion_log_probability(model, tokens: torch.Tensor, prompt_length: int):
    """Sum log P(completion tokens | prompt), differentiable through policy.

    tokens has shape (1, L). The first prompt_length tokens form the
    context; the remaining tokens are sampled continuation tokens.
    """
    if tokens.ndim != 2 or tokens.shape[0] != 1:
        raise ValueError("Expected one sequence of token ids with shape (1,L)")
    if not 1 <= prompt_length < tokens.shape[1]:
        raise ValueError("prompt_length must leave at least one completion token")
    logits = model(input_ids=tokens).logits
    predicted = torch.log_softmax(logits[:, prompt_length-1:-1, :], dim=-1)
    targets = tokens[:, prompt_length:]
    return predicted.gather(-1, targets.unsqueeze(-1)).squeeze(-1).sum()

def reinforce_loss(policy_logprob, reference_logprob, score: float, baseline: float, kl_weight: float):
    """Score-function loss with detached reward/advantage and reference KL.

    The sequence-level KL estimator is log(pi(a|s)) - log(pi_ref(a|s)).
    The reference is frozen, so policy gradients flow only through logpi.
    """
    if kl_weight < 0:
        raise ValueError("kl_weight cannot be negative")
    reward_with_kl = score - kl_weight * (policy_logprob.detach() - reference_logprob.detach())
    return -((reward_with_kl - baseline).detach()) * policy_logprob
