"""Differentiable REINFORCE objective for a causal language model."""
import torch

def completion_mask(completion, eos_id):
    is_eos = (completion == eos_id).long()
    eos_before = is_eos.cumsum(dim=1) - is_eos
    return (eos_before == 0).float()

def completion_log_probability(model, tokens, prompt_length, mask):
    if not 1 <= prompt_length < tokens.shape[1]:
        raise ValueError("prompt_length must leave at least one completion token")
    logits = model(input_ids=tokens).logits[:, prompt_length - 1:-1, :]
    log_probs = torch.log_softmax(logits.float(), dim=-1)
    chosen = log_probs.gather(-1, tokens[:, prompt_length:].unsqueeze(-1)).squeeze(-1)
    return (chosen * mask).sum(dim=1)

def reinforce_loss(policy_logp, reference_logp, rewards, kl_weight):
    if kl_weight < 0:
        raise ValueError("kl_weight cannot be negative")
    returns = rewards - kl_weight * (policy_logp.detach() - reference_logp.detach())
    advantage = returns - returns.mean()
    return -(advantage * policy_logp).mean()
