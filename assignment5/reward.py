"""Pure-Python reward for raw model continuations (no torch needed at API import)."""
START_MARKER = "Answer:"
END_MARKER = "[END]"

def format_reward(completion: str) -> float:
    """Return reward in [0,1]: 0.4 prefix + 0.4 suffix + 0.2 content."""
    candidate = completion.strip()
    starts = candidate.startswith(START_MARKER)
    ends = candidate.endswith(END_MARKER)
    reward = 0.4 * starts + 0.4 * ends
    body = candidate.removeprefix(START_MARKER).removesuffix(END_MARKER)
    if len(body.split()) >= 3:
        reward += 0.2
    return float(reward)
