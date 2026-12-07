"""Pure-Python reward for raw model continuations (no torch needed at API import)."""
START_MARKER = "Answer:"
END_MARKER = "[END]"

def format_reward(completion: str) -> float:
    """Return reward in [0,1]: 0.4 prefix + 0.4 suffix + 0.2 content."""
    candidate = completion.strip()
    starts = candidate.startswith(START_MARKER)
    ends = candidate.endswith(END_MARKER)
    reward = 0.4 * starts + 0.4 * ends
    if starts and ends and len(candidate[len(START_MARKER):-len(END_MARKER)].split()) >= 3:
        reward += 0.2
    return float(reward)
