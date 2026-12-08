"""Queue removed boxes without reshuffling the original arrival sequence."""

from collections import deque


class CandidateScheduler:
    def __init__(self, cooldown=5):
        if type(cooldown) is not int or cooldown < 0:
            raise ValueError("cooldown must be a nonnegative integer")
        self.cooldown = cooldown
        self.pending = deque()
        self.tick = 0

    def advance(self, arrivals, visible, removed=None):
        """Keep visible candidates fixed. Fill vacancies before revealing new arrivals."""
        if visible < 1:
            raise ValueError("The visible buffer cannot be empty")
        if removed is not None and (
            removed in arrivals or any(bid == removed for _, bid in self.pending)
        ):
            raise ValueError("Removed box already queued")
        self.tick += 1
        if removed is not None:
            self.pending.append((self.tick + self.cooldown, removed))
        # Skip idle ticks at the end of the stream without inventing policy actions.
        if not arrivals and self.pending:
            self.tick = max(self.tick, self.pending[0][0])
        start = min(len(arrivals), visible if removed is not None else visible - 1)
        while start < visible and self.pending and self.pending[0][0] <= self.tick:
            arrivals.insert(start, self.pending.popleft()[1])
            start += 1
