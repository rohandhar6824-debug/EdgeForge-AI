"""Request-local level-0 replay with incremental, full-prefix or cached suffix updates."""

from experiment import require
from generate import initial, step

POLICIES = ("guarded", "bulk", "cached")


class Verifier:
    """Own a private level-0 cache for one append-only generation.

    Supply a level-0 session and a fixed prompt. Callers never pass a native
    cache. A failed check leaves the previous checkpoint unchanged.
    """

    def __init__(self, reference, key, prompt, policy, *, advance=step):
        require(
            policy in POLICIES and 0 < len(prompt) <= 2048,
            "invalid verifier configuration",
        )
        self.reference = reference
        self.key = key
        self.prompt = tuple(prompt)
        self.policy = policy
        self.advance = advance
        self._state = initial(key)

    def check(self, history, trace=False):
        previous = self._state[0]
        ids = tuple(history)
        n = len(ids)
        require(
            len(previous) < n <= 2048
            and ids[: len(self.prompt)] == self.prompt
            and ids[: len(previous)] == previous,
            "expected an extension of this request",
        )
        state = initial(self.key) if self.policy == "bulk" else self._state
        prior = len(state[0])
        calls = 0
        # Exact incremental replay uses a prefill and one step per emitted token.
        # Cached replay submits the entire unchecked suffix in one runtime call.
        while len(state[0]) < n:
            end = n
            if self.policy == "guarded":
                end = len(state[0]) + 1 if state[0] else len(self.prompt)
            row, state = self.advance(
                self.reference, self.key, list(ids[:end]), state, trace and end == n
            )
            require(state[0] == ids[:end], "incorrect verifier checkpoint")
            calls += 1
        self._state = state
        return dict(result=row, calls=calls, processed=n - prior, reused=prior)
