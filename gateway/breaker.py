"""Circuit breaker: stops sending traffic to a target that keeps failing.

closed -> open after N failures in a row -> half-open after the cooldown, when one
probe request is let through. The probe closes the breaker or opens it again.
"""
import time


class CircuitBreaker:
    def __init__(self, failures: int, cooldown: float, clock=time.monotonic):
        self.max_failures, self.cooldown, self.clock = failures, cooldown, clock
        self.failures = 0
        self.open_until: float | None = None
        self.probing = False

    @property
    def state(self) -> str:
        if self.open_until is None:
            return "closed"
        return "open" if self.clock() < self.open_until else "half-open"

    def acquire(self) -> bool:
        """True if a request may go through now."""
        if self.state == "closed":
            return True
        if self.state == "open" or self.probing:
            return False
        self.probing = True
        return True

    def release(self) -> None:
        """Give up a slot without a verdict, for example when the client disconnects."""
        self.probing = False

    def success(self) -> None:
        self.failures, self.open_until, self.probing = 0, None, False

    def failure(self, retry_after: float | None = None) -> None:
        """Record a failure. A provider's Retry-After opens the breaker straight away."""
        self.failures += 1
        was_probe, self.probing = self.probing, False
        if retry_after is not None:
            self.open_until = self.clock() + retry_after
        elif was_probe or self.failures >= self.max_failures:
            self.open_until = self.clock() + self.cooldown

    def seconds_left(self) -> float:
        return max(0.0, (self.open_until or 0) - self.clock())
