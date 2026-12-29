"""Trusted monotonic execution budget, inherited by synchronous call boundaries."""
from contextlib import contextmanager
from contextvars import ContextVar
import time

_active = ContextVar('fcg_reference_deadline', default=None)


class DeadlineExceeded(TimeoutError):
    """The reference cannot dispatch more work within its frozen budget."""


def effective_deadline(explicit=None):
    values = [v for v in (_active.get(), explicit) if v is not None]
    return min(values) if values else None


def check():
    value = effective_deadline()
    if value is not None and time.monotonic() >= value:
        raise DeadlineExceeded('reference deadline exhausted')


def bounded_seconds(seconds):
    check()
    value = effective_deadline()
    return min(seconds, value-time.monotonic()) if value is not None else seconds


@contextmanager
def scope(expires_at):
    token = _active.set(effective_deadline(expires_at))
    try:
        yield
    finally:
        _active.reset(token)
