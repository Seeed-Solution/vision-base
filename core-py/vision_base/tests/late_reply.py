"""Test helper: requesters that only run once the reader thread is done."""
from __future__ import annotations

import threading

from vision_base import runtime_client


def consume_replies_after(reader: threading.Thread, monkeypatch) -> None:
    """Make every request created from now on look at its reply only after
    ``reader`` has ended, whatever the scheduler does."""
    class LateEvent(threading.Event):
        def wait(self, timeout=None):
            done = super().wait(timeout)
            reader.join(10)
            return done

    class LateReply(runtime_client._Reply):
        __slots__ = ()

        def __init__(self) -> None:
            super().__init__()
            self.event = LateEvent()

    monkeypatch.setattr(runtime_client, "_Reply", LateReply)
