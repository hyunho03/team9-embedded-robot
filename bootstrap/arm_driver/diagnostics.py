"""Optional JSONL trace with no file I/O on the control thread."""

import json
from queue import Empty, Full, Queue
import sys
from threading import Event, Thread
import time


class DriverDiagnostics:
    def __init__(self, path):
        self._stream = path.open("x", encoding="utf-8")
        self._queue = Queue(maxsize=256)
        self._stop = Event()
        self._failed = Event()
        self._sequence = 0
        self._dropped = 0
        self._thread = Thread(target=self._write, name="arm-diagnostics", daemon=True)
        self._thread.start()

    def emit(self, event, **values):
        if self._failed.is_set():
            return
        self._sequence += 1
        row = dict(event=event, schema="arm_driver_diagnostics_v1",
                   sequence=self._sequence, monotonic_ns=time.monotonic_ns(), **values)
        try:
            self._queue.put_nowait(row)
        except Full:
            self._dropped += 1

    def _write(self):
        try:
            with self._stream:
                while not (self._stop.is_set() and self._queue.empty()):
                    try:
                        row = self._queue.get(timeout=.1)
                    except Empty:
                        continue
                    self._stream.write(json.dumps(row, allow_nan=False) + "\n")
                    self._stream.flush()
                self._stream.write(json.dumps(dict(event="end", schema="arm_driver_diagnostics_v1",
                                                   dropped=self._dropped,
                                                   total=self._sequence)) + "\n")
        except (OSError, TypeError, ValueError) as exc:
            self._failed.set()
            print(f"Arm diagnostics stopped: {exc}", file=sys.stderr, flush=True)

    def close(self):
        self._stop.set()
        self._thread.join(timeout=1.)
        if self._thread.is_alive():
            print("Arm diagnostics did not flush before shutdown", file=sys.stderr, flush=True)
