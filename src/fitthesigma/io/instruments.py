"""Instruments that send numbers as lines of text: serial ports (Arduino, multimeters, balances) and VISA.

``Instrument`` exchanges lines. ``Listener`` does it in a thread of its own and leaves the readings in a queue, so that a
slow instrument never holds up the window.
"""

from __future__ import annotations

import collections
import contextlib
import math
import queue
import re
import threading
import time
import warnings

from fitthesigma.core.errors import FitTheSigmaError

BAUD_RATES = (300, 1200, 2400, 4800, 9600, 19200, 38400, 57600, 115200, 230400, 460800, 921600)
LONGEST_LINE = 65536  # bytes without the end of a line: this is not text
MOST_FIELDS = 64


def serial_ports() -> list[tuple[str, str]]:
    """Address and description of every serial port."""
    from serial.tools import list_ports

    return [(p.device, p.description if p.description not in ("n/a", p.device) else "") for p in sorted(list_ports.comports())]


def visa_instruments() -> list[str]:
    """Addresses of the VISA instruments that answer. It takes seconds, and asks the local network."""
    with _manager() as manager:
        try:
            return [a for a in manager.list_resources("?*") if not a.startswith("ASRL")]
        except Exception as exc:  # each VISA library has errors of its own
            raise FitTheSigmaError(f"The search for instruments failed: {exc}") from exc


@contextlib.contextmanager
def _manager():
    """The VISA library of the system, if there is one, else the one in Python that comes with the app."""
    import pyvisa

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # about optional parts that are missing
        try:
            manager = pyvisa.ResourceManager()
        except Exception:
            manager = pyvisa.ResourceManager("@py")
        yield manager


class Instrument:
    """A conversation in lines of text. ``address`` is a serial port ("COM3", "/dev/ttyUSB0") or a VISA address.

    VISA addresses contain "::", as in "TCPIP::192.168.1.5::INSTR". ``socket://host:port`` is a plain network connection.
    ``baud`` only matters to serial ports; ``ending`` is added to what is written, and any line end is understood in reading.
    """

    def __init__(self, address: str, baud: int = 9600, ending: str = "\n", timeout: float = 2.0):
        self.address, self.ending, self.timeout = address.strip(), ending, timeout
        self._lines: collections.deque[bytes] = collections.deque()
        self._partial = bytearray()  # a line that is still arriving
        self._visa = "::" in self.address
        if not self.address:
            raise FitTheSigmaError("Choose an instrument first")
        try:
            if self._visa:
                with _manager() as manager:
                    self._line = manager.open_resource(self.address, open_timeout=5000)
                self._line.timeout = int(timeout * 1000)
                self._line.write_termination = ending
                self._line.encoding = "latin-1"  # any byte is a character: noise must not stop a measurement
                if self.address.upper().startswith("ASRL"):
                    self._line.baud_rate = int(baud)
                if self.address.upper().endswith("SOCKET") or self.address.upper().startswith("ASRL"):
                    self._line.read_termination = "\n"
            else:
                import serial

                self._line = serial.serial_for_url(self.address, baudrate=int(baud), timeout=0.05, write_timeout=timeout)
        except Exception as exc:  # serial, VISA and the system each have errors of their own
            raise FitTheSigmaError(f"{self.address} cannot be opened: {exc}") from exc

    def write(self, text: str) -> None:
        try:
            if self._visa:
                self._line.write(text)
            else:
                self._line.write((text + self.ending).encode("utf-8"))
        except Exception as exc:
            raise FitTheSigmaError(f"{self.address} no longer answers: {exc}") from exc

    def read(self, wait: float | None = None) -> str | None:
        """The next line that is not empty, or None if nothing arrives in time."""
        if self._visa:
            return self._read_visa()
        end = time.monotonic() + (self.timeout if wait is None else wait)
        while True:
            while self._lines:
                if text := self._lines.popleft().decode("utf-8", "replace").strip():
                    return text
            if len(self._partial) > LONGEST_LINE:
                raise FitTheSigmaError(f"{self.address} does not send lines of text. Check the speed.")
            if time.monotonic() > end:
                return None
            try:
                new = self._line.read(max(1, min(self._line.in_waiting, LONGEST_LINE)))
            except Exception as exc:
                raise FitTheSigmaError(f"{self.address} no longer answers: {exc}") from exc
            if b"\n" in new or b"\r" in new:
                *whole, rest = re.split(rb"[\r\n]+", bytes(self._partial) + new)
                self._lines.extend(whole)
                self._partial = bytearray(rest)
            else:
                self._partial += new

    def _read_visa(self) -> str | None:
        import pyvisa

        try:
            return self._line.read().strip() or None
        except pyvisa.errors.VisaIOError as exc:
            if exc.error_code == pyvisa.constants.StatusCode.error_timeout:
                return None
            raise FitTheSigmaError(f"{self.address} no longer answers: {exc}") from exc
        except Exception as exc:
            raise FitTheSigmaError(f"{self.address} no longer answers: {exc}") from exc

    def ask(self, question: str) -> str | None:
        """Write a line and read the answer. What arrived before the question is thrown away."""
        if not self._visa:
            self._lines.clear()
            self._partial.clear()
            with contextlib.suppress(Exception):
                self._line.reset_input_buffer()
        self.write(question)
        return self.read()

    def close(self) -> None:
        with contextlib.suppress(Exception):
            self._line.close()

    def __enter__(self) -> Instrument:
        return self

    def __exit__(self, *_) -> None:
        self.close()

    def __repr__(self) -> str:
        return f"<instrument {self.address}>"


_FIELD = re.compile(r"(?:([^=:]*)[=:])?\s*([-+]?(?:\d+(?:[.,]\d*)?|[.,]\d+)(?:e[-+]?\d+)?|nan|[-+]?inf)\s*([^\d\s.,+-][^\d]*)?", re.I)


class Fields:
    """Finds the numbers in lines such as "1.5, 2", "T=23.5 C; RH=40 %" or "+1.0E-3".

    The first line with numbers decides where they are. Later ones are read in the same places, and what is missing or is
    not a number becomes nan: a fault of one sensor cannot move the values of the others to another column.
    """

    def __init__(self):
        self.places: list[int] = []
        self.names: list[str] = []
        self._header: list[str] = []

    @staticmethod
    def split(line: str) -> list[str]:
        line = re.sub(r"\s*([=:])\s*", r"\1", line.strip())
        if re.search(r"[;\t]", line):
            return [p.strip() for p in re.split(r"[;\t]", line)]
        return [p.strip() for p in line.split(",")] if "," in line else line.split()

    def read(self, line: str) -> list[float] | None:
        """The numbers of a line; None if there are none."""
        parts = self.split(line)[: 4 * MOST_FIELDS]
        found = [_FIELD.fullmatch(p) for p in parts]
        if not self.places:
            places = [i for i, m in enumerate(found) if m][:MOST_FIELDS]
            if not places:
                self._header = parts  # perhaps the names of the columns
                return None
            self.places = places
            header = self._header if len(self._header) == len(parts) else [""] * len(parts)
            self.names = [(found[i].group(1) or header[i]).strip()[:60] for i in places]
        values = [float(found[i].group(2).replace(",", ".")) if i < len(found) and found[i] else math.nan for i in self.places]
        return values if any(math.isfinite(v) for v in values) else None


class Listener(threading.Thread):
    """Reads an instrument until it is stopped. Each reading goes in ``readings`` as (seconds from the start, values).

    With a ``question`` the instrument is asked every ``interval`` seconds; without it, it sends by itself.
    """

    def __init__(self, address: str, baud: int = 9600, ending: str = "\n", question: str = "", interval: float = 1.0):
        super().__init__(daemon=True, name="instrument")
        self.settings = address, baud, ending
        self.question, self.interval = question.strip(), max(float(interval), 0.0)
        self.readings: queue.SimpleQueue[tuple[float, list[float]]] = queue.SimpleQueue()
        self.fields = Fields()
        self.problem: FitTheSigmaError | None = None  # why it ended, if it was not stopped
        self.unread = ""  # the last line without numbers
        self._stop_now = threading.Event()

    def stop(self) -> None:
        self._stop_now.set()

    def run(self) -> None:
        try:
            with Instrument(*self.settings) as instrument:
                self._listen(instrument)
        except FitTheSigmaError as exc:
            self.problem = exc
        except Exception as exc:  # whatever happens here must reach the window
            self.problem = FitTheSigmaError(f"{self.settings[0]} no longer answers: {exc}")

    def _listen(self, instrument: Instrument) -> None:
        start, turn, partial = time.monotonic(), 0, not self.question
        while not self._stop_now.is_set():
            if self.question:
                if self._stop_now.wait(max(start + turn * self.interval - time.monotonic(), 0)):
                    return
                text = instrument.ask(self.question)
                passed = (time.monotonic() - start) / self.interval if self.interval else 0
                turn = max(turn + 1, math.ceil(passed))  # an answer that took too long skips turns, it does not delay them
            else:
                text = instrument.read(0.2)
            now = time.monotonic() - start
            if text is None:
                continue
            if partial and any(c.isdigit() for c in text):  # the first line may have lost its beginning: 23.5 read as 3.5
                partial = False
                continue
            values = self.fields.read(text)
            if values is None:
                self.unread = text[:80]
            else:
                self.readings.put((now, values))
