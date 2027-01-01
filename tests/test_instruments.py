"""Instruments, played by a small server on this computer or by a loop that gives back what it is sent."""

import contextlib
import math
import socket
import threading
import time

import numpy as np
import pytest

from fitthesigma.core.errors import FitTheSigmaError
from fitthesigma.io.instruments import Fields, Instrument, Listener
from fitthesigma.session import Session


@contextlib.contextmanager
def server(talk):
    """An instrument on the network. ``talk`` gets the connection; returns the port."""
    listening = socket.create_server(("127.0.0.1", 0))

    def serve():
        with contextlib.suppress(OSError):
            connection, _ = listening.accept()
            with connection:
                talk(connection)

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    yield listening.getsockname()[1]
    listening.close()
    thread.join(3)


def answering(connection):
    """A voltmeter: the answer to READ? grows by one each time."""
    count = 0
    for line in connection.makefile("rb"):
        if line.strip() == b"READ?":
            count += 1
            connection.sendall(f"{count},{count / 2}\r\n".encode())


def sending(*lines):
    def talk(connection):
        time.sleep(0.4)  # what arrives while the connection is being opened is thrown away
        for line in lines:
            connection.sendall(line)
        time.sleep(0.5)
    return talk


def collect(listener, count, limit=8.0):
    listener.start()
    out, end = [], time.monotonic() + limit
    while len(out) < count and time.monotonic() < end:
        with contextlib.suppress(Exception):
            out.append(listener.readings.get(timeout=0.05))
    listener.stop()
    listener.join(3)
    return out


@pytest.mark.parametrize("line, values, names", [
    ("1.5, 2", [1.5, 2], ["", ""]),
    ("1,5; 2", [1.5, 2], ["", ""]),
    ("1.5\t-2e3", [1.5, -2000], ["", ""]),
    ("+1.234560E-03", [0.00123456], [""]),
    ("T = 23.5 C  RH = 40 %", [23.5, 40], ["T", "RH"]),
    ("T:23.5C;RH:40%", [23.5, 40], ["T", "RH"]),
    ("12:30:05 OK 7.25 V", [7.25], [""]),
])
def test_numbers_are_found_in_a_line(line, values, names):
    fields = Fields()
    assert fields.read(line) == values and fields.names == names


def test_a_faulty_sensor_does_not_move_the_others():
    fields = Fields()
    assert fields.read("t,a,b") is None
    assert fields.read("1,2,3") == [1, 2, 3] and fields.names == ["t", "a", "b"]
    for line, expected in (("2,ERR,4", [2, math.nan, 4]), ("3,5", [3, 5, math.nan]), ("4,,6,7", [4, math.nan, 6])):
        assert np.array_equal(fields.read(line), expected, equal_nan=True)
    assert fields.read("restarting") is None


def test_questions_and_answers():
    with server(answering) as port, Session.instrument(f"socket://127.0.0.1:{port}") as meter:
        assert [meter.ask("READ?"), meter.ask("READ?")] == ["1,0.5", "2,1.0"]
        meter.timeout = 0.1
        assert meter.ask("SILENCE") is None


def test_visa_instrument_on_the_network():
    with server(answering) as port, Instrument(f"TCPIP0::127.0.0.1::{port}::SOCKET", timeout=1) as meter:
        assert meter.ask("READ?") == "1,0.5"
        meter._line.timeout = 100
        assert meter.ask("SILENCE") is None


def test_a_serial_line_gives_back_what_it_is_sent():
    with Instrument("loop://", baud=115200) as line:
        line.write("42.5")
        assert line.read() == "42.5"


def test_listening_throws_away_the_first_line():
    """It can start in the middle of a number."""
    with server(sending(b"3.5\n", b"\xff\xfe\n", b"1.5\r\n2.", b"5\r\n\r\n3.5\r\n")) as port:
        readings = collect(Listener(f"socket://127.0.0.1:{port}"), 3)
    assert [v for _, v in readings] == [[1.5], [2.5], [3.5]]


def test_asking_keeps_the_pace():
    with server(answering) as port:
        readings = collect(Listener(f"socket://127.0.0.1:{port}", question="READ?", interval=0.1), 6)
    assert [v[0] for _, v in readings] == [1, 2, 3, 4, 5, 6]
    assert readings[-1][0] - readings[0][0] == pytest.approx(0.5, abs=0.15)


def test_problems_are_explained():
    with pytest.raises(FitTheSigmaError, match="cannot be opened"):
        Instrument("COM_THAT_IS_NOT_THERE")
    with pytest.raises(FitTheSigmaError, match="Choose an instrument"):
        Instrument("  ")
    listener = Listener("/dev/nothing")
    collect(listener, 1, limit=0.5)
    assert "cannot be opened" in str(listener.problem)
    with server(sending(b"7" * 70_000)) as port:
        listener = Listener(f"socket://127.0.0.1:{port}")
        collect(listener, 1, limit=3)
    assert "Check the speed" in str(listener.problem)


# rows that arrive in a table


@pytest.fixture
def sp():
    s = Session()
    s.new_table("Live", {"t (s)": [0.0], "V (V)": [1.0]})
    s.add_column("Live", "P", formula="V^2")
    return s


def test_new_rows_are_not_undo_steps(sp):
    steps, history = len(sp.project._undo), len(sp.history)
    sp.append("Live", {"t": 1.0, "V": 2.0})
    sp.append("Live", {"t": [2.0, 3.0], "V": [3.0, 4.0]})
    assert list(sp.table("Live")["P"]) == [1, 4, 9, 16]
    assert (len(sp.project._undo), len(sp.history)) == (steps, history) and sp.project.dirty


def test_undo_never_takes_measured_rows_away(sp):
    sp.column("Live", "V", unit="mV")
    sp.append("Live", {"t": 1.0, "V": 2.0})
    sp.set_cells("Live", 0, 1, [["10"]])
    sp.append("Live", {"t": 2.0, "V": 3.0})
    sp.undo()  # the cell
    assert list(sp.table("Live")["V"]) == [1, 2, 3] and list(sp.table("Live")["P"]) == [1, 4, 9]
    sp.undo()  # the unit
    sp.append("Live", {"t": 3.0, "V": 4.0})
    assert sp.project.tables[0].column("V").unit == "V"
    sp.redo()
    sp.redo()
    assert list(sp.table("Live")["V"]) == [10, 2, 3, 4] and list(sp.table("Live")["P"]) == [100, 4, 9, 16]
    for _ in range(4):
        sp.undo()
    assert sp.project.tables == []


def test_rows_inside_a_group_follow_the_group(sp):
    with pytest.raises(FitTheSigmaError), sp.group("Measure"):
        sp.append("Live", {"t": 1.0, "V": 2.0})
        sp.append("Live", {"nothing": 1.0})
    assert len(sp.table("Live")) == 1
    with sp.group("Measure"):
        sp.append("Live", {"t": 1.0, "V": 2.0})
    assert list(sp.table("Live")["P"]) == [1, 4]
    with pytest.raises(FitTheSigmaError, match="calculated"):
        sp.append("Live", {"P": 1.0})
    with pytest.raises(FitTheSigmaError, match="Only numbers"):
        sp.append("Live", {"V": "high"})


def test_other_columns_get_empty_cells(sp):
    sp.add_column("Live", "note", ["start"])
    sp.append("Live", {"V": 2.0})
    table = sp.table("Live")
    assert list(table["note"]) == ["start", ""] and np.isnan(table["t"][1])
