"""Starting a measurement, and the bar that shows that it is going on."""

from __future__ import annotations

from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLineEdit, QToolBar, QWidget

from fitthesigma.core.numbers import format_number
from fitthesigma.i18n import tr
from fitthesigma.io import instruments
from fitthesigma.ui.context import Context
from fitthesigma.ui.dialogs import Dialog
from fitthesigma.ui.recorder import Recorder
from fitthesigma.ui.widgets import Check, Choice, NumberEdit, button, label


class MeasureBar(QToolBar):
    """Says that a measurement is going on, and stops it."""

    def __init__(self, recorder: Recorder):
        super().__init__(tr("Measurement"))
        self.recorder = recorder
        self.setObjectName("measure")
        self.setMovable(False)
        self.toggleViewAction().setVisible(False)  # it comes and goes by itself
        self.text = label(wrap=False)
        self.stop = button(tr("Stop measuring"), recorder.stop, icon="stop")
        box = QWidget()
        row = QHBoxLayout(box)
        row.setContentsMargins(6, 2, 2, 2)
        row.setSpacing(12)
        row.addWidget(self.stop)
        row.addWidget(self.text, 1)
        self.addWidget(box)
        recorder.changed.connect(self.refresh)
        self.refresh()

    def refresh(self) -> None:
        r = self.recorder
        self.setVisible(r.running)
        if r.table is None:
            self.text.setText(tr("Waiting for {address}", address=r.address))
        else:
            last = "   ".join(format_number(v, 6) for v in r.last[:6])
            self.text.setText(tr("{name}: {n} rows from {address}", name=r.table.name, n=r.rows, address=r.address) + f"   {last}")


class InstrumentDialog(Dialog):
    def __init__(self, ctx: Context, parent=None):
        super().__init__(parent, tr("Read from an instrument"), tr("Start measuring"), 480)
        self.ctx = ctx
        before = ctx.settings["instrument"]  # it comes from a file: each value may be of any kind

        def last(key: str, default):
            value = before.get(key, default)
            return value if type(value) is type(default) else default

        self.address = QComboBox()
        self.address.setEditable(True)
        self.address.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.address.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.address.setAccessibleName(tr("Instrument"))
        self.address.lineEdit().setPlaceholderText("COM3, /dev/ttyUSB0, TCPIP::192.168.1.5::INSTR")
        ports = instruments.serial_ports()
        self._offer((port, f"{port}   {text}".strip()) for port, text in ports)
        self.address.setCurrentIndex(-1)
        if last("address", ""):
            self.address.setEditText(last("address", ""))
        elif ports:
            self.address.setCurrentIndex(0)
        find = button(tr("Search"), self.search, tip=tr("Look for instruments on USB, GPIB and the local network"))
        row = QHBoxLayout()
        row.addWidget(self.address, 1)
        row.addWidget(find)
        self.baud = Choice((v, str(v)) for v in instruments.BAUD_RATES)
        self.baud.set_value(last("baud", 9600))
        self.question = QLineEdit(last("question", ""))
        self.question.setPlaceholderText(tr("None: it sends by itself"))
        self.question.setToolTip(tr("What the instrument expects before each reading, for example MEAS:VOLT?"))
        self.interval = NumberEdit(last("interval", 1.0), required=True)
        self.ending = Choice((("\n", "LF"), ("\r\n", "CR LF"), ("\r", "CR"), ("", tr("Nothing"))))
        self.ending.set_value(last("ending", "\n"))
        self.name = QLineEdit(ctx.project.unique_name(tr("Measurement")))
        self.graph = Check(tr("Plot while measuring"), last("plot", True))
        self.form.addRow(tr("Instrument"), row)
        self.form.addRow(tr("Speed (baud)"), self.baud)
        self.form.addRow(tr("Question"), self.question)
        self.form.addRow(tr("Ask every (s)"), self.interval)
        self.form.addRow(tr("End of the question"), self.ending)
        self.form.addRow(tr("Table"), self.name)
        self.form.addRow("", self.graph)
        self.insert(label(tr("Each line that arrives becomes a row: the time and the numbers found in the line."), "muted"))
        self.address.editTextChanged.connect(self._adapt)
        self.question.textChanged.connect(self._adapt)
        self._adapt()

    def _offer(self, found) -> None:
        for address, text in found:
            if self.address.findData(address) < 0:
                self.address.addItem(text, address)

    def search(self) -> None:
        typed = self.chosen()
        before = self.address.count()
        found = self.ctx.do(instruments.visa_instruments)
        if found is None:
            return
        self._offer((a, a) for a in found)
        if self.address.count() > before and not typed:
            self.address.setCurrentIndex(before)
        else:
            self.address.setEditText(typed)
        self.complain("" if found else "No other instruments were found. You can type the address.")

    def chosen(self) -> str:
        text = self.address.currentText().strip()
        index = self.address.findText(text)
        return self.address.itemData(index) if index >= 0 else text

    def _adapt(self) -> None:
        address, asks = self.chosen(), bool(self.question.text().strip())
        serial = "://" not in address and ("::" not in address or address.upper().startswith("ASRL"))
        self.form.setRowVisible(self.baud, serial)
        self.form.setRowVisible(self.interval, asks)
        self.form.setRowVisible(self.ending, asks)
        self.ok.setEnabled(bool(address))

    def accept(self):
        interval = self.interval.value()
        if interval is None or interval < 0:
            self.complain("The time between two questions must be zero or more")
            return
        values = {"address": self.chosen(), "baud": self.baud.currentData(), "question": self.question.text().strip(),
                  "interval": float(interval), "ending": self.ending.currentData(), "plot": self.graph.isChecked()}
        self.ctx.settings["instrument"] = values
        listener = instruments.Listener(*(values[k] for k in ("address", "baud", "ending", "question", "interval")))
        self.ctx.recorder.start(listener, self.name.text().strip(), values["plot"])
        super().accept()
