"""The tree with everything the project contains."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QAbstractItemView, QMenu, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget

from fitthesigma.core.model import Fit, Graph, Matrix, Note, Script, Table
from fitthesigma.i18n import tr
from fitthesigma.ui import icons, theme
from fitthesigma.ui.context import Context
from fitthesigma.ui.widgets import label, popup

GROUPS = (("tables", "Tables", "table"), ("graphs", "Graphs", "graph"), ("matrices", "Matrices", "matrix"),
          ("fits", "Fits", "fit"), ("notes", "Notes", "note"), ("scripts", "Scripts", "script"))
ICONS = {Table: "table", Graph: "graph", Matrix: "matrix", Fit: "fit", Note: "note", Script: "script"}
ID = Qt.ItemDataRole.UserRole


class Browser(QWidget):
    def __init__(self, ctx: Context):
        super().__init__()
        self.ctx = ctx
        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.setIndentation(14)
        self.tree.setEditTriggers(QAbstractItemView.EditTrigger.EditKeyPressed)
        self.tree.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.tree.setAccessibleName(tr("Project"))
        self.empty = label(tr("The project is empty. Drop a data file here, or create a table."), "muted")
        self.empty.setContentsMargins(12, 12, 12, 12)
        self.empty.setAlignment(Qt.AlignmentFlag.AlignTop)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.empty)
        layout.addWidget(self.tree)
        self.tree.itemClicked.connect(self._open)
        self.tree.itemActivated.connect(self._open)
        self.tree.itemChanged.connect(self._renamed)
        self.tree.customContextMenuRequested.connect(self._menu)
        ctx.changed.connect(self.refresh)
        ctx.selection.connect(self._follow)
        self._folded: set[str] = set()
        self._shown: list | None = None  # what the tree was made from
        self.tree.itemCollapsed.connect(lambda i: self._folded.add(i.data(0, ID)))
        self.tree.itemExpanded.connect(lambda i: self._folded.discard(i.data(0, ID)))
        self.refresh()

    def refresh(self) -> None:
        items = {i.id: i for i in self.ctx.project.items()}
        shown = [(i.id, i.name, isinstance(i, Fit) and self.ctx.session.outdated(i)) for i in items.values()]
        if shown == self._shown:  # only the contents changed; making the tree again would interrupt a renaming
            for node in self._nodes():
                if isinstance(item := items[node.data(0, ID)], Table):
                    node.setToolTip(0, self._size(item))
            return
        self._shown = shown
        self.tree.blockSignals(True)
        self.tree.clear()
        for section, title, icon in GROUPS:
            items = getattr(self.ctx.project, section)
            if not items:
                continue
            group = QTreeWidgetItem([tr(title)])
            group.setData(0, ID, section)
            group.setFlags(Qt.ItemFlag.ItemIsEnabled)
            self.tree.addTopLevelItem(group)
            for item in items:
                node = QTreeWidgetItem([item.name])
                node.setIcon(0, icons.icon(icon, theme.current.muted))
                node.setData(0, ID, item.id)
                node.setFlags(node.flags() | Qt.ItemFlag.ItemIsEditable)
                if isinstance(item, Fit) and self.ctx.session.outdated(item):
                    node.setToolTip(0, tr("The data changed after this fit. Fit again to update it."))
                    node.setForeground(0, QColor(theme.current.warning))
                elif isinstance(item, Table):
                    node.setToolTip(0, self._size(item))
                group.addChild(node)
            group.setExpanded(section not in self._folded)
        self.tree.blockSignals(False)
        self.empty.setVisible(self.tree.topLevelItemCount() == 0)
        self.tree.setVisible(self.tree.topLevelItemCount() > 0)
        self._follow()

    @staticmethod
    def _size(table: Table) -> str:
        return tr("{r} rows, {c} columns", r=table.rows, c=len(table.columns))

    def _nodes(self):
        for i in range(self.tree.topLevelItemCount()):
            group = self.tree.topLevelItem(i)
            for k in range(group.childCount()):
                yield group.child(k)

    def _follow(self) -> None:
        for node in self._nodes():
            if node.data(0, ID) == self.ctx.item_id:
                self.tree.setCurrentItem(node)
                return

    def _open(self, node) -> None:
        item = self.ctx.project.get(node.data(0, ID))
        if isinstance(item, Fit):
            for graph in self.ctx.project.graphs:
                for index, panel in enumerate(graph.panels):
                    for k, trace in enumerate(panel.traces):
                        if trace.kind == "fit" and trace.fit == item.id:
                            self.ctx.open_item.emit(graph.id)
                            self.ctx.select(item=graph.id, panel=index)
                            self.ctx.select(trace=k)
                            return
            self.ctx.open_item.emit(item.table)
        elif item is not None:
            self.ctx.open_item.emit(item.id)

    def _renamed(self, node) -> None:
        item = self.ctx.project.get(node.data(0, ID))
        if item is not None and node.text(0) != item.name:
            self.ctx.do(self.ctx.session.rename, item.name, node.text(0))
            self._shown = None  # a refused name must go away
            self.refresh()

    def rename_current(self) -> None:
        node = self.tree.currentItem()
        if node and self.ctx.project.get(node.data(0, ID)):
            self.tree.setFocus()
            self.tree.editItem(node)

    def _menu(self, position) -> None:
        node = self.tree.itemAt(position)
        item = self.ctx.project.get(node.data(0, ID)) if node else None
        if item is None:
            return
        self.tree.setCurrentItem(node)
        session, name = self.ctx.session, item.name
        menu = QMenu(self)
        menu.addAction(tr("Open"), lambda: self._open(node))
        if isinstance(item, (Table, Graph, Matrix)):
            menu.addAction(icons.icon("export"), tr("Export…"), lambda: self._export(item))
        menu.addSeparator()
        menu.addAction(tr("Rename"), self.rename_current)
        if not isinstance(item, Fit):
            menu.addAction(tr("Duplicate"), lambda: self.ctx.do(session.duplicate, name))
        menu.addAction(icons.icon("delete"), tr("Delete"), lambda: self.delete(item))
        popup(menu, self.tree.viewport().mapToGlobal(position))

    def _export(self, item) -> None:
        from fitthesigma.ui.dialogs import ExportDialog

        ExportDialog(self.ctx, item, self.window()).exec()

    def delete(self, item) -> None:
        if self.ctx.do(self.ctx.session.delete, item.name) is None and self.ctx.project.get(item.id) is None:
            self.ctx.message.emit(tr("Deleted {name}. Undo brings it back.", name=item.name), "info")
