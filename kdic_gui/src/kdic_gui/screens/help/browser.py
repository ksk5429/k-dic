# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""The offline Help browser (T043; FR-031): bundled Markdown in a QTextBrowser, each page headed by the build's
name, version and label. Links to other local pages open inside; web links are never opened (offline, no network).

Pages come from the package data `kdic_gui/docs/` (lane DOC copies the manual build there, T044), or, in a source
checkout, from `docs/user_manual/`. A page that is not in this build says so in words.
"""
from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QUrl
from PySide6.QtGui import QTextDocument
from PySide6.QtWidgets import QHBoxLayout, QLabel, QListWidget, QTextBrowser, QVBoxLayout, QWidget

import kdic_gui

# The pages are Markdown without raw HTML: a bare <word> (a placeholder such as <lane>) is text, never a tag that
# swallows the rest of the page (audit GUIREST-1); HTML comments are taken out before the page is shown.
MARKDOWN = QTextDocument.MarkdownFeature.MarkdownDialectGitHub | QTextDocument.MarkdownFeature.MarkdownNoHTML
COMMENT = re.compile(r"<!--.*?-->", re.S)
FRONT = re.compile(r"\A---\r?\n(.*?)\r?\n---\r?\n", re.S)
FIELD = re.compile(r"^([A-Za-z][\w-]*):(.*)$")
PAGES = (("User manual", "K-DIC_User_Manual_EN.md"), ("Quick start (English)", "K-DIC_Quick_Start_EN.md"),
         ("Quick start (Korean)", "K-DIC_Quick_Start_KO.md"), ("Tutorials", "tutorials/README.md"),
         ("Tutorial: the training project", "chapters/11_training_project.md"),
         ("Tutorial: demo E5", "chapters/12_demo_e5.md"),
         ("Export dictionary", "reference/export_dictionary.md"))


@dataclass(frozen=True)
class Page:
    title: str
    path: Path


def docs_root() -> Path:
    here = Path(__file__).resolve()
    bundled = here.parents[2] / "docs"                     # kdic_gui/docs (package data)
    if (bundled / PAGES[0][1]).is_file():
        return bundled
    if getattr(sys, "frozen", False):
        return bundled
    return here.parents[5] / "docs" / "user_manual"        # the source checkout's manual


def pages(root: Path | None = None) -> list[Page]:
    root = root or docs_root()
    return [Page(title, root / rel) for title, rel in PAGES]


def _title_block(front: str) -> str:
    """A page's title block (the manual's YAML front matter, as pandoc reads it) as Markdown: the title, subtitle and
    date, then the abstract under its own title. Other fields (the language) are not prose and stay unseen."""
    fields: dict[str, str] = {}
    key = None
    for line in front.splitlines():
        m = FIELD.match(line)
        if m:
            key, value = m.group(1), m.group(2).strip()
            fields[key] = "" if value == "|" else value.strip('"')
        elif key is not None:
            fields[key] += line[2:] + "\n" if line.startswith("  ") else "\n"
    parts = [f"# {fields['title']}" if fields.get("title") else "",
             fields.get("subtitle", ""), fields.get("date", ""),
             f"## {fields['abstract-title']}" if fields.get("abstract-title") else "", fields.get("abstract", "")]
    return "\n\n".join(p.strip() for p in parts if p.strip()) + "\n\n"


def markdown_text(text: str) -> str:
    """The page as the Help tab reads it: its title block as Markdown, without its HTML comments (notes for the
    editors, never shown). Qt keeps a YAML front matter as the document's metadata only, so the manual's title and
    "About this edition" were not shown (audit GUIREST-1)."""
    m = FRONT.match(text)
    if m:
        text = _title_block(m.group(1)) + text[m.end():]
    return COMMENT.sub("", text)


def header(version: str) -> str:
    return f"{kdic_gui.RELEASE_NAME}  |  version {version}  |  {kdic_gui.LABEL}"   # read when drawn (ruling 78 (c))


def read_page(page: Page) -> str:
    if not page.path.is_file():
        return (f"# {page.title}\n\n{page.title}: not in this build yet. The manual lists what is not in this "
                f"release; this page ({page.path.name}) comes with the documentation lane.")
    return page.path.read_text(encoding="utf-8")


class HelpBrowser(QWidget):
    def __init__(self, context) -> None:
        super().__init__()
        self.setObjectName("screen_help")
        self._pages = {p.title: p for p in pages()}
        layout = QVBoxLayout(self)
        self.header = QLabel(header(context.version))
        self.header.setObjectName("help_header")
        self.header.setWordWrap(True)
        self.header.setStyleSheet("background:#fff3cd; color:#664d03; padding:4px; font-weight:bold;")
        layout.addWidget(self.header)
        body = QHBoxLayout()
        self.index = QListWidget()
        self.index.setObjectName("help_index")
        self.index.addItems(list(self._pages))
        self.index.setMaximumWidth(260)
        self.index.currentTextChanged.connect(self.open_page)
        self.view = QTextBrowser()
        self.view.setObjectName("help_text")
        self.view.setOpenLinks(False)
        self.view.setOpenExternalLinks(False)
        self.view.anchorClicked.connect(self.follow)
        body.addWidget(self.index)
        body.addWidget(self.view, 1)
        layout.addLayout(body, 1)
        self.status = QLabel("Help works offline.")
        self.status.setObjectName("help_status")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self._current: Path | None = None
        self.index.setCurrentRow(0)

    def page_titles(self) -> list[str]:
        return list(self._pages)

    def open_page(self, title: str) -> None:
        if title in self._pages:
            self._show(self._pages[title])

    def _show(self, page: Page) -> None:
        self._current = page.path
        self.view.setSearchPaths([str(page.path.parent)])
        self.view.document().setMarkdown(markdown_text(read_page(page)), MARKDOWN)
        self.status.setText(f"{page.title}: {page.path}")

    def follow(self, url: QUrl) -> None:
        if url.scheme() in ("http", "https", "ftp", "mailto"):
            self.status.setText(f"External link not opened (Help works offline): {url.toString()}")
            return
        if url.isLocalFile():
            target = Path(url.toLocalFile())
        else:
            base = self._current.parent if self._current else docs_root()
            target = (base / url.path()).resolve()
        if target.suffix.lower() == ".md":
            self._show(Page(target.stem, target))
        else:
            self.status.setText(f"Not a Help page, not opened: {target.name}")

    # ---------------------------------------------------------------- read back
    def header_text(self) -> str:
        return self.header.text()

    def body_text(self) -> str:
        return self.view.toPlainText()

    def status_text(self) -> str:
        return self.status.text()
