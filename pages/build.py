# SPDX-License-Identifier: LGPL-3.0-or-later
"""Build a self-contained, path-independent GitHub Pages site in dist/pages."""

import json
import re
from html import escape
from html.parser import HTMLParser
from pathlib import Path
from shutil import copyfile
from urllib.parse import unquote, urlsplit

from markdown_it import MarkdownIt
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import get_lexer_by_name

from figure import IMAGE, diagrams

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DOCS = ROOT / "docs"
OUT = ROOT / "dist/pages"
REPO = "https://github.com/shizuo-kaji/CubicalRipser"
CHAPTERS = {
    "manual": "Overview",
    "installation": "Installation",
    "python-api": "Python API",
    "cli": "Command line",
    "c-api": "C API",
    "io": "Input and output",
    "concepts": "Concepts",
    "cycles": "Representative cycles",
    "zigzag": "Zigzag persistence",
    "analysis": "Plots and features",
    "torch": "PyTorch",
    "benchmarks": "Benchmarks",
    "experiments": "Reproduce results",
    "related-software": "Related software",
    "release-notes": "Release notes",
}
SOURCES = {name: DOCS / f"{name}.md" for name in CHAPTERS}
SOURCES["manual"] = DOCS / "README.md"
SOURCES["experiments"] = ROOT / "demo/benchmarks/README.md"
LOCAL_PAGES = {path: name + ".html" for name, path in SOURCES.items()}
LOCAL_PAGES[ROOT / "README.md"] = "index.html"


def code_block(source, lang):
    lang = lang or "text"
    lexer = get_lexer_by_name("text" if lang == "csv" else lang)
    code = highlight(source, lexer, HtmlFormatter(nowrap=True)).rstrip("\n")
    label = {"python": "Python", "c": "C", "bash": "Shell", "bat": "Windows",
             "csv": "CSV", "text": "Text", "bibtex": "BibTeX"}.get(lang, lang)
    return (f'<div class="listing"><div class="listing-head">{escape(label)}'
            '<button class="copy" type="button">Copy</button></div>'
            f'<pre tabindex="0"><code>{code}</code></pre></div>\n')


MD = MarkdownIt("commonmark", {"html": False}).enable("table")
MD.renderer.rules["fence"] = lambda tokens, i, *_: code_block(tokens[i].content, tokens[i].info)


def chapter_link(source, href):
    url = urlsplit(href)
    if url.scheme or url.netloc or not url.path:
        return href
    target = (source.parent / unquote(url.path)).resolve()
    rel = target.relative_to(ROOT).as_posix()
    if not target.exists():
        raise ValueError(f"{source.name}: missing repository path {rel}")
    page = LOCAL_PAGES.get(target)
    if page is None:
        kind = "tree" if target.is_dir() else "blob"
        page = f"{REPO}/{kind}/main/{rel}"
    return url._replace(path=page).geturl()


def manual(name, search):
    path = SOURCES[name]
    tokens = MD.parse(path.read_text(encoding="utf-8"))
    toc = []
    ids = set()
    for i, token in enumerate(tokens):
        if token.type == "heading_open":
            heading = tokens[i + 1].content.replace("`", "")
            slug = re.sub(r"[^\w -]", "", heading.lower()).replace(" ", "-")
            if slug in ids:
                raise ValueError(f"Duplicate heading in {path}: {heading}")
            ids.add(slug)
            token.attrSet("id", slug)
            if token.tag == "h1":
                title = heading
                anchor = f"{name}.html"
            else:
                anchor = f"{name}.html#{slug}"
                if token.tag == "h2":
                    toc.append(f'<a href="#{slug}">{escape(heading)}</a>')
            search.append([anchor, CHAPTERS[name], heading, ""])
        if token.type == "fence":
            # Include API names and flags even when they only appear in code.
            search[-1][3] += token.content
        if token.type == "inline":
            for child in token.children:
                if child.type == "link_open":
                    child.attrSet("href", chapter_link(path, child.attrGet("href")))
                if child.type in ("text", "code_inline"):
                    search[-1][3] += child.content + " "
    article = MD.renderer.render(tokens, MD.options, {})
    article = article.replace("<table>", '<div class="table-scroll" tabindex="0"><table>')
    article = article.replace("</table>", "</table></div>")
    links = []
    for key, label in CHAPTERS.items():
        current = ' aria-current="page"' if key == name else ""
        links.append(f'<a href="{key}.html"{current}>{label}</a>')
    content = (HERE / "manual.html").read_text(encoding="utf-8").format(
        chapters="\n".join(links), chapter=CHAPTERS[name], article=article,
        toc='<h2>On this page</h2>' + "".join(toc) if toc else "")
    return title, content


class Links(HTMLParser):
    """Index one generated page. Every image has a single source per media query."""

    def __init__(self, page):
        super().__init__()
        self.ids = set()
        self.links = []
        self.page = page

    def handle_starttag(self, tag, attrs):
        for key, value in attrs:
            if key == "id":
                if value in self.ids:
                    raise ValueError(f"{self.page}: duplicate id {value}")
                self.ids.add(value)
            if key in ("src", "href", "srcset"):
                url = urlsplit(value)
                if not url.scheme and not url.netloc:
                    self.links.append(url)


def check_links(pages):
    for name, page in pages.items():
        for link in page.links:
            target = unquote(link.path) or name
            if target not in pages and not (OUT / target).is_file():
                raise ValueError(f"{name}: missing file {target}")
            if link.fragment and unquote(link.fragment) not in pages[target].ids:
                raise ValueError(f"{name}: missing anchor {link.geturl()}")
    return sum(len(page.links) for page in pages.values())


def build():
    (OUT / "images").mkdir(parents=True, exist_ok=True)
    for filename, svg in diagrams().items():
        if (DOCS / "images" / filename).read_text(encoding="utf-8") != svg:
            raise SystemExit(f"{filename} is stale. Run python pages/figure.py.")
    for filename in ("overview.svg", "loop.svg", "loop-mobile.svg", "pipeline.svg", "pipeline-mobile.svg"):
        copyfile(DOCS / "images" / filename, OUT / "images" / filename)
    for filename in ("site.css", "site.js", "explorer.js", "dice.js", "diagram.js", "mark.svg"):
        copyfile(HERE / filename, OUT / filename)
    shell = (HERE / "shell.html").read_text(encoding="utf-8")
    readme = MD.parse((ROOT / "README.md").read_text(encoding="utf-8"))
    examples = (t.content for t in readme if t.type == "fence" and t.info == "python")
    example, gradient = next(examples), next(examples)
    citation = next(t.content for t in readme if t.type == "fence" and t.info == "bibtex")
    pairs = json.loads((HERE / "bonsai.json").read_text(encoding="utf-8"))
    totals = {key: sum(n for b, d, n in rows) for key, rows in pairs.items()}
    maximum = max(d - b for rows in pairs.values() for b, d, _ in rows)
    home = (HERE / "index.html").read_text(encoding="utf-8").format(
        image=json.dumps(IMAGE, separators=(",", ":")),
        pairs=json.dumps(pairs, separators=(",", ":")), totals=totals, maximum=maximum,
        gradient=code_block(gradient, "python"),
        dice=code_block((ROOT / "demo/dice.py").read_text(encoding="utf-8"), "python"),
        example=code_block(example, "python"), citation=code_block(citation, "bibtex"))
    search, pages = [], {}
    for name in ("index", *CHAPTERS):
        if name == "index":
            title = "CubicalRipser · Persistent homology on grids"
            content = home
            description = ("Compute persistent homology of time series, images and 3D/4D "
                           "volumes. Explore a loop, then reproduce it with Python.")
        else:
            title, content = manual(name, search)
            description = title + ". CubicalRipser documentation for Python and native tools."
            title += " · CubicalRipser"
        html = shell.format(title=escape(title), description=escape(description),
                            content=content, page=name, repo=REPO)
        filename = f"{name}.html"
        (OUT / filename).write_text(html, encoding="utf-8")
        pages[filename] = Links(filename)
        pages[filename].feed(html)
    data = json.dumps(search, ensure_ascii=False, separators=(",", ":"))
    (OUT / "search-index.js").write_text("window.manualIndex = " + data + ";\n", encoding="utf-8")
    count = check_links(pages)
    print(f"Wrote {len(pages)} pages and {len(search)} search entries to {OUT}")
    print(f"Checked {count} local links and asset references.")


if __name__ == "__main__":
    build()
