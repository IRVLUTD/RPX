#!/usr/bin/env python3
"""Write llms.txt and llms-full.txt for the toolkit docs (https://llmstxt.org).

Both files are generated from mkdocs.yml's nav and the Markdown guides, so they
never drift from the published pages. Each guide is also copied next to its
HTML page as ``index.md`` so that the links in llms.txt resolve to plain
Markdown, which coding agents read more reliably than rendered HTML.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
SITE = "https://irvlutd.github.io/RPX/toolkit-docs/"

HEADER = """# RPX Toolkit

> RPX (Robot Perception X; "Same Scene, Different Story") is a real-world RGB-D benchmark for robot perception under scene change: 100 scenes captured before (Clutter), during (Interaction) and after (Clean) manipulation, plus an egocentric view, scored on six tasks (image depth, video depth, object tracking, relative camera pose, VQA, in-context VQA) with two diagnostics, phase robustness Φ and worst-phase quality 𝒥min. The `rpx-benchmark` package downloads the data, runs the paper's protocol and computes Φ and 𝒥min; you write one function that runs your model.

- Install: `pip install 'rpx-benchmark[hub,schemas]'`
- Dataset: https://huggingface.co/datasets/IRVLUTD/RPX (CC BY 4.0). Do not snapshot the whole 237 GB repository; use `rpx.download_split(task, tier)`.
- Code: https://github.com/IRVLUTD/RPX (MIT)
- Paper: https://arxiv.org/abs/2611.38184 (cite this; BibTeX in the Citation guide)
- Project page with results: https://irvlutd.github.io/RPX/
"""


def walk(nav, section=None):
    """Yield (section, title, markdown path) in nav order."""
    for item in nav:
        for title, value in item.items():
            if isinstance(value, list):
                yield from walk(value, title)
            else:
                yield section, title, value


def page_dir(md_path: str) -> str:
    """URL directory MkDocs uses for a guide (use_directory_urls: true)."""
    parent = str(Path(md_path).parent)
    return "" if parent == "." else parent + "/"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True,
                        help="built toolkit-docs directory")
    args = parser.parse_args()
    config = yaml.safe_load((ROOT / "mkdocs.yml").read_text())
    docs_dir = ROOT / config["docs_dir"]

    index, full = [HEADER], [HEADER]
    current = None
    for section, title, md_path in walk(config["nav"]):
        source = docs_dir / md_path
        text = source.read_text()
        directory = page_dir(md_path)
        target = args.output / directory / "index.md"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)
        if section != current:
            index.append(f"\n## {section}\n")
            current = section
        index.append(f"- [{title}]({SITE}{directory}index.md): {SITE}{directory}")
        full.append(f"\n\n---\n\n<!-- {SITE}{directory} -->\n\n{text.strip()}\n")

    (args.output / "llms.txt").write_text("\n".join(index) + "\n")
    (args.output / "llms-full.txt").write_text("".join(full))


if __name__ == "__main__":
    main()
