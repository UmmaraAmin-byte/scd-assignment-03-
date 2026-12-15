"""Simple secret scanner (TC-33).

Usage:  python scripts/secret_scan.py --tree      scan tracked/working files
        python scripts/secret_scan.py --history   scan every commit (git log -p)
Exit code 1 if anything that looks like a key, token or password is found.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PATTERNS = {
    "assigned secret": re.compile(r"(?i)\b(api[_-]?key|secret[_-]?key|password|passwd|token)\b\s*[:=]\s*['\"]?"
                                  r"(?!\s|$|['\"]?\s*$|os\.environ|settings\.|\{|<|\[|None|\"\"|'')[A-Za-z0-9_\-+/]{12,}"),
    "private key": re.compile(r"-----BEGIN (RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    "aws key": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "github token": re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}\b"),
    "openai/anthropic key": re.compile(r"\bsk-(ant-)?[A-Za-z0-9_\-]{20,}\b"),
}
SKIP_DIRS = {".git", "data", "models", "logs", "__pycache__", ".pytest_cache", ".ruff_cache", "htmlcov"}
SKIP_SUFFIX = {".png", ".jpg", ".sqlite", ".joblib", ".gz", ".pdf", ".docx", ".zip", ".csv"}
ALLOW = ("test-key", "correct-key-123", "WRONG-key-999", "change-me")  # fake values used by tests and examples


def scan_text(text: str, where: str) -> list[str]:
    hits = []
    for lineno, line in enumerate(text.splitlines(), 1):
        if any(a in line for a in ALLOW):
            continue
        for name, pattern in PATTERNS.items():
            if pattern.search(line):
                hits.append(f"{where}:{lineno}: {name}")
    return hits


def scan_tree() -> list[str]:
    hits = []
    for path in ROOT.rglob("*"):
        if path.is_dir() or SKIP_DIRS.intersection(path.relative_to(ROOT).parts) or path.suffix in SKIP_SUFFIX:
            continue
        if path.name == ".env":  # git-ignored local secrets file is allowed to exist locally
            continue
        try:
            hits += scan_text(path.read_text(encoding="utf-8"), str(path.relative_to(ROOT)))
        except UnicodeDecodeError:
            continue
    return hits


def scan_history() -> list[str]:
    log = subprocess.run(["git", "log", "-p", "--all"], capture_output=True, text=True, cwd=ROOT, check=True).stdout
    added = "\n".join(line[1:] for line in log.splitlines() if line.startswith("+") and not line.startswith("+++"))
    tracked_env = subprocess.run(["git", "log", "--all", "--name-only", "--format="], capture_output=True,
                                 text=True, cwd=ROOT, check=True).stdout.splitlines()
    hits = scan_text(added, "history")
    hits += [f"history: committed file {name}" for name in tracked_env if Path(name).name == ".env"]
    return hits


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tree", action="store_true")
    parser.add_argument("--history", action="store_true")
    args = parser.parse_args()
    hits = (scan_tree() if args.tree or not args.history else []) + (scan_history() if args.history else [])
    for hit in hits:
        print(hit)
    print(f"secret scan: {len(hits)} finding(s)")
    return 1 if hits else 0


if __name__ == "__main__":
    sys.exit(main())
