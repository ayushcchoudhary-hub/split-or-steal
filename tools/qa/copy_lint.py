#!/usr/bin/env python3
"""Static checks for the site (Section E.1 and E.2, assertions 1 to 9). No browser.

Usage: python3 tools/qa/copy_lint.py
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WEB = ROOT / "web"
CSP = ("default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; font-src 'self'; "
       "img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'self'")
results: list[tuple[int, str, bool, str]] = []


def check(n: int, name: str, ok: bool, detail: str = "") -> None:
    results.append((n, name, bool(ok), detail))


def sh(cmd: str) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, shell=True, cwd=ROOT, capture_output=True, text=True)


html = (WEB / "index.html").read_text(encoding="utf-8")
css = (WEB / "styles.css").read_text(encoding="utf-8")
js = (WEB / "js" / "monograph.js").read_text(encoding="utf-8")

# 1, 2. vercel.json unchanged and the CSP is exact.
check(1, "vercel.json byte-identical to HEAD", sh("git diff --quiet HEAD -- vercel.json").returncode == 0)
vj = json.loads((ROOT / "vercel.json").read_text())
csp = [h["value"] for r in vj["headers"] for h in r["headers"] if h["key"] == "Content-Security-Policy"]
check(2, "CSP string exact", csp == [CSP], str(csp))

# 3. Exactly two script tags, both external.
scripts = re.findall(r"<script\b([^>]*)>", html)
srcs = [re.search(r'src="([^"]+)"', a).group(1) if 'src="' in a else None for a in scripts]
check(3, "two external scripts only", srcs == ["./js/theme.js", "./js/monograph.js"], str(srcs))

# 4. No inline handlers, no javascript: URLs.
handlers = re.findall(r"\son[a-z]+\s*=", html)
check(4, "no on*= handlers or javascript: URLs", not handlers and "javascript:" not in html.lower() and "javascript:" not in js.lower(), str(handlers))

# 5. No external URLs except canonical, OG and GitHub links.
bad = []
for m in re.finditer(r'<(\w+)\b[^>]*?\b(src|href|content)="(https?://[^"]+)"', html):
    tag, attr, url = m.groups()
    if tag == "link" and 'rel="canonical"' in m.group(0):
        continue
    if tag == "meta":
        continue
    if tag == "a" and url.startswith("https://github.com/ayushcchoudhary-hub/split-or-steal"):
        continue
    bad.append(url)
bad += re.findall(r"url\(\s*['\"]?(https?:[^)'\"]+)", css) + re.findall(r"@import[^;]*https?:", css)
bad += re.findall(r"fetch\(\s*['\"`](https?:[^'\"`]+)", js)
check(5, "no external URLs", not bad, str(bad))

# 6. Every <img> resolves and has width, height and alt.
img_bad = []
for m in re.finditer(r"<img\b[^>]*>", html):
    t = m.group(0)
    src = re.search(r'src="([^"]+)"', t)
    if not src or not (WEB / src.group(1).lstrip("./")).exists():
        img_bad.append(t[:80])
    for a in ("width=", "height=", "alt="):
        if a not in t:
            img_bad.append(f"{a} missing: {t[:60]}")
for p in re.findall(r"\./img/portraits/\$\{[^}]+\}\.jpg", js):
    pass
for cid in ("gandhi", "van_gogh", "warren_buffett", "oscar_wilde", "richard_nixon", "machiavelli"):
    if not (WEB / "img" / "portraits" / f"{cid}.jpg").exists():
        img_bad.append(cid)
check(6, "images resolve with width, height, alt", not img_bad, str(img_bad[:5]))

# 7. Dark mode only under html.dark.
check(7, "no prefers-color-scheme or [data-theme in CSS", "prefers-color-scheme" not in css and "[data-theme" not in css)

# 8. Generator outputs.
files = sorted((WEB / "data" / "games").glob("*.json"))
sha = sh("shasum -a 256 -c /tmp/sos-first-run-games.sha256")
sha_ok = sha.returncode == 0 and sha.stdout.count(": OK") == 60
res_clean = sh("git status --short results/").stdout.strip() == ""
mono = (WEB / "data" / "monograph.json").stat().st_size
idx = (WEB / "data" / "replay_index.json").stat().st_size
check(8, "280 games, 60 hashes OK, results/ clean, JSON budgets",
      len(files) == 280 and sha_ok and res_clean and mono <= 140 * 1024 and idx <= 90 * 1024,
      f"files={len(files)} sha_ok={sha_ok} results_clean={res_clean} monograph={mono} index={idx}")


# 9. JS UI literals: no em dash, en dash or semicolon inside string or template literals.
def literal_violations(src: str) -> list[str]:
    out = []
    i, n = 0, len(src)
    stack = []  # template nesting: each entry is the brace depth inside ${ }
    while i < n:
        c = src[i]
        if not stack or stack[-1] is None:
            pass
        if c == "/" and i + 1 < n and src[i + 1] == "/":
            i = src.index("\n", i) if "\n" in src[i:] else n
            continue
        if c == "/" and i + 1 < n and src[i + 1] == "*":
            i = src.index("*/", i) + 2
            continue
        if c in "'\"":
            j = i + 1
            while src[j] != c:
                j += 2 if src[j] == "\\" else 1
            lit = src[i + 1 : j]
            for ch in ("—", "–", ";"):
                if ch in lit:
                    out.append(lit[:70])
            i = j + 1
            continue
        if c == "`":
            # walk a template literal, skipping ${ } code
            j = i + 1
            buf = []
            while src[j] != "`":
                if src[j] == "\\":
                    buf.append(src[j : j + 2])
                    j += 2
                    continue
                if src[j] == "$" and src[j + 1] == "{":
                    depth = 1
                    j += 2
                    while depth:
                        if src[j] == "`":  # nested template: skip it whole
                            k = j + 1
                            d2 = 0
                            while not (src[k] == "`" and d2 == 0):
                                if src[k] == "\\":
                                    k += 2
                                    continue
                                if src[k] == "$" and src[k + 1] == "{":
                                    d2 += 1
                                elif src[k] == "}" and d2:
                                    d2 -= 1
                                k += 1
                            out.extend(literal_violations(src[j : k + 1]))
                            j = k + 1
                            continue
                        if src[j] in "'\"":
                            q = src[j]
                            j += 1
                            while src[j] != q:
                                j += 2 if src[j] == "\\" else 1
                        elif src[j] == "{":
                            depth += 1
                        elif src[j] == "}":
                            depth -= 1
                        j += 1
                    buf.append("\x00")
                    continue
                buf.append(src[j])
                j += 1
            lit = "".join(buf)
            lit = re.sub(r'style="[^"]*"', "", lit)
            for ch in ("—", "–", ";"):
                if ch in lit:
                    out.append(lit[:70].replace("\n", " "))
            i = j + 1
            continue
        if c == "/" and re.match(r"[=(,:!&|?{};\s]", src[max(0, i - 1)]) and i + 1 < n and src[i + 1] not in "/*":
            # regex literal
            prev = src[:i].rstrip()[-1:] if src[:i].rstrip() else ""
            if prev in "=(,:!&|?{};" or src[:i].rstrip().endswith("return"):
                j = i + 1
                cls = False
                while True:
                    if src[j] == "\\":
                        j += 2
                        continue
                    if src[j] == "[":
                        cls = True
                    elif src[j] == "]":
                        cls = False
                    elif src[j] == "/" and not cls:
                        break
                    j += 1
                i = j + 1
                continue
        i += 1
    return out


viol = literal_violations(js)
check(9, "JS UI literals free of em dash, en dash and semicolon", not viol, "; ".join(viol[:5]))

fails = [r for r in results if not r[2]]
for n, name, ok, detail in results:
    print(f"{'PASS' if ok else 'FAIL'}  {n:>2}. {name}{'' if ok else '  ' + detail}")
print(f"\nstatic checks: {len(results) - len(fails)} passed, {len(fails)} failed")
sys.exit(1 if fails else 0)
