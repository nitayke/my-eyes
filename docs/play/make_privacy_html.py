"""Builds privacy-policy.html (a self-contained public page) from privacy-policy.md.

Run after editing the markdown: python docs/play/make_privacy_html.py
The internal note (the first blockquote) is left out. Only the markdown the policy uses is supported:
#/## headings, "- " bullets (with indented continuation lines), paragraphs, **bold**, *italic*, `code`, ---.
"""
import html
import re
from pathlib import Path

HERE = Path(__file__).parent


def inline(text: str) -> str:
    t = html.escape(text, quote=False)
    t = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", t)
    t = re.sub(r"\*(.+?)\*", r"<em>\1</em>", t)
    t = re.sub(r"`(.+?)`", r"<code>\1</code>", t)
    return t


def convert(md: str) -> list[str]:
    out, para, items = [], [], []

    def flush():
        if para:
            out.append(f"<p>{inline(' '.join(para))}</p>")
            para.clear()
        if items:
            out.append("<ul>" + "".join(f"<li>{inline(i)}</li>" for i in items) + "</ul>")
            items.clear()

    for line in md.splitlines():
        s = line.strip()
        if s.startswith(">"):
            continue
        if not s:
            flush()
        elif s == "---":
            flush()
            out.append("<hr>")
        elif s.startswith("## "):
            flush()
            out.append(f"<h2>{inline(s[3:])}</h2>")
        elif s.startswith("# "):
            flush()
            out.append(f"<h1>{inline(s[2:])}</h1>")
        elif s.startswith("- "):
            if para:
                flush()
            items.append(s[2:])
        elif items and line.startswith("  "):
            items[-1] += " " + s
        else:
            para.append(s)
    flush()
    return out


def main():
    md = (HERE / "privacy-policy.md").read_text(encoding="utf-8")
    he, _, en = md.partition("\n---\n")
    page = f"""<!DOCTYPE html>
<html lang="he" dir="rtl">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Privacy Policy</title>
<style>
body {{ font-family: system-ui, -apple-system, "Segoe UI", Arial, sans-serif; max-width: 760px;
       margin: 0 auto; padding: 24px 18px 60px; line-height: 1.65; color: #1b1b1b; }}
h1 {{ font-size: 1.6em; }} h2 {{ font-size: 1.2em; margin-top: 1.6em; }}
section[lang=en] {{ direction: ltr; text-align: left; }}
hr {{ margin: 48px 0; border: 0; border-top: 1px solid #ccc; }}
</style>
</head>
<body>
<section lang="he">
{chr(10).join(convert(he))}
</section>
<hr>
<section lang="en" dir="ltr">
{chr(10).join(convert(en))}
</section>
</body>
</html>
"""
    (HERE / "privacy-policy.html").write_text(page, encoding="utf-8", newline="\n")
    print("wrote", HERE / "privacy-policy.html")


if __name__ == "__main__":
    main()
