"""slides/speaking_script.md -> slides/speaking_script.pdf (A4, one speaker per page), via headless Chromium.

    .venv/bin/python slides/make_script_pdf.py
"""
import glob, os, subprocess
from pathlib import Path
import markdown

HERE = Path(__file__).resolve().parent
CSS = """
@page { size: A4; margin: 16mm 17mm 16mm; }
body { font-family: "Nimbus Sans", "Liberation Sans", "Lohit Kannada", sans-serif; font-size: 11pt; line-height: 1.45;
       color: #2A2A26; -webkit-print-color-adjust: exact; print-color-adjust: exact; }
h1 { font-family: "URW Gothic", "Nimbus Sans", sans-serif; font-weight: 600; text-transform: uppercase; letter-spacing: .06em;
     font-size: 17pt; color: #F1E8CC; background: #5F7414; padding: 5mm 6mm; margin: 0 0 5mm; }
h2 { break-before: page; font-family: "URW Gothic", "Nimbus Sans", sans-serif; font-weight: 600; text-transform: uppercase;
     letter-spacing: .05em; font-size: 13pt; color: #F1E8CC; background: #5F7414; padding: 3.5mm 5mm; margin: 0 0 4mm; }
hr { display: none; }
p { margin: 0 0 3mm; }
p > strong:first-child { color: #5F7414; }
em { color: #555; }
table { border-collapse: collapse; width: 100%; margin: 4mm 0; font-size: 10pt;
        border-top: .8pt solid #2A2A26; border-bottom: .8pt solid #2A2A26; }
th { text-align: left; font-weight: 400; color: #6B6A5E; border-bottom: .5pt solid #2A2A26; padding: 1.5mm 2mm; }
td { padding: 1.5mm 2mm; border-bottom: .3pt solid #E3E0D5; }
blockquote { margin: 3mm 0 4mm; padding: 3mm 5mm; background: color-mix(in srgb, #5F7414 9%, #F8F6F2);
             border-left: 1.2mm solid #5F7414; font-family: "Lohit Kannada", "Nimbus Sans", sans-serif; font-size: 13pt; line-height: 1.6; }
blockquote p { margin: 0 0 2mm; }
code, pre { font-family: "DejaVu Sans Mono", monospace; font-size: 8.5pt; }
pre { background: color-mix(in srgb, #5F7414 7%, #F8F6F2); padding: 3mm 4mm; white-space: pre-wrap; }
"""


def main():
    md = (HERE / "speaking_script.md").read_text("utf8")
    body = markdown.markdown(md, extensions=["tables", "fenced_code"])
    html = HERE / "speaking_script.html"
    html.write_text(f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Speaking script</title>'
                    f'<style>{CSS}</style></head><body>{body}</body></html>', "utf8")
    chrome = os.environ.get("CHROME") or sorted(glob.glob(os.path.expanduser(
        "~/.cache/ms-playwright/chromium_headless_shell-*/chrome-linux/headless_shell")))[-1]
    subprocess.run([chrome, "--headless", "--disable-gpu", "--no-pdf-header-footer", "--virtual-time-budget=3000",
                    f"--print-to-pdf={HERE / 'speaking_script.pdf'}", html.as_uri()], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    html.unlink()
    (HERE.parent / "Group09_Speaking_Script.pdf").write_bytes((HERE / "speaking_script.pdf").read_bytes())   # copy at the top of the repo
    print("wrote", HERE / "speaking_script.pdf", "and Group09_Speaking_Script.pdf")


if __name__ == "__main__": main()
