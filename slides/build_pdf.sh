#!/usr/bin/env bash
# Build slides/whosaid_slides.pdf from slides/deck.html with headless Chromium.
# No LaTeX needed. Usage:  slides/build_pdf.sh        (from anywhere)
set -euo pipefail
cd "$(dirname "$0")"
CHROME=${CHROME:-$(ls ~/.cache/ms-playwright/chromium_headless_shell-*/chrome-linux/headless_shell 2>/dev/null | head -1)}
[ -x "$CHROME" ] || { echo "no headless Chromium found; set CHROME=/path/to/chrome" >&2; exit 1; }

../.venv/bin/python make_figures.py > /dev/null          # charts from results/ (SVG + PDF)

URL="file://$PWD/deck.html"
FLAGS=(--headless --disable-gpu --virtual-time-budget=5000 --run-all-compositor-stages-before-draw)

# 1. layout check: the page script lists slides whose content runs past the page
report=$("$CHROME" "${FLAGS[@]}" --dump-dom "$URL" 2>/dev/null | grep -o 'data-overflow="[^"]*"' || true)
echo "overflow check: ${report:-no report}"

# 2. the PDF
"$CHROME" "${FLAGS[@]}" --no-pdf-header-footer --print-to-pdf="$PWD/whosaid_slides.pdf" "$URL" 2>/dev/null
cp whosaid_slides.pdf ../Group09_Final_Project_Presentation.pdf    # the copy at the top of the repo
echo "wrote $PWD/whosaid_slides.pdf (and ../Group09_Final_Project_Presentation.pdf)"
