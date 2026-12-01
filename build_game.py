#!/usr/bin/env python3
"""
build_game.py: combines template.html and game_data.json into phishing_spotter.html.

Usage:  python3 build_game.py
Output: phishing_spotter.html, a single self-contained file you can open in any
        browser with no server and no internet connection.

Why a build step? Browsers block a page opened from disk from loading a separate
JSON file, so the data is baked straight into the page instead.
"""

import json
import sys
from pathlib import Path

HERE        = Path(__file__).resolve().parent
TEMPLATE    = HERE / 'template.html'
DATA        = HERE / 'game_data.json'
OUTPUT      = HERE / 'phishing_spotter.html'
PLACEHOLDER = '__GAME_DATA__'


def main():
    if not DATA.exists():
        sys.exit("game_data.json not found. Run train.py first.")

    template = TEMPLATE.read_text(encoding='utf-8')
    if template.count(PLACEHOLDER) != 1:
        sys.exit(f"template.html must contain {PLACEHOLDER} exactly once.")

    data = json.loads(DATA.read_text(encoding='utf-8'))

    # The email text is untrusted. Escaping <, > and & means nothing inside it
    # (such as "</script>") can break out of the <script> tag that holds it.
    payload = (json.dumps(data, ensure_ascii=False)
               .replace('&', '\\u0026')
               .replace('<', '\\u003c')
               .replace('>', '\\u003e'))

    OUTPUT.write_text(template.replace(PLACEHOLDER, payload), encoding='utf-8')

    n = len(data.get('emails', []))
    print(f"Built {OUTPUT.name} with {n} emails ({OUTPUT.stat().st_size / 1024:.0f} KB)")


if __name__ == '__main__':
    main()
