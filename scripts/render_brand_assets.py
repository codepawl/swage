"""Render swage Option A logo lockups and app icon via headless Chrome."""

from __future__ import annotations

import pathlib
import subprocess
import sys
import tempfile

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = pathlib.Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
CHROME = pathlib.Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")

MARK_SVG = (ASSETS / "swage-mark.svg").read_text(encoding="utf-8")
MARK_LOCKUP_SVG = MARK_SVG.replace('viewBox="0 0 64 64"', 'viewBox="8 11 48 42"')
FAVICON_SVG = (ASSETS / "swage-favicon.svg").read_text(encoding="utf-8")

FONTS_HEAD = """<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@600;700&display=swap" rel="stylesheet">"""


def logo_html(dark: bool) -> str:
    foreground = "#ffffff" if dark else "#0d0d0d"
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
{FONTS_HEAD}
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: 340px;
    height: 96px;
    background: transparent;
    overflow: hidden;
    display: flex;
    align-items: center;
    justify-content: center;
    -webkit-font-smoothing: antialiased;
  }}
  .lockup {{
    display: inline-flex;
    align-items: center;
    gap: 14px;
    color: {foreground};
    transform: translate(-1px, -5px);
  }}
  .lockup svg {{
    width: 48px;
    height: 42px;
    display: block;
    flex-shrink: 0;
    transform: translateY(4px);
  }}
  .wordmark {{
    font-family: "Plus Jakarta Sans", system-ui, sans-serif;
    font-size: 56px;
    font-weight: 600;
    letter-spacing: -0.035em;
    line-height: 1;
    text-transform: lowercase;
  }}
</style>
</head>
<body>
  <div class="lockup">{MARK_LOCKUP_SVG}<span class="wordmark">swage</span></div>
</body>
</html>
"""


def icon_html() -> str:
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: 256px;
    height: 256px;
    background: transparent;
    overflow: hidden;
  }}
  svg {{
    width: 256px;
    height: 256px;
    display: block;
  }}
</style>
</head>
<body>
  {FAVICON_SVG}
</body>
</html>
"""


def render(
    html: str,
    output_path: pathlib.Path,
    width: int,
    height: int,
    *,
    transparent: bool,
) -> None:
    with tempfile.TemporaryDirectory(prefix="swage-brand-") as temp_dir:
        html_path = pathlib.Path(temp_dir) / "page.html"
        html_path.write_text(html, encoding="utf-8")
        command = [
            str(CHROME),
            "--headless=new",
            "--disable-gpu-sandbox",
            "--use-angle=d3d11",
            "--enable-gpu",
            "--disable-audio-output",
            "--ignore-gpu-blocklist",  # house-lint-disable-line code/chrome-audio-output -- --disable-audio-output is passed on the preceding line
            "--hide-scrollbars",
            "--virtual-time-budget=4000",
            f"--window-size={width},{height}",
            "--force-device-scale-factor=2",
            f"--screenshot={output_path}",
        ]
        if transparent:
            command.append("--default-background-color=00000000")
        command.append(html_path.as_uri())
        result = subprocess.run(command, capture_output=True, text=True, timeout=30)
        if result.returncode != 0 or not output_path.is_file():
            raise RuntimeError(
                f"Failed to render {output_path.name} (code {result.returncode}): {result.stderr}"
            )
        print(f"Rendered {output_path.relative_to(ROOT)} ({output_path.stat().st_size:,} bytes)")


def main() -> None:
    if not CHROME.is_file():
        raise FileNotFoundError(f"Chrome not found at {CHROME}")
    ASSETS.mkdir(parents=True, exist_ok=True)
    render(logo_html(False), ASSETS / "swage-logo-light.png", 340, 96, transparent=True)
    render(logo_html(True), ASSETS / "swage-logo-dark.png", 340, 96, transparent=True)
    render(icon_html(), ASSETS / "swage-icon.png", 256, 256, transparent=True)


if __name__ == "__main__":
    main()
