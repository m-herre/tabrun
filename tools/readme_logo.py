"""Write assets/logo-{light,dark}.svg (the README logo)."""
import os

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets")
THEMES = {"light": ("#0b0b0b", "#52514e", ["#9ec5f4", "#5598e7", "#256abf"], "#cde2fb"),
          "dark": ("#f0efec", "#c3c2b7", ["#256abf", "#3987e5", "#86b6ef"], "#1c3a63")}
ORANGE = "#eb6834"


def shapes(cells, trail):
    """A 3x4 table racing to the right: speed trails, three feature columns, one orange label column."""
    out = []
    for r, length in enumerate([44, 68, 30]):
        y = 24 + r * 30
        out.append(("rect", 80 - length, y + 9, length - 6, 6, trail))
    for r in range(3):
        for c in range(4):
            out.append(("cell", 80 + c * 30, 24 + r * 30, 24, 24, ORANGE if c == 3 else cells[c]))
    return out


def svg(mode):
    ink, sub, cells, trail = THEMES[mode]
    body = []
    for kind, x, y, w, h, col in shapes(cells, trail):
        rx = 3 if kind == "rect" else 5
        body.append(f'  <rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{col}"/>')
    font = 'font-family="Helvetica Neue, Helvetica, Arial, sans-serif"'
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="520" height="138" viewBox="0 0 520 138" role="img" aria-label="tabrun">
  <title>tabrun</title>
{chr(10).join(body)}
  <text x="212" y="82" {font} font-size="60" font-weight="700" letter-spacing="-1.5" fill="{ink}">tab<tspan fill="{ORANGE}">run</tspan></text>
  <text x="215" y="108" {font} font-size="13.5" letter-spacing="0.4" fill="{sub}">a speedrun for tabular foundation models</text>
</svg>
"""


if __name__ == "__main__":
    for mode in THEMES:
        open(os.path.join(OUT, f"logo-{mode}.svg"), "w").write(svg(mode))
