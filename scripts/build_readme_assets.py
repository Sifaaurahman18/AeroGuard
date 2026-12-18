"""Animated SVG graphics for the README, drawn from real model output and result files.

    python scripts/build_readme_assets.py

The static (un-animated) state of every graphic is its finished state, so it stays readable if
animation is disabled.
"""

import math

import pandas as pd

import aeroguard
from aeroguard.config import DATA_DIR, RESULTS_DIR, ROOT
from aeroguard.data import load_rul

OUT = ROOT / "docs" / "assets"
BG, PANEL, GRID = "#071426", "#0c1f38", "#17324f"
CYAN, AMBER, WHITE, MUTED = "#38d6ee", "#ffb547", "#eef6ff", "#8ba3c2"

BASE_STYLE = f"""
text {{ font-family: 'Segoe UI', 'Helvetica Neue', Helvetica, Arial, sans-serif; fill: {WHITE}; }}
.mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }}
.muted {{ fill: {MUTED}; }}
@media (prefers-reduced-motion: reduce) {{ * {{ animation: none !important; }} }}
"""


def svg(width: int, height: int, label: str, style: str, body: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" aria-label="{label}">\n'
        f"<title>{label}</title>\n<style>{BASE_STYLE}{style}</style>\n"
        f'<rect width="{width}" height="{height}" rx="18" fill="{BG}"/>\n{body}\n</svg>\n'
    )


def path(points) -> str:
    return "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in points)


def turbofan(cx: float, cy: float, radius: float, blades: int = 18) -> str:
    """A spinning fan seen from the front."""
    blade = (
        f"M0,{-radius * 0.26:.1f} C{radius * 0.30:.1f},{-radius * 0.45:.1f} "
        f"{radius * 0.34:.1f},{-radius * 0.75:.1f} {radius * 0.12:.1f},{-radius * 0.93:.1f} "
        f"C{radius * 0.10:.1f},{-radius * 0.70:.1f} {radius * 0.06:.1f},{-radius * 0.48:.1f} "
        f"{-radius * 0.08:.1f},{-radius * 0.25:.1f} Z"
    )
    parts = "".join(
        f'<path d="{blade}" transform="rotate({360 * i / blades:.1f})"/>' for i in range(blades)
    )
    return (
        f'<g transform="translate({cx},{cy})">'
        f'<circle r="{radius}" fill="none" stroke="{CYAN}" stroke-width="3" opacity="0.55"/>'
        f'<circle r="{radius * 1.09:.1f}" fill="none" stroke="{GRID}" stroke-width="7"/>'
        f'<g fill="{CYAN}" opacity="0.30"><g class="spin">{parts}</g></g>'
        f'<circle r="{radius * 0.24:.1f}" fill="{PANEL}" stroke="{CYAN}" stroke-width="2"/>'
        f'<circle r="{radius * 0.07:.1f}" fill="{CYAN}"/></g>'
    )


def hero() -> str:
    """Title, fan and the real predicted RUL of one official test engine (FD001 engine 76)."""
    sample = aeroguard.load_sample("fd001")
    history = aeroguard.load().trajectory(sample, 76)
    final_rul = load_rul(DATA_DIR / "RUL_FD001.txt")[76]
    last = history["cycle"].max()
    true = final_rul + last - history["cycle"]

    x0, x1, y0, y1, top = 665, 1155, 340, 85, 280.0

    def point(cycle, value):
        return x0 + (x1 - x0) * cycle / last, y0 - (y0 - y1) * min(value, top) / top

    cycles = history["cycle"]
    predicted = [point(c, v) for c, v in zip(cycles, history["predicted_rul"], strict=True)]
    upper = [point(c, v) for c, v in zip(cycles, history["upper"], strict=True)]
    lower = [point(c, v) for c, v in zip(cycles, history["lower"], strict=True)]
    actual = [point(c, v) for c, v in zip(cycles, true, strict=True)]

    grid = "".join(
        f'<line x1="{x}" y1="0" x2="{x}" y2="420" stroke="{GRID}" opacity="0.35"/>'
        for x in range(60, 1200, 60)
    ) + "".join(
        f'<line x1="0" y1="{y}" x2="1200" y2="{y}" stroke="{GRID}" opacity="0.35"/>'
        for y in range(60, 420, 60)
    )
    ticks = "".join(
        f'<text x="{x0 - 8}" y="{point(0, v)[1] + 4:.0f}" font-size="11" text-anchor="end" '
        f'class="muted">{v}</text>'
        for v in (0, 100, 200)
    )
    style = """
.spin { animation: spin 14s linear infinite; }
@keyframes spin { to { transform: rotate(360deg); } }
.draw { stroke-dasharray: 1; animation: draw 9s ease-in-out infinite; }
@keyframes draw { 0% { stroke-dashoffset: 1; } 55%, 100% { stroke-dashoffset: 0; } }
.fade { animation: fade 9s ease-in-out infinite; }
@keyframes fade { 0%, 15% { opacity: 0; } 55%, 100% { opacity: 1; } }
.blink { animation: blink 1.1s steps(1) infinite; }
@keyframes blink { 50% { opacity: 0; } }
"""
    command = f"pip install aeroguard=={aeroguard.__version__}"
    width = round(7.85 * (len(command) + 2))  # +2 for the "$ " prompt
    body = f"""
{grid}
{turbofan(120, 118, 62)}
<text x="205" y="138" font-size="66" font-weight="800" letter-spacing="3">Aero<tspan
  fill="{CYAN}">Guard</tspan></text>
<text x="58" y="232" font-size="23">Predicting engine failure before it happens.</text>
<text x="58" y="262" font-size="14.5" class="muted">Remaining Useful Life · LSTM ensembles ·
  90% prediction intervals</text>
<rect x="58" y="296" width="548" height="46" rx="9" fill="{PANEL}" stroke="{GRID}"/>
<text x="76" y="325" font-size="13.5" class="mono" textLength="{width}"
  lengthAdjust="spacingAndGlyphs"><tspan fill="{AMBER}">$</tspan> {command}</text>
<rect class="blink" x="{76 + width + 9}" y="310" width="8" height="18" fill="{CYAN}"/>

<rect x="622" y="34" width="548" height="352" rx="14" fill="{PANEL}" stroke="{GRID}"/>
<text x="645" y="64" font-size="14" font-weight="600">Test engine · remaining cycles</text>
<line x1="{x0}" y1="{y0}" x2="{x1}" y2="{y0}" stroke="{MUTED}" opacity="0.6"/>
<line x1="{x0}" y1="{y1}" x2="{x0}" y2="{y0}" stroke="{MUTED}" opacity="0.6"/>
{ticks}
<text x="{x1}" y="{y0 + 20}" font-size="11" text-anchor="end" class="muted">{int(last)} cycles
  observed</text>
<path class="fade" d="{path(upper)} L{path(lower[::-1])[1:]} Z" fill="{CYAN}" opacity="1"
  fill-opacity="0.16"/>
<path class="fade" d="{path(actual)}" fill="none" stroke="{AMBER}" stroke-width="2"
  stroke-dasharray="7 6"/>
<path id="prediction" class="draw" pathLength="1" d="{path(predicted)}" fill="none"
  stroke="{CYAN}" stroke-width="3" stroke-linejoin="round"/>
<circle r="5.5" fill="{WHITE}"><animateMotion dur="9s" repeatCount="indefinite"
  keyPoints="0;1;1" keyTimes="0;0.55;1" calcMode="linear"><mpath href="#prediction"/>
  </animateMotion></circle>
<g font-size="12">
<line x1="700" y1="371" x2="726" y2="371" stroke="{CYAN}" stroke-width="3"/>
<text x="734" y="375">predicted</text>
<line x1="830" y1="371" x2="856" y2="371" stroke="{AMBER}" stroke-width="2"
  stroke-dasharray="7 6"/><text x="864" y="375">true</text>
<rect x="930" y="364" width="24" height="13" fill="{CYAN}" fill-opacity="0.3"/>
<text x="962" y="375">90% interval</text></g>
"""
    label = "AeroGuard: predicted remaining useful life of a simulated turbofan test engine"
    return svg(1200, 420, label, style, body)


def pipeline() -> str:
    """How one prediction flows through the system, with pulses along the connectors."""
    boxes = [
        (30, 100, "Sensor history", "26 values per cycle"),
        (270, 100, "Validation", "columns, gaps, ranges"),
        (510, 100, "Regime routing", "1 or 6 conditions"),
        (750, 40, "Single-condition", "5 LSTMs averaged"),
        (750, 160, "Multi-condition", "5 LSTMs averaged"),
        (990, 100, "RUL + interval", "conformal, 90%"),
    ]
    links = [
        "M210,135 L270,135",
        "M450,135 L510,135",
        "M690,135 C720,135 720,75 750,75",
        "M690,135 C720,135 720,195 750,195",
        "M930,75 C960,75 960,135 990,135",
        "M930,195 C960,195 960,135 990,135",
    ]
    body = "".join(
        f'<path d="{d}" fill="none" stroke="{GRID}" stroke-width="3"/>'
        f'<path class="flow" d="{d}" fill="none" stroke="{CYAN}" stroke-width="3"/>'
        for d in links
    )
    for x, y, title, detail in boxes:
        body += (
            f'<rect x="{x}" y="{y}" width="180" height="70" rx="11" fill="{PANEL}" '
            f'stroke="{CYAN}" stroke-opacity="0.5"/>'
            f'<text x="{x + 90}" y="{y + 30}" font-size="16" font-weight="600" '
            f'text-anchor="middle">{title}</text>'
            f'<text x="{x + 90}" y="{y + 52}" font-size="12" text-anchor="middle" '
            f'class="muted">{detail}</text>'
        )
    style = """
.flow { stroke-dasharray: 6 14; animation: flow 1.2s linear infinite; }
@keyframes flow { to { stroke-dashoffset: -20; } }
"""
    return svg(1200, 270, "How AeroGuard makes a prediction", style, body)


def results() -> str:
    """FD001 official test RMSE of every model family, from the result files."""
    table = pd.read_csv(RESULTS_DIR / "e14_final_evaluation.csv").set_index("model")
    deployed = pd.read_csv(RESULTS_DIR / "e17_deploy_single_condition.csv").set_index("subset")
    rows = [
        ("LSTM ensemble (deployed)", deployed.loc["FD001", "test_rmse"]),
        ("LSTM, single seed", table.loc["lstm", "test_rmse"]),
        ("SVR", table.loc["svr", "test_rmse"]),
        ("XGBoost", table.loc["xgboost", "test_rmse"]),
        ("Random forest", table.loc["random_forest", "test_rmse"]),
        ("Linear regression", table.loc["linear", "test_rmse"]),
    ]
    scale = 800 / math.ceil(max(v for _, v in rows))
    body = (
        '<text x="40" y="42" font-size="17" font-weight="600">FD001 official test set · RMSE in '
        "cycles (lower is better)</text>"
    )
    for i, (name, value) in enumerate(rows):
        y = 68 + 42 * i
        color = CYAN if i == 0 else "#2f7fa8"
        body += (
            f'<text x="260" y="{y + 19}" font-size="14" text-anchor="end">{name}</text>'
            f'<rect class="bar" style="animation-delay:{i * 0.15:.2f}s" x="276" y="{y}" '
            f'width="{value * scale:.1f}" height="28" rx="5" fill="{color}"/>'
            f'<text x="{286 + value * scale:.1f}" y="{y + 19}" font-size="14" class="mono">'
            f"{value:.2f}</text>"
        )
    style = """
.bar { transform-box: fill-box; transform-origin: left; animation: grow 8s ease-out infinite both; }
@keyframes grow { 0% { transform: scaleX(0); } 22%, 100% { transform: scaleX(1); } }
"""
    return svg(1200, 340, "Test RMSE of the compared models on FD001", style, body)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name, build in {"hero": hero, "pipeline": pipeline, "results": results}.items():
        (OUT / f"{name}.svg").write_text(build())
        print(f"wrote docs/assets/{name}.svg ({(OUT / f'{name}.svg').stat().st_size / 1e3:.0f} kB)")
