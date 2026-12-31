"""Figures of the report: the README figures (same design) without the title lines, as PDF, from the record folders.
.venv/bin/python report/figures.py      # needs matplotlib (not a project dependency) and the Liberation Sans font"""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tools"))
import readme_figures as rf
from matplotlib import font_manager

for f in Path("/usr/share/fonts/truetype/liberation").glob("LiberationSans-*.ttf"):
    font_manager.fontManager.addfont(f)
rf.plt.rcParams.update({"pdf.fonttype": 42, "font.sans-serif": ["Liberation Sans"]})
rf.title = lambda *a: None
SIZE = {"records": (8.6, 3.9), "curves": (4.6, 4.0), "slices": (4.6, 3.5)}
subplots = rf.plt.subplots


def save(fig, name, mode):
    if name == "curves":  # fewer time labels in the narrow column
        ax = fig.axes[0]
        ax.set_xticks([0.5, 2, 10, 60, 240])
        next(t for t in ax.texts if t.get_text().startswith("CatBoost")).set(position=(0.52, 0.95))
    fig.savefig(HERE / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02, metadata={"CreationDate": None})


rf.save = save
for name, size in SIZE.items():
    rf.plt.subplots = lambda figsize=None, _s=size, **k: subplots(figsize=_s, **k)
    getattr(rf, f"fig_{name}")("light")
