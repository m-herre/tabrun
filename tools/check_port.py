"""Check that train.Model equals upstream Kumo Tabular "small" (classifier, numerical cells).

    SDM_PATH=<structured-data-models checkout @ f20f287> uv run --group check python tools/check_port.py

Loads the released weights into both models and compares logits on random tables with missing values, for
upstream's training path and its inference path. The released weights serve only this check; records start
from scratch.
"""
import os
import re
import sys

import torch

sys.path.insert(0, os.environ["SDM_PATH"])
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from sdm.models._huggingface import download_checkpoint  # noqa: E402
from sdm.models.kumo.tabular.model import MODEL_KWARGS, _KumoTabular  # noqa: E402

from train import CONFIG, Model  # noqa: E402

RENAMES = [
    (r"^row_embedding\.cell_embedding\.", "row.cell."), (r"^row_embedding\.readout_token", "row.readout"),
    (r"^row_embedding\.", "row."), (r"^icl_block\.", "icl."), (r"\.inducing_block\.", ".inducing."),
    (r"\.output_block\.", ".output."), (r"\.attn\.qkv_lin\.", ".qkv."), (r"\.attn\.out_lin\.", ".out."),
    (r"\.query_norm\.", ".q_norm."), (r"\.key_value_norm\.", ".kv_norm."), (r"\.attn\.sdpa\.query_scaling\.", ".scale."),
]
DROPPED = re.compile(r"(cat_freq|cat_lin\.|inv_freq)")  # categorical cells (unused here) and fixed RoPE frequencies


def convert(state: dict) -> dict:
    out = {}
    for k, v in state.items():
        if DROPPED.search(k):
            continue
        for pat, rep in RENAMES:
            k = re.sub(pat, rep, k)
        out[k] = v
    return out


def main() -> None:
    torch.manual_seed(0)
    up = _KumoTabular(num_classes=10, num_quantiles=0, **MODEL_KWARGS["small"])
    path = download_checkpoint(repo_id="nvidia/Kumo-Tabular", filename="small/classifier.pt", revision="v1.0.1",
                               config_filename="config.json")
    up.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    ours = Model(**dict(CONFIG, num_classes=10))
    ours.load_state_dict(convert(up.state_dict()))
    up.eval(), ours.eval()

    worst = 0.0
    for B, R, C, n in [(2, 300, 7, 200), (1, 500, 40, 350), (3, 128, 1, 64)]:
        x = torch.randn(B, R, C)
        x[torch.rand_like(x) < 0.1] = float("nan")
        y = torch.randint(0, 10, (B, n))
        cat = torch.zeros(B, C, dtype=torch.bool)
        ref_grad = up(x.clone(), y, cat)
        with torch.no_grad():
            ref_inf = up(x.clone(), y, cat)
        got = ours(x.clone(), y)
        for name, ref in (("train path", ref_grad), ("inference path", ref_inf)):
            err = (got - ref).abs().max().item() / ref.abs().max().item()
            worst = max(worst, err)
            print(f"B={B} R={R} C={C} n={n} {name}: max rel err {err:.2e}")
    print("PASS" if worst < 1e-4 else "FAIL", f"(worst {worst:.2e})")
    sys.exit(0 if worst < 1e-4 else 1)


if __name__ == "__main__":
    main()
