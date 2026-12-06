from pathlib import Path
import json
import pandas as pd
import yaml
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "final"
OUT.mkdir(parents=True, exist_ok=True)

spec = yaml.safe_load(
    (ROOT / "configs/architecture/models.yaml").read_text()
)

contexts = spec["contexts"]
dtype_bytes = spec["dtype_bytes"]

param_rows = []
kv_rows = []


def add(rows, model, arch, component, n, total):
    rows.append({
        "model": model,
        "architecture": arch,
        "component": component,
        "parameters": int(n),
        "parameters_M": n / 1e6,
        "share": n / total,
    })


for arch, entry in spec["models"].items():
    model_id = entry["name"]

    path = hf_hub_download(model_id, "config.json")
    raw = json.loads(Path(path).read_text())
    c = raw.get("text_config", raw)

    H = int(c["hidden_size"])
    I = int(c["intermediate_size"])
    V = int(c["vocab_size"])
    L = int(c["num_hidden_layers"])

    layer_types = c.get("layer_types")

    if layer_types:
        # Qwen3.5 hybrid text backbone.
        n_full = sum(
            x == "full_attention"
            for x in layer_types
        )
        n_linear = L - n_full

        nh = int(c["num_attention_heads"])
        nkh = int(c["num_key_value_heads"])
        hd = int(c["head_dim"])

        # Gated full attention:
        # q_proj emits query + output gate.
        full_per = (
            H * (2 * nh * hd)
            + H * (nkh * hd)
            + H * (nkh * hd)
            + (nh * hd) * H
        )

        lkh = int(c["linear_num_key_heads"])
        lvh = int(c["linear_num_value_heads"])
        lkd = int(c["linear_key_head_dim"])
        lvd = int(c["linear_value_head_dim"])
        kernel = int(c["linear_conv_kernel_dim"])

        key_dim = lkh * lkd
        val_dim = lvh * lvd
        conv_dim = 2 * key_dim + val_dim

        # Gated DeltaNet mixer:
        # qkv, z, a, b, depthwise conv, out,
        # dt_bias, A_log, and gated RMSNorm.
        linear_per = (
            H * conv_dim
            + H * val_dim
            + H * lvh
            + H * lvh
            + conv_dim * kernel
            + val_dim * H
            + lvh
            + lvh
            + lvd
        )

        mlp = L * (3 * H * I)
        embeddings = V * H
        full_attention = n_full * full_per
        linear_attention = n_linear * linear_per

        # Two residual RMSNorms/layer,
        # q/k RMSNorms on full-attention layers,
        # and final RMSNorm.
        norms = (
            L * 2 * H
            + n_full * 2 * hd
            + H
        )

        total = (
            embeddings
            + mlp
            + full_attention
            + linear_attention
            + norms
        )

        groups = {
            "embeddings": embeddings,
            "mlp": mlp,
            "linear_attention": linear_attention,
            "full_attention": full_attention,
            "norms": norms,
        }

    else:
        # Qwen3 full-attention text backbone.
        n_full = L
        n_linear = 0

        nh = int(c["num_attention_heads"])
        nkh = int(c["num_key_value_heads"])
        hd = int(c["head_dim"])

        attention_per = (
            H * (nh * hd)
            + H * (nkh * hd)
            + H * (nkh * hd)
            + (nh * hd) * H
        )

        embeddings = V * H
        mlp = L * (3 * H * I)
        full_attention = L * attention_per

        # input/post norms + q/k norms + final norm
        norms = (
            L * (2 * H + 2 * hd)
            + H
        )

        total = (
            embeddings
            + mlp
            + full_attention
            + norms
        )

        groups = {
            "embeddings": embeddings,
            "mlp": mlp,
            "full_attention": full_attention,
            "norms": norms,
        }

    for component, n in groups.items():
        add(
            param_rows,
            model_id,
            arch,
            component,
            n,
            total,
        )

    print(
        f"{model_id}: "
        f"{total:,} text parameters "
        f"({total / 1e6:.3f}M)"
    )

    nkh = int(c["num_key_value_heads"])
    hd = int(c["head_dim"])

    for ctx in contexts:
        kv_bytes = (
            2
            * n_full
            * nkh
            * hd
            * int(ctx)
            * dtype_bytes
        )

        recurrent = 0
        if n_linear:
            lkh = int(c["linear_num_key_heads"])
            lkd = int(c["linear_key_head_dim"])
            lvd = int(c["linear_value_head_dim"])

            # DeltaNet recurrent state is fp32.
            recurrent = (
                n_linear
                * lkh
                * lkd
                * lvd
                * 4
            )

        kv_rows.append({
            "model": model_id,
            "architecture": arch,
            "context": int(ctx),
            "full_attention_layers": n_full,
            "linear_attention_layers": n_linear,
            "kv_heads": nkh,
            "head_dim": hd,
            "kv_cache_bytes": kv_bytes,
            "kv_cache_GB": kv_bytes / 1e9,
            "kv_cache_GiB": kv_bytes / (1024 ** 3),
            "fixed_linear_state_bytes": recurrent,
            "fixed_linear_state_MB": recurrent / 1e6,
        })


params = pd.DataFrame(param_rows)
kv = pd.DataFrame(kv_rows)

params.to_csv(
    OUT / "architecture_parameters.csv",
    index=False,
)
kv.to_csv(
    OUT / "architecture_kv_cache.csv",
    index=False,
)

print()
print(params.to_string(index=False))
print()
print(kv.to_string(index=False))
