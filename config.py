# 定义小型 GPT-2 模型的配置
import torch

# training device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

GPT_CONFIG_124M = {
    "vocab_size": 50257, # vocabulary size
    "context_length": 256, # context length(1024->256 for personal practice)
    "emb_dim": 768, # embedding dimension
    "n_heads": 12, # number of attention heads
    "n_layers": 12, # number of transformer block
    "drop_rate_emb": 0.1, # dropout rate of embedding layer
    "drop_rate_attn": 0.1, # dropout rate of attention layer
    "drop_rate_shortcut": 0.1, # dropout rate of shortcut layer
    "qkv_bias": False # whether a bias vector is added to linear layer in the query, key and value of multi-head attention
}

def gpt_config(model_name):
    model_configs = {
        "gpt2-small (124M)": {"emb_dim": 768, "n_layers": 12, "n_heads": 12, },
        "gpt2-medium (355M)": {"emb_dim": 1024, "n_layers": 24, "n_heads": 16},
        "gpt2-large (774M)": {"emb_dim": 1280, "n_layers": 36, "n_heads": 20},
        "gpt2-xl (1558M)": {"emb_dim": 1600, "n_layers": 48, "n_heads": 25},
    }

    NEW_CONFIG = GPT_CONFIG_124M.copy()
    NEW_CONFIG.update({"context_length": 1024})
    NEW_CONFIG.update({"qkv_bias": True})
    NEW_CONFIG.update(model_configs[model_name])
    return NEW_CONFIG
