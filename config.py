# 定义小型 GPT-2 模型的配置

GPT_CONFIG_124M = {
    "vocab_size": 50257, # vocabulary size
    "context_length": 1024, # context length(1024->256 for personal practice)
    "emb_dim": 768, # embedding dimension
    "n_heads": 12, # number of attention heads
    "n_layers": 12, # number of transformer block
    "drop_rate_emb": 0.1, # dropout rate of embedding layer
    "drop_rate_attn": 0.1, # dropout rate of attention layer
    "drop_rate_shortcut": 0.1, # dropout rate of shortcut layer
    "qkv_bias": False # whether a bias vector is added to linear layer in the query, key and value of multi-head attention
}
