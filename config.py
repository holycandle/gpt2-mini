# 定义小型 GPT-2 模型的配置

GPT_CONFIG_124M = {
    "vocab_size": 50257, # 词表大小
    "context_length": 256, # 上下文长度(1024->256 for pretraining practice)
    "emb_dim": 768, # 嵌入维度
    "n_heads": 12, # 多个注意力头
    "n_layers": 12, # Transformer模块的层数
    "drop_rate_emb": 0.1, # 嵌入层的dropout率，防止过拟合
    "drop_rate_attn": 0.1, # 注意力层的dropout率
    "drop_rate_shortcut": 0.1, # 快捷连接层的dropout率
    "qkv_bias": False # 是否在多头注意力的查询、键和值的线性层中加入偏置向量
}
