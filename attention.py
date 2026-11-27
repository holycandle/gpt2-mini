# An efficient multi-head attention class
import torch
from torch import nn


class MultiHeadAttention(nn.Module):
    def __init__(self, d_in, d_out,
                 context_length, dropout, num_heads, qkv_bias=False):
        super().__init__()
        assert d_out % num_heads == 0, "d_out must be divisible by num_heads"
        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads                        # 将投影维度缩小，以匹配期望的输出维度
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)                   # 使用线性层组合头部输出
        self.dropout = nn.Dropout(dropout)
        self.register_buffer(
            'mask',
             torch.triu(torch.ones(context_length, context_length), diagonal=1)
        )


    def forward(self, x):
        b, num_tokens, d_in = x.shape
        keys = self.W_key(x) # 张量形状：(b, num_tokens, d_out)
        queries = self.W_query(x)
        values = self.W_value(x)

        #形状从(b, num_tokens, d_out)转换为(b, num_tokens, num_heads, head_dim)
        keys = keys.view(b, num_tokens, self.num_heads, self.head_dim)
        values = values.view(b, num_tokens, self.num_heads, self.head_dim)
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim)

        #形状从(b, num_tokens, num_heads, head_dim)转置为(b, num_heads, num_tokens, head_dim)
        keys = keys.transpose(1, 2)
        queries = queries.transpose(1, 2)
        values = values.transpose(1, 2)

        attn_scores = queries @ keys.transpose(2, 3)              # 对每个注意力头进行点积运算
        mask_bool = self.mask.bool()[:num_tokens, :num_tokens]    # 掩码被截断到 token 的数量

        attn_scores.masked_fill_(mask_bool, -torch.inf)           # 使用掩码填充注意力分数

        attn_weights = torch.softmax(
            attn_scores / keys.shape[-1]**0.5, dim=-1)
        attn_weights = self.dropout(attn_weights)

        context_vec = (attn_weights @ values).transpose(1, 2)     # 张量形状：（b, num_tokens, n_heads, head_dim）

        context_vec = context_vec.contiguous().view(b, num_tokens, self.d_out)  # 将多个注意力头的输出结果合并
        context_vec = self.out_proj(context_vec)                  # 线性投影层(可选)
        return context_vec
