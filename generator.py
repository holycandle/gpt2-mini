
import torch
# generate and print sample context to evaluate the model
# generate_and_print_sample = text_to_token_ids + generate_text_simple + token ids to text
def generate_sample(model, tokenizer, device, start_context):
    model.eval()
    context_size = model.pos_emb.weight.shape[0]
    encoded = text_to_token_ids(start_context, tokenizer).to(device)
    with torch.no_grad():
        token_ids = generate_text_simple(
            model=model, idx=encoded,
            max_new_tokens=50, context_size=context_size
        )
        decoded_text = token_ids_to_text(token_ids, tokenizer)
    model.train()
    return decoded_text

# composition for the GPT model to generate text(idx)
def generate_text_simple(model, idx, max_new_tokens, context_size):
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_size:] # 维护上下文长度
        with torch.no_grad():
            logits = model(idx_cond)
        logits = logits[:, -1, :] # 只关心最后一步: [batch, vocab_size]
        probas = torch.softmax(logits, dim=-1)
        idx_next = torch.argmax(probas, dim=-1, keepdim=True)         # choose a probable token_id from model output
        idx = torch.cat((idx, idx_next), dim=1)
    return idx

# text to token ids
def text_to_token_ids(text, tokenizer):
    encoded = tokenizer.encode(text, allowed_special={'<|endoftext|>'})
    encoded_tensor = torch.tensor(encoded).unsqueeze(0)
    return encoded_tensor

# token ids to text
def token_ids_to_text(token_ids, tokenizer):
    flat = token_ids.squeeze(0)
    return tokenizer.decode(flat.tolist())

