
import torch
# generate and print sample context to evaluate the model
# generate_and_print_sample = text_to_token_ids + generate_text_simple + token ids to text
def generate_sample(model, tokenizer, device, start_context):
    model.eval()
    context_size = model.pos_emb.weight.shape[0]
    encoded = text_to_token_ids(start_context, tokenizer).to(device)
    with torch.no_grad():
        token_ids = generate(
            model=model, idx=encoded,
            max_new_tokens=50, context_size=context_size
        )
        decoded_text = token_ids_to_text(token_ids, tokenizer)
    model.train()
    return decoded_text

# composition for the GPT model to generate text(idx)
def generate(model, idx, max_new_tokens, context_size,
             temperature=1.0, top_k=None, eos_id=None):
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_size:] # maintain the context length
        with torch.no_grad():
            logits = model(idx_cond)
        # get the last word at context length every batch as [batch, vocab_size]
        logits = logits[:, -1, :]

        # top_k strategy
        if top_k is not None:
            # torch.top+k: returns the k largest elements of the given input tensor along a given dimension
            # _ := default last dimension
            top_logits, _ = torch.topk(logits, top_k)
            min_val = top_logits[:, -1]
            # mask to desert the logits beyond top K
            logits = torch.where(
                logits < min_val,
                torch.tensor(float('-inf')).to(logits.device),
                logits
            )

        # temperature scaling strategy
        if temperature > 0.0:
            logits = logits / temperature
            probs = torch.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
        else: # argmax strategy
            idx_next = torch.argmax(logits, dim=-1, keepdim=True)         # choose a probable token_id from model output
        if idx_next == eos_id:
            break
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

