# Using the fine-tuned model to classify new texts
import torch


def classify_review(text, model, tokenizer, device, max_length=None, pad_token_id=50256):
    model.eval()
    # prepare the input message
    input_ids = tokenizer.encode(text)
    supported_context_length = model.pos_emb.weight.shape[1]
    # truncate the excessively long sequence
    input_ids = input_ids[:min(max_length, supported_context_length)]
    # pad the sequence to the maximum length
    input_ids += [pad_token_id] * (max_length - len(input_ids))
    # add batch dimension
    input_tensor = torch.tensor(input_ids, device=device).unsqueeze(0)
    # turn off the grad track and start reasoning
    with torch.no_grad():
        logits = model(input_tensor)[:, -1, :]
    predicted_label = torch.argmax(logits, dim=-1).item()
    # return the classification result
    return "spam" if predicted_label == 1 else "not spam"

