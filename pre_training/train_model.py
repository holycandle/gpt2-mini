# The main function for pre_training LLMs
import torch.nn.functional

from generator import generate_sample


def train_model_simple(model, train_loader, val_loader,
                       optimizer, device, num_epochs,
                       eval_freq, eval_iter,
                       start_context, tokenizer,
                       writer=None):
    train_losses, val_losses, track_tokens_seen = [], [], []
    tokens_seen, global_step = 0, -1

    for epoch in range(num_epochs):
        model.train()
        for input_batch, target_batch in train_loader:
            # 1. enzero the grad
            optimizer.zero_grad()
            # 2. forward propation and caculate the loss
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            # 3. backward propagation
            loss.backward()
            # 4. optimize the parameters
            optimizer.step()
            tokens_seen += input_batch.numel()
            global_step += 1
            # print some information
            if global_step % eval_freq == 0:
                train_loss, val_loss = evaluate_model(
                    model, train_loader, val_loader, device, eval_iter
                )
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                track_tokens_seen.append(tokens_seen)
                print(f"Ep {epoch+1} (Step {global_step:06d}): "
                      f"Train loss {train_loss:.3f}, Val loss {val_loss:.3f}")
                # record loss to tensorboard
                if writer is not None:
                    writer.add_scalar("loss/train", train_loss, global_step)
                    writer.add_scalar("loss/val", val_loss, global_step)
                    writer.add_scalar("loss/train_by_tokens", train_loss, tokens_seen)  # global_step -> tokens_seen
                    writer.add_scalar("loss/val_by_tokens", val_loss, tokens_seen)
                    writer.add_scalar("lr", optimizer.param_groups[0]["lr"], global_step)

        # generate, print and record a sample every epoch
        decoded_text = generate_sample(
            model, tokenizer, device, start_context
        )
        print(decoded_text.replace("\n", " "))  # Compact print format
        if writer is not None: 
            writer.add_text("sample", decoded_text, epoch)
    return train_losses, val_losses, track_tokens_seen

# calculate the loss
def calc_loss_batch(input_batch, target_batch, model, device):
    input_batch, target_batch = input_batch.to(device), target_batch.to(device)
    logits = model(input_batch)
    loss = torch.nn.functional.cross_entropy(
        logits.flatten(0, 1), target_batch.flatten()
    )
    return loss

# Function to compute the training and validation loss
def calc_loss_loader(data_loader, model, device, num_batches=None):
    total_loss = 0
    if len(data_loader) == 0:
        return float("nan")
    if num_batches is None:
        num_batches = len(data_loader)
    else:
        num_batches = min(num_batches, len(data_loader))
    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i < num_batches:
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            total_loss += loss.item()
        else:
            break
    return total_loss / num_batches

# evaluate the model
def evaluate_model(model, train_loader, val_loader, device, eval_iter):
    model.eval()
    with torch.no_grad():
        # train_loss和val_loss均要计算
        train_loss = calc_loss_loader(train_loader, model, device, num_batches=eval_iter)
        val_loss = calc_loss_loader(val_loader, model, device, num_batches=eval_iter)
    model.train()
    return train_loss, val_loss
