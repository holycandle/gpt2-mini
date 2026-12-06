# The main function for pre_training LLMs

from generator import generate_sample
from pre_training.save_parameters import save_parameters
from pre_training.calc_loss import calc_loss_batch
from pre_training.evaluate_model import evaluate_model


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
            # 1. reset the grad
            optimizer.zero_grad()
            # 2. forward propagation and calculate the loss
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            # 3. backward propagation
            loss.backward()
            # 4. optimize the parameters
            optimizer.step()
            tokens_seen += input_batch.numel()
            global_step += 1

            # evaluate the model frequently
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
    save_parameters(model, optimizer)
    return train_losses, val_losses, track_tokens_seen
