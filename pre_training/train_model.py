# The main function for pre_training LLMs
import math

from torch.nn.utils import clip_grad_norm_

from generator import generate_sample
from pre_training.save_parameters import save_parameters
from pre_training.calc_loss import calc_loss_batch
from pre_training.evaluate_model import evaluate_model


def train_model(model, train_loader, val_loader, optimizer, device, num_epochs, eval_freq, eval_iter, start_context,
                tokenizer, warmup_steps, initial_lr, min_lr, writer=None,
                best_checkpoint="gpt2_mini_pretraining_best.pth",
                final_checkpoint="gpt2_mini_model_and_optimizer_pretraining.pth"):
    train_losses, val_losses, track_tokens_seen, track_lrs = [], [], [], []
    tokens_seen, global_step = 0, -1
    best_val_loss, best_step = float("inf"), -1

    # learning rate
    peak_lr = optimizer.param_groups[0]["lr"]
    total_training_steps = len(train_loader) * num_epochs
    lr_increment = (peak_lr - initial_lr) / warmup_steps

    for epoch in range(num_epochs):
        model.train()
        for input_batch, target_batch in train_loader:
            # 1. reset the grad
            optimizer.zero_grad()
            global_step += 1

            # 2. forward propagation and calculate the loss
            loss = calc_loss_batch(input_batch, target_batch, model, device)

            # 3. backward propagation
            loss.backward()
            # gradient clipping (record the gradient norm for plotting)
            if global_step > warmup_steps:
                grad_norm = clip_grad_norm_(model.parameters(), max_norm=1.0)
                if writer is not None:
                    writer.add_scalar("grad_norm", grad_norm.item(), global_step)
            # 4. optimize the parameters
            # learning rate warm_up and cosine decay
            if global_step < warmup_steps:
                lr = initial_lr + global_step * lr_increment
            else:
                progress = ((global_step - warmup_steps) / (total_training_steps - warmup_steps))
                lr = min_lr + (peak_lr - min_lr) * 0.5 * (
                    1 +math.cos(math.pi * progress))
            for param_group in optimizer.param_groups:
                param_group["lr"] = lr
            track_lrs.append(lr)
            optimizer.step()
            tokens_seen += input_batch.numel()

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

                # keep the best-generalizing weights, not just the last epoch's
                if val_loss < best_val_loss:
                    best_val_loss, best_step = val_loss, global_step
                    if best_checkpoint is not None:
                        best_path = save_parameters(
                            model, optimizer,
                            filename=best_checkpoint,
                            include_optimizer=False,
                            extra={
                                "step": global_step,
                                "val_loss": val_loss,
                                "tokens_seen": tokens_seen,
                            },
                        )
                        print(f"  ↳ new best val loss {val_loss:.3f} at step "
                              f"{global_step}, saved {best_path.name}")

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
    if final_checkpoint is not None:
        save_parameters(model, optimizer, filename=final_checkpoint)
    return train_losses, val_losses, track_tokens_seen, track_lrs
