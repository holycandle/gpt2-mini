# Finetuning the model to classify spam
from post_training.classification_finetuning.cal_accuracy_loader import calc_accuracy_loader
from post_training.classification_finetuning.calc_loss import calc_loss_batch
from post_training.classification_finetuning.evaluate_model import evaluate_model


def train_classifier_simple(model, train_loader, val_loader, optimizer, device,
num_epochs, eval_freq, eval_iter, tokenizer, writer=None):
    # Initialize lists to track losses and examples seen
    train_losses, val_losses, train_accs, val_accs = [], [], [], []
    examples_seen, global_step = 0, -1

    # Main training loop
    for epoch in range(num_epochs):
        model.train()

        for input_batch, target_batch in train_loader:
            # 1. reset gradient
            optimizer.zero_grad()
            # 2. calculate the loss
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            # 3. backward propagation
            loss.backward()
            optimizer.step()
            # 4. track the example quantity
            examples_seen += input_batch.shape[0]
            global_step += 1

            # evaluation stage
            if global_step % eval_freq == 0:
                train_loss, val_loss = evaluate_model(
                    model, train_loader, val_loader, device, eval_iter)
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                print(f"Ep {epoch+1} (Step {global_step:06d}): "
                      f"Train loss {train_loss:.3f}, Val loss {val_loss:.3f}")

                # record loss to tensorboard
                if writer is not None:
                    writer.add_scalar("loss/train", train_loss, global_step)
                    writer.add_scalar("loss/val", val_loss, global_step)
                    writer.add_scalar("loss/train_by_examples", train_loss, examples_seen)  # global_step -> tokens_seen
                    writer.add_scalar("loss/val_by_examples", val_loss, examples_seen)
                    writer.add_scalar("lr", optimizer.param_groups[0]["lr"], global_step)

        # calculate the accuracy each epoch
        train_accuracy = calc_accuracy_loader(
            train_loader, model, device, num_batches=eval_iter
        )
        val_accuracy = calc_accuracy_loader(
            val_loader, model, device, num_batches=eval_iter
        )
        if writer is not None:
            writer.add_scalar("accuracy/train", train_accuracy, epoch + 1)
            writer.add_scalar("accuracy/val", val_accuracy, epoch + 1)
        print(f"Training accuracy: {train_accuracy*100:.2f}% | ", end="")
        print(f"Validation accuracy: {val_accuracy*100:.2f}%")
        train_accs.append(train_accuracy)
        val_accs.append(val_accuracy)

    return train_losses, val_losses, train_accs, val_accs, examples_seen


