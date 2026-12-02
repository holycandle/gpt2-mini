# evaluate the model
import torch

from pre_training.calc_loss import calc_loss_loader


def evaluate_model(model, train_loader, val_loader, device, eval_iter):
    model.eval()
    with torch.no_grad():
        # both the train_loss and val_loss are needed, but train data used at eval mode to compare
        train_loss = calc_loss_loader(train_loader, model, device, num_batches=eval_iter)
        val_loss = calc_loss_loader(val_loader, model, device, num_batches=eval_iter)
    model.train()
    return train_loss, val_loss