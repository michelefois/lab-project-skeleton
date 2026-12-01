# Training loop
import argparse
import os
import matplotlib.pyplot as plt
import wandb
import torch
import torch.nn as nn

from models.customnet_lab2 import CustomNet
from data.dataloader_lab2 import get_dataloaders
from eval import validate
from utils.visualize import plot_training_curves, visualize_samples


def parse_args():
    parser = argparse.ArgumentParser(description="Train CustomNet on Tiny ImageNet-200.")
    parser.add_argument("--data-dir", type=str, default="dataset/tiny-imagenet-200")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--project", type=str, default="tiny-imagenet-lab")
    parser.add_argument("--run-name", type=str, default="customnet-run")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    return parser.parse_args()


def train(epoch, model, train_loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (inputs, targets) in enumerate(train_loader):
        inputs, targets = inputs.to(device), targets.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()

    train_loss = running_loss / len(train_loader)
    train_accuracy = 100. * correct / total
    print(f'Train Epoch: {epoch} Loss: {train_loss:.6f} Acc: {train_accuracy:.2f}%')
    return train_loss, train_accuracy


def main():
    args = parse_args()

    # Inizializza W&B come mostrato nelle slide
    wandb.init(
        project=args.project,
        name=args.run_name,
        config={
            "architecture": "CustomNet",
            "dataset": "TinyImageNet-200",
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.lr,
            "momentum": args.momentum,
            "num_workers": args.num_workers,
            "optimizer": "SGD",
        },
    )

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train_loader, val_loader = get_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    os.makedirs(args.checkpoint_dir, exist_ok=True)

    sample_fig = visualize_samples(
        train_loader,
        num_classes=10,
        save_path=os.path.join(args.checkpoint_dir, "sample_images.png"),
    )
    wandb.log({"sample_images": wandb.Image(sample_fig)})
    plt.close(sample_fig)

    # Inizializzazione modello, funzione di costo e ottimizzatore
    model = CustomNet().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=args.momentum)

    best_acc = 0.0
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train(epoch, model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = validate(model, val_loader, criterion, device)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        # Log metriche su W&B
        wandb.log({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
        })

        # Salva il checkpoint migliore
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), os.path.join(args.checkpoint_dir, "best_model.pth"))

    curves_fig = plot_training_curves(
        history,
        save_path=os.path.join(args.checkpoint_dir, "training_curves.png"),
    )
    wandb.log({"training_curves": wandb.Image(curves_fig)})
    plt.close(curves_fig)

    print(f'Best validation accuracy: {best_acc:.2f}%')
    wandb.finish()


if __name__ == '__main__':
    main()
