# Validation loop
import argparse
import torch
import torch.nn as nn


def validate(model, val_loader, criterion, device):
    model.eval()
    val_loss = 0

    correct, total = 0, 0

    with torch.no_grad():
        for batch_idx, (inputs, targets) in enumerate(val_loader):
            inputs, targets = inputs.to(device), targets.to(device)

            outputs = model(inputs)
            loss = criterion(outputs, targets)

            val_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

    val_loss = val_loss / len(val_loader)
    val_accuracy = 100. * correct / total

    print(f'Validation Loss: {val_loss:.6f} Acc: {val_accuracy:.2f}%')
    return val_loss, val_accuracy


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a trained CustomNet checkpoint.")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best_model.pth")
    parser.add_argument("--data-dir", type=str, default="dataset/tiny-imagenet-200")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=2)
    return parser.parse_args()


def main():
    from data.dataloader_lab2 import get_dataloaders
    from models.customnet_lab2 import CustomNet

    args = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = CustomNet().to(device)
    state_dict = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)

    _, val_loader = get_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    criterion = nn.CrossEntropyLoss()
    validate(model, val_loader, criterion, device)


if __name__ == '__main__':
    main()
