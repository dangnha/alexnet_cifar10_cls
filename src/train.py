import torch
import torch.nn as nn
import torch.optim as optim
from model import AlexNet
from preprocess import get_dataloaders

def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    trainloader, testloader = get_dataloaders()
    print("Data loaders are ready.")
    model = AlexNet().to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    print("Starting training...")
    # Training
    for epoch in range(5): # Thử nghiệm với 5 epoch
        model.train()
        for i, (images, labels) in enumerate(trainloader):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
        
        # Evaluation sau mỗi epoch
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in testloader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        print(f"Epoch {epoch+1}: Accuracy {100 * correct / total}%")

    # Save Model
    torch.save(model.state_dict(), "models/alexnet_cifar10.pth")

if __name__ == "__main__":
    train()