import torch
import torchvision
import torchvision.transforms as transforms

def get_dataloaders(batch_size=64):
    # Chuẩn hóa dữ liệu theo Mean/Std của CIFAR10
    transform = transforms.Compose([
        transforms.Resize((32, 32)), # AlexNet tùy chỉnh cho 32x32
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    ])

    trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, shuffle=True)

    testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
    testloader = torch.utils.data.DataLoader(testset, batch_size=batch_size, shuffle=False)

    print("Complete")
    return trainloader, testloader