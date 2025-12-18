from fastapi import FastAPI, UploadFile, File
import torch
from PIL import Image
import io
import torchvision.transforms as transforms
from src.model import AlexNet

app = FastAPI()

# Load Model
device = torch.device("cpu")
model = AlexNet()
model.load_state_dict(torch.load("models/alexnet_cifar10.pth", map_location=device))
model.eval()

classes = ('plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck')

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    img_bytes = await file.read()
    image = Image.open(io.BytesIO(img_bytes)).convert('RGB')
    
    transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    ])
    
    input_tensor = transform(image).unsqueeze(0)
    with torch.no_grad():
        output = model(input_tensor)
        _, predicted = torch.max(output, 1)
        
    return {"prediction": classes[predicted.item()]}