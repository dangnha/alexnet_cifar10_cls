# AlexNet CIFAR-10 Classification Project

This project implements the **AlexNet** convolutional neural network model for image classification on the **CIFAR-10** dataset. The project includes source code for model training, a **FastAPI** server for inference, and a **Dockerfile** for application containerization.

## 📂 Project Structure

```
alexnet_cifar10_cls/
├── app/
│   └── main.py          # Source code for the FastAPI server
├── data/                # Directory for data (automatically downloaded)
├── models/              # Directory for trained models (.pth)
├── src/
│   ├── model.py         # AlexNet architecture definition
│   ├── preprocess.py    # Data processing functions and DataLoaders
│   ├── train.py         # Model training script
│   └── evaluate.py      # Evaluation script (if available)
├── Dockerfile           # Docker image configuration
├── requirements.txt     # Required Python libraries
└── README.md
```

## 🛠️ System Requirements

- Python 3.ãã
- PyTorch
- FastAPI & Uvicorn (for API)
- Docker (optional)

Install necessary libraries:

```bash
pip install -r requirements.txt
```

## 🚀 Running Instructions

### 1. Model Training

To train the model, you need to run the `train.py` script.
*Note: This script is intended to be run from the `src` directory but saves the model outside. You may need to adjust the model save path in the code or run it from the root directory if you modify the imports.*

Recommended way to run:

```bash
cd alexnet_cifar10_cls
# Ensure you are in the project root
# If running the script directly inside src:
cd src
python train.py
```
After training completes, the model weights file will be saved at `models/alexnet_cifar10.pth` (or you may need to move it there if the script saves it in the wrong location).

### 2. Run API Server

Start the inference server using Uvicorn:

```bash
# From the root directory (alexnet_cifar10_cls)
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

The server will run at `http://localhost:8000`.

### 3. API Usage

You can access the interactive FastAPI documentation (Swagger UI) to test the API:

- Open your browser and go to: [http://localhost:8000/docs](http://localhost:8000/docs)
- Use the `/predict` endpoint to upload an image file and receive the prediction result.

Or use `curl`:

```bash
curl -X 'POST' \
  'http://localhost:8000/predict' \
  -H 'accept: application/json' \
  -H 'Content-Type: multipart/form-data' \
  -F 'file=@/path/to/your/image.jpg;type=image/jpeg'
```

## 🐳 Docker

The project includes a `Dockerfile` for easy packaging and deployment.

### Build Docker Image

```bash
docker build -t alexnet-cifar10-api .
```

### Run Docker Container

```bash
docker run -d -p 8000:8000 alexnet-cifar10-api
```

The application will be available at `http://localhost:8000`.

## 📝 Additional Information

- **Dataset**: CIFAR-10 (10 classes: plane, car, bird, cat, deer, dog, frog, horse, ship, truck).
- **Model**: AlexNet customized for the 32x32 input size of CIFAR-10.
- **Transform**: Images are resized to 32x32 and normalized according to the mean/std of CIFAR-10.
