import os
import torch

from dotenv import load_dotenv
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent

load_dotenv(PROJECT_ROOT / ".env.local")

HF_TOKEN = os.getenv("HF_TOKEN")

if not HF_TOKEN:
    raise RuntimeError("HF_TOKEN was not found. Check your .env.local file.")


MODEL_REPO = "Emoray/sms-spam-distilbert"


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


tokenizer = AutoTokenizer.from_pretrained(
    MODEL_REPO,
    token=HF_TOKEN
)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_REPO,
    token=HF_TOKEN
)

model.to(device)
model.eval()

MAX_LENGTH = 128

def predict_distilbert(message: str):

    inputs = tokenizer(
        message,
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt"
    )

    inputs = {key: value.to(device) for key, value in inputs.items()}

    with torch.inference_mode():
        outputs = model(**inputs)

        probabilities = torch.softmax(outputs.logits, dim=1)
        spam_probability = probabilities[0, 1].item()

    prediction = int(torch.argmax(outputs.logits, dim=1).item())

    label = "spam" if prediction == 1 else "ham"

    return {
        "message": message,
        "spam_probability": spam_probability,
        "prediction": prediction,
        "label": label
    }