import torch
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
import sys

def predict(text, model_path="./model_output"):
    tokenizer = DistilBertTokenizer.from_pretrained(model_path)
    model = DistilBertForSequenceClassification.from_pretrained(model_path)

    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    
    with torch.no_grad():
        logits = model(**inputs).logits
    
    predicted_class_id = logits.argmax().item()
    
    # tweet_eval 'offensive' labels: 0 -> non-offensive, 1 -> offensive
    labels = {0: "Safe", 1: "Toxic/Offensive"}
    
    return labels[predicted_class_id], torch.nn.functional.softmax(logits, dim=-1)[0].tolist()

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict.py \"Your message here\"")
        sys.exit(1)
        
    message = sys.argv[1]
    label, probs = predict(message)
    print(f"Message: {message}")
    print(f"Prediction: {label}")
    print(f"Confidence: {max(probs):.4f}")
