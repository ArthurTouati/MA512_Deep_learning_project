# Twitter Toxicity Detection

This project uses a DistilBERT model to detect toxic content in messages.

## Installation

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Training

To train the model (this will download a sample dataset and fine-tune DistilBERT):

```bash
python train.py
```

The model will be saved to the `model_output` directory.

### Inference

To check if a message is toxic:

```bash
python predict.py "Your message here"
```
