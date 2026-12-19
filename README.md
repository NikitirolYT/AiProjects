# Build Your Own AI

An open-source starting point for building and training your own Transformer-based language model using Python and PyTorch.

This repository provides a basic AI architecture, tokenizer, training pipeline, knowledge system, and a desktop chat interface.

The goal is to give developers a starting point for experimenting with language models, custom datasets, and conversational AI.

**The original trained model is not included.** The repository contains the project structure and the tools needed to build and train your own model.

## Features

- Transformer-based language model
- Custom tokenizer and vocabulary generation
- PyTorch-based training pipeline
- General text training
- Conversation-specific training data
- Knowledge-based response system
- Desktop chat interface built with PySide6
- Configurable model architecture
- Automatic model checkpoint saving

## Project Structure

| File | Description |
|---|---|
| `train.py` | Main training script. |
| `tokenizer.py` | Handles tokenization and vocabulary creation. |
| `orion_model.py` | Contains the Transformer architecture. |
| `knowledge.py` | Provides predefined knowledge-based answers. |
| `data.txt` | General training dataset. |
| `conversation_data.txt` | Conversational training dataset. |
| `chat.py` | Desktop chat application. |

## Requirements

- Python 3.10+
- PyTorch
- PySide6

Install the dependencies:

```bash
pip install torch PySide6
```

## Getting Started

### 1. Clone the repository

```bash
git clone YOUR_REPOSITORY_URL
cd YOUR_PROJECT_FOLDER
```

### 2. Prepare your training data

**`data.txt`**

Contains general training text. Add words, sentences, and other examples to expand the training material.

**`conversation_data.txt`**

Contains conversation-related examples. This dataset helps the model learn conversational language patterns.

Both files are automatically combined during training.

### 3. Train your model

Run:

```bash
python train.py
```

The training pipeline:

1. Loads both datasets.
2. Builds the vocabulary.
3. Encodes the training text.
4. Creates input and target sequences.
5. Initializes the Transformer.
6. Trains the model using PyTorch.
7. Displays the training loss.
8. Saves the trained model and vocabulary.

### 4. Start the chat interface

After training, configure the model checkpoint filename in `chat.py`:

```python
BRAIN_FILE = "orion_brain_v0.8.pth"
```

Then start the application:

```bash
python chat.py
```

The desktop interface allows you to interact with your trained model.

## How the Chat System Works

The chat application combines two response systems:

**1. Knowledge System**

The application first checks whether the `knowledge.py` system contains a matching predefined answer.

**2. Neural Language Model**

If no knowledge-based answer is found, the application uses the trained Transformer to generate a response.

The conversation history is also included in the generation context, allowing the model to use recent messages when generating responses.

## Model Configuration

The default training configuration:

| Parameter | Value |
|---|---:|
| Embedding size | 128 |
| Attention heads | 4 |
| Transformer layers | 3 |
| Context size | 64 |
| Dropout | 0.1 |
| Batch size | 16 |
| Learning rate | 0.0005 |
| Epochs | 100 |

These settings can be changed in `train.py`.

## Training Method

The model uses next-token prediction.

It learns to predict the next token based on previously provided tokens.

The training process uses:

- Transformer architecture
- Multi-head attention
- Cross-entropy loss
- AdamW optimizer
- Backpropagation
- Gradient clipping

## Customization

You can experiment with the entire project:

- Add your own training data.
- Expand the vocabulary.
- Modify the Transformer architecture.
- Change training parameters.
- Add predefined knowledge.
- Customize the desktop interface.
- Experiment with conversation handling.

## Important Notes

- The original trained model is not included.
- Training initializes a new model from scratch.
- The chat interface requires a compatible trained checkpoint.
- The knowledge system and neural model are separate response components.
- Model quality depends on the training data, architecture, and training process.

## License

See the repository's LICENSE file for usage and redistribution terms.
