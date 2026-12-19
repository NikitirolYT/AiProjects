# Build Your Own AI

An open-source project structure for building, training, and experimenting with your own Transformer-based language model.

This repository provides the essential components for creating a small language model from scratch, including a tokenizer, Transformer architecture, training pipeline, text generation, conversation handling, and a desktop chat interface.

The original trained model is not included. You get the source code and training infrastructure to build and train your own model.

## Features

- Transformer-based language model built with PyTorch
- Character-level tokenizer
- Automatic vocabulary generation
- Customizable training datasets
- Next-token prediction training
- Conversation-based training
- Text generation with temperature and Top-K sampling
- Repetition penalty
- Conversation context handling
- Optional knowledge-based response system
- Desktop chat interface built with PySide6
- Automatic model checkpoint saving

## Project Structure

| File | Description |
|---|---|
| `train.py` | Main model training pipeline. |
| `orion_model.py` | Transformer model architecture. |
| `tokenizer.py` | Character-level tokenizer and vocabulary management. |
| `generate.py` | Interactive text generation through the terminal. |
| `chat.py` | Command-line conversational interface. |
| `main.py` | Graphical desktop chat application. |
| `knowledge.py` | Additional knowledge-based answer matching system. |
| `data.txt` | General training dataset. |
| `conversation_data.txt` | Conversation training dataset. |
| `requirements.txt` | Python dependencies. |

## Requirements

- Python 3.10 or newer
- PyTorch
- PySide6

Install the dependencies:

```bash
pip install -r requirements.txt
```

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/NikitirolYT/AiProjects.git
cd AiProjects
```

### 2. Prepare your datasets

The project uses two main training datasets.

**data.txt**

Contains general text used to train the language model.

You can add:
- Words
- Sentences
- General knowledge
- Explanations
- Other text examples

**conversation_data.txt**

Contains conversational examples.

It helps the model learn conversational patterns, such as:
- Greetings
- Questions and answers
- Common responses
- Conversation structure

Both datasets are automatically combined during training.

### 3. Train your model

Run the training script:

```bash
python train.py
```

The training pipeline automatically:

1. Loads both datasets.
2. Builds a vocabulary.
3. Converts text into tokens.
4. Creates input and target sequences.
5. Initializes a new Transformer model.
6. Trains the model using PyTorch.
7. Displays the training loss.
8. Saves the trained model checkpoint.

The default output file is:

```text
orion_brain_v0.8.pth
```

### 4. Start the graphical interface

After training, run:

```bash
python main.py
```

The desktop application provides a graphical chat interface where you can interact with your trained model.

The application combines neural text generation with the additional knowledge system.

### 5. Alternative: Terminal interfaces

The repository also includes two terminal-based alternatives.

**Text Generation**

```bash
python generate.py
```

Provides direct text generation from a prompt.

**Conversational Chat**

```bash
python chat.py
```

Provides a command-line chat experience with conversation history and predefined responses.

Note: These older scripts currently reference an older model checkpoint filename. Update their checkpoint paths to use your newly trained model before running them.

## Model Architecture

The Transformer implementation uses:

- Token embeddings
- Positional embeddings
- Transformer encoder layers
- Multi-head self-attention
- Causal attention masking
- GELU activation
- Dropout
- Linear output projection

The model predicts the next token based on the preceding context.

## Default Training Configuration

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
| Optimizer | AdamW |
| Loss function | CrossEntropyLoss |

All these parameters can be modified in `train.py`.

## Text Generation

The generation scripts support several sampling parameters:

| Parameter | Description |
|---|---|
| Temperature | Controls randomness during generation. |
| Top-K | Limits token selection to the most likely candidates. |
| Repetition penalty | Reduces repeated token selection. |
| Amount | Controls the maximum number of generated tokens. |

These settings can be adjusted to experiment with different generation behaviors.

## Knowledge System

`knowledge.py` provides an additional rule-based answer matching system.

It can search for predefined question-and-answer entries and return matching answers.

The current implementation can read structured entries from `data.txt` using this format:

```text
Frage: What is Python?
Antwort: Python is a programming language.
```

The current general training dataset primarily contains plain text, so it does not automatically populate this question-and-answer system.

The knowledge system is separate from the Transformer and can be extended independently.

## Customization

You are encouraged to experiment with the project.

Possible modifications include:

- Adding your own datasets.
- Expanding the vocabulary.
- Changing the model architecture.
- Increasing the context size.
- Adjusting training parameters.
- Improving text generation.
- Adding new knowledge entries.
- Modifying the graphical interface.
- Building your own conversational system.

## Important Notes

- The original trained model is not included.
- Training initializes a new model with randomly initialized weights.
- The resulting model is a small experimental language model, not a production-scale LLM.
- The quality of generated text depends heavily on the training data and model configuration.
- A compatible trained checkpoint is required for model inference.
- Training and inference must use the same tokenizer vocabulary.

## License

See the repository's LICENSE file for usage and redistribution terms.
