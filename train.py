import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

from tokenizer import OrionTokenizer
from orion_model import OrionTransformer


with open("data.txt", "r", encoding="utf-8") as file:
    general_text = file.read().lower()


with open("conversation_data.txt", "r", encoding="utf-8") as file:
    conversation_text = file.read().lower()


text = general_text + "\n" + conversation_text


tokenizer = OrionTokenizer()
tokenizer.build_vocab(text)

data = tokenizer.encode(text)


context_size = 64

inputs = []
targets = []


for i in range(len(data) - context_size):

    inputs.append(
        data[i:i + context_size]
    )

    targets.append(
        data[i + 1:i + context_size + 1]
    )


inputs = torch.tensor(
    inputs,
    dtype=torch.long
)

targets = torch.tensor(
    targets,
    dtype=torch.long
)


dataset = TensorDataset(
    inputs,
    targets
)


batch_size = 16

loader = DataLoader(
    dataset,
    batch_size=batch_size,
    shuffle=True
)


model = OrionTransformer(
    vocab_size=tokenizer.vocab_size,
    embedding_size=128,
    attention_heads=4,
    layers=3,
    context_size=context_size,
    dropout=0.1
)


loss_function = nn.CrossEntropyLoss()


optimizer = optim.AdamW(
    model.parameters(),
    lr=0.0005
)


epochs = 100


print()
print("ORION AI V0.8 TRAINING")
print("----------------------")
print()
print("General Data:       ON")
print("Conversation Data:  ON")
print()
print("Vocabulary:", tokenizer.vocab_size)
print("Context size:", context_size)
print("Training samples:", len(dataset))
print("Batch size:", batch_size)
print("Batches per epoch:", len(loader))
print(
    "Parameters:",
    sum(p.numel() for p in model.parameters())
)
print()
print("Training gestartet...")
print()


for epoch in range(epochs):

    model.train()

    total_loss = 0.0

    for batch_inputs, batch_targets in loader:

        optimizer.zero_grad()

        output = model(batch_inputs)

        loss = loss_function(
            output.reshape(
                -1,
                tokenizer.vocab_size
            ),
            batch_targets.reshape(-1)
        )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            1.0
        )

        optimizer.step()

        total_loss += loss.item()


    average_loss = (
        total_loss / len(loader)
    )

    print(
        f"Epoch {epoch + 1}/{epochs} | "
        f"Loss: {average_loss:.4f}"
    )


torch.save(
    {
        "model_state": model.state_dict(),
        "token_to_id": tokenizer.token_to_id,
        "id_to_token": tokenizer.id_to_token,
        "context_size": context_size
    },
    "orion_brain_v0.8.pth"
)


print()
print("TRAINING ABGESCHLOSSEN")
print("ORION V0.8 GESPEICHERT")
print()