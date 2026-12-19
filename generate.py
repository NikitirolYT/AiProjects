import torch

from tokenizer import OrionTokenizer
from orion_model import OrionTransformer

brain = torch.load(
    "orion_brain_v0.5_lite.pth",
    map_location="cpu",
    weights_only=False
)

tokenizer = OrionTokenizer()

tokenizer.token_to_id = brain["token_to_id"]

tokenizer.id_to_token = {
    int(k): v
    for k, v in brain["id_to_token"].items()
}

context_size = brain["context_size"]

model = OrionTransformer(
    vocab_size=len(tokenizer.token_to_id),
    context_size=context_size
)

model.load_state_dict(
    brain["model_state"]
)

model.eval()


def generate(
    prompt,
    amount=150,
    temperature=0.8,
    top_k=8,
    repetition_penalty=1.15
):
    tokens = tokenizer.encode(prompt)

    original_length = len(tokens)

    if len(tokens) < context_size:
        tokens = [
            tokenizer.token_to_id["<PAD>"]
        ] * (context_size - len(tokens)) + tokens

    result = tokens[:]

    for _ in range(amount):
        context = result[-context_size:]

        input_tensor = torch.tensor(
            [context],
            dtype=torch.long
        )

        with torch.no_grad():
            output = model(input_tensor)

        logits = output[:, -1, :].squeeze(0)

        for token_id in set(result[-30:]):
            logits[token_id] /= repetition_penalty

        logits = logits / temperature

        values, indices = torch.topk(
            logits,
            min(top_k, logits.size(0))
        )

        probabilities = torch.softmax(
            values,
            dim=-1
        )

        selected = torch.multinomial(
            probabilities,
            1
        )

        next_token = indices[selected].item()

        result.append(next_token)

    generated = result[
        max(context_size, original_length):
    ]

    return tokenizer.decode(generated)


print("ORION AI V0.6")
print("----------------")
print("Transformer Language Model")
print("Temperature + Top-K + Repetition Control")
print("exit zum Beenden.")
print()

while True:
    prompt = input("Du: ")

    if prompt.lower() == "exit":
        break

    response = generate(prompt)

    print("ORION:", response)
    print()