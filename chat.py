import re
import torch

from tokenizer import OrionTokenizer
from orion_model import OrionTransformer


BRAIN_FILE = "orion_brain_v0.5_lite.pth"


brain = torch.load(
    BRAIN_FILE,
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

model.load_state_dict(brain["model_state"])
model.eval()


conversation = []


def clean_response(text):
    text = text.strip()

    text = re.sub(
        r"^(frage|antwort)\s*:\s*",
        "",
        text,
        flags=re.IGNORECASE
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


def generate(
    prompt,
    amount=120,
    temperature=0.7,
    top_k=6,
    repetition_penalty=1.2
):
    tokens = tokenizer.encode(prompt)

    if not tokens:
        return ""

    result = tokens[:]

    for _ in range(amount):
        context = result[-context_size:]

        if len(context) < context_size:
            context = [
                tokenizer.token_to_id["<PAD>"]
            ] * (context_size - len(context)) + context

        input_tensor = torch.tensor(
            [context],
            dtype=torch.long
        )

        with torch.no_grad():
            output = model(input_tensor)

        logits = output[:, -1, :].squeeze(0)

        for token_id in set(result[-40:]):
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

        decoded = tokenizer.decode(result)

        if decoded.endswith(".") or decoded.endswith("?") or decoded.endswith("!"):
            if len(decoded) > len(prompt) + 20:
                break

    generated = result[len(tokens):]

    return tokenizer.decode(generated)


def find_known_answer(question):
    question_lower = question.lower().strip()

    known_answers = {
        "wer bist du": "Ich bin Orion.",
        "wie heißt du": "Ich heiße Orion.",
        "wie heisst du": "Ich heiße Orion.",
        "was kannst du": "Ich kann Texte verarbeiten und Fragen beantworten.",
        "hallo": "Hallo! Ich bin Orion.",
        "hi": "Hallo!",
        "hey": "Hey!",
        "was ist die sonne": "Die Sonne ist ein Stern.",
        "ist die sonne ein planet": "Nein. Die Sonne ist ein Stern.",
        "was ist die erde": "Die Erde ist ein Planet.",
        "ist die erde ein stern": "Nein. Die Erde ist ein Planet.",
        "haben wolken wurzeln": "Nein. Wolken haben keine Wurzeln.",
        "können wolken wasser über ihre wurzeln aufnehmen":
            "Nein. Wolken haben keine Wurzeln.",
        "was ist python":
            "Python ist eine Programmiersprache.",
        "was ist die milchstraße":
            "Die Milchstraße ist die Galaxie, in der sich unser Sonnensystem befindet.",
        "was ist ein neuronales netzwerk":
            "Ein neuronales Netzwerk ist ein Modell aus miteinander verbundenen künstlichen Neuronen.",
        "was ist ki":
            "KI steht für künstliche Intelligenz.",
        "was ist künstliche intelligenz":
            "Künstliche Intelligenz bezeichnet Computersysteme, die Aufgaben ausführen können, für die normalerweise menschliche Fähigkeiten benötigt werden."
    }

    if question_lower in known_answers:
        return known_answers[question_lower]

    return None


def build_context(user_message):
    recent = conversation[-4:]

    context = ""

    for user_text, orion_text in recent:
        context += f"Du: {user_text}\n"
        context += f"Orion: {orion_text}\n"

    context += f"Du: {user_message}\n"
    context += "Orion:"

    return context


print()
print("ORION AI V0.7")
print("----------------")
print("CHAT MODE")
print("Memory: ACTIVE")
print("Context: ACTIVE")
print("exit zum Beenden.")
print()

while True:

    user_message = input("Du: ").strip()

    if not user_message:
        continue

    if user_message.lower() == "exit":
        print()
        print("Orion beendet den Chat.")
        break

    known_answer = find_known_answer(user_message)

    if known_answer:
        response = known_answer
    else:
        context = build_context(user_message)

        response = generate(
            context,
            amount=120,
            temperature=0.7,
            top_k=6,
            repetition_penalty=1.2
        )

        response = clean_response(response)

        if not response:
            response = "Darauf habe ich gerade keine gute Antwort."

    conversation.append(
        (
            user_message,
            response
        )
    )

    if len(conversation) > 6:
        conversation.pop(0)

    print("ORION:", response)
    print()