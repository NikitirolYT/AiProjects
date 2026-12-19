import re


STOPWORDS = {
    "was", "ist", "die", "der", "das", "ein", "eine",
    "einer", "einem", "einen", "und", "oder", "wie",
    "wer", "du", "bist", "kannst", "ich", "zu", "von",
    "im", "in", "den", "dem", "des"
}


KNOWLEDGE = [
    {
        "keywords": ["wolken", "wurzeln"],
        "answer": "Nein. Wolken haben keine Wurzeln. Sie bestehen hauptsächlich aus winzigen Wassertröpfchen oder Eiskristallen in der Atmosphäre."
    },
    {
        "keywords": ["erde", "planet"],
        "answer": "Die Erde ist ein Planet und umkreist die Sonne."
    },
    {
        "keywords": ["erde", "stern"],
        "answer": "Nein. Die Erde ist kein Stern, sondern ein Planet."
    },
    {
        "keywords": ["python"],
        "answer": "Python ist eine Programmiersprache, die unter anderem für Softwareentwicklung, Datenverarbeitung und künstliche Intelligenz verwendet wird."
    },
    {
        "keywords": ["milchstraße"],
        "answer": "Die Milchstraße ist die Galaxie, in der sich unser Sonnensystem befindet."
    },
    {
        "keywords": ["neuronales", "netzwerk"],
        "answer": "Ein neuronales Netzwerk ist ein maschinelles Lernmodell, das aus miteinander verbundenen künstlichen Neuronen besteht."
    },
    {
        "keywords": ["künstliche", "intelligenz"],
        "answer": "Künstliche Intelligenz bezeichnet Computersysteme, die Aufgaben ausführen können, für die normalerweise menschliche Fähigkeiten benötigt werden."
    },
    {
        "keywords": ["wasser", "mensch"],
        "answer": "Wasser ist für Menschen lebenswichtig und wird unter anderem für viele biologische Prozesse benötigt."
    },
    {
        "keywords": ["orion", "wer"],
        "answer": "Ich bin Orion."
    },
    {
        "keywords": ["orion", "name"],
        "answer": "Mein Name ist Orion."
    },
    {
        "keywords": ["orion", "kannst"],
        "answer": "Ich kann Texte verarbeiten, Informationen aus meinem Wissenssystem verwenden und mit dir chatten."
    }
]


def normalize(text):
    text = text.lower()

    text = text.replace("ä", "ae")
    text = text.replace("ö", "oe")
    text = text.replace("ü", "ue")
    text = text.replace("ß", "ss")

    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def load_data_file(filename="data.txt"):
    try:
        with open(filename, "r", encoding="utf-8") as file:
            text = file.read()
    except FileNotFoundError:
        return []

    entries = []

    pattern = re.compile(
        r"Frage:\s*(.*?)\s*Antwort:\s*(.*?)(?=\nFrage:|\Z)",
        re.IGNORECASE | re.DOTALL
    )

    matches = pattern.findall(text)

    for question, answer in matches:
        question = question.strip()
        answer = answer.strip()

        if not question or not answer:
            continue

        normalized_question = normalize(question)

        keywords = [
            word
            for word in normalized_question.split()
            if word not in STOPWORDS
        ]

        if keywords:
            entries.append({
                "keywords": keywords,
                "answer": answer
            })

    return entries


def find_answer(question):
    normalized_question = normalize(question)

    question_words = [
        word
        for word in normalized_question.split()
        if word not in STOPWORDS
    ]

    is_definition_question = any(
        phrase in normalized_question
        for phrase in [
            "was ist",
            "was sind",
            "wer ist",
            "was bedeutet"
        ]
    )

    is_yes_no_question = any(
        normalized_question.startswith(word)
        for word in [
            "ist",
            "sind",
            "hat",
            "haben",
            "kann",
            "können"
        ]
    )

    all_knowledge = KNOWLEDGE + load_data_file()

    best_answer = None
    best_score = 0

    for entry in all_knowledge:
        keywords = entry["keywords"]

        score = 0

        for keyword in keywords:
            if keyword in question_words:
                score += 10
            elif keyword in normalized_question:
                score += 5

        if is_definition_question:
            if "planet" in keywords or "stern" in keywords:
                score -= 2

        if is_yes_no_question:
            if "planet" in keywords or "stern" in keywords:
                score += 2

        if score > best_score:
            best_score = score
            best_answer = entry["answer"]

    if best_score == 0:
        return None

    return best_answer


if __name__ == "__main__":
    print()
    print("ORION KNOWLEDGE SYSTEM")
    print("----------------------")

    questions = [
        "Haben Wolken Wurzeln?",
        "Was ist Python?",
        "Was ist die Erde?",
        "Was ist die Sonne?",
        "Ist die Sonne ein Planet?",
        "Wer bist du?"
    ]

    for question in questions:
        print()
        print("Frage:", question)
        print("Antwort:", find_answer(question))