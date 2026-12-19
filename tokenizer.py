class OrionTokenizer:
    def __init__(self):
        self.special_tokens = {
            "<PAD>": 0,
            "<UNK>": 1,
            "<BOS>": 2,
            "<EOS>": 3
        }

        self.token_to_id = dict(self.special_tokens)
        self.id_to_token = {v: k for k, v in self.token_to_id.items()}

    def build_vocab(self, text):
        characters = sorted(set(text.lower()))

        for character in characters:
            if character not in self.token_to_id:
                token_id = len(self.token_to_id)
                self.token_to_id[character] = token_id
                self.id_to_token[token_id] = character

    def encode(self, text):
        return [
            self.token_to_id.get(
                character,
                self.token_to_id["<UNK>"]
            )
            for character in text.lower()
        ]

    def decode(self, token_ids):
        result = []

        for token_id in token_ids:
            token = self.id_to_token.get(token_id, "")

            if token in self.special_tokens:
                continue

            result.append(token)

        return "".join(result)

    @property
    def vocab_size(self):
        return len(self.token_to_id)


if __name__ == "__main__":
    tokenizer = OrionTokenizer()

    training_text = """
    hallo ich bin orion
    ich bin eine künstliche intelligenz
    mein name ist orion
    """

    tokenizer.build_vocab(training_text)

    text = "hallo orion"

    encoded = tokenizer.encode(text)
    decoded = tokenizer.decode(encoded)

    print("ORION CHARACTER TOKENIZER")
    print("------------------------")
    print("Text:", text)
    print("Encoded:", encoded)
    print("Decoded:", decoded)
    print("Vocabulary:", tokenizer.vocab_size)