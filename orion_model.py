import torch
import torch.nn as nn

class OrionTransformer(nn.Module):
    def __init__(
        self,
        vocab_size,
        embedding_size=64,
        attention_heads=4,
        layers=2,
        context_size=32,
        dropout=0.1
    ):
        super().__init__()

        self.token_embedding = nn.Embedding(
            vocab_size,
            embedding_size
        )

        self.position_embedding = nn.Embedding(
            context_size,
            embedding_size
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_size,
            nhead=attention_heads,
            dim_feedforward=embedding_size * 2,
            dropout=dropout,
            batch_first=True,
            activation="gelu"
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=layers
        )

        self.output = nn.Linear(
            embedding_size,
            vocab_size
        )

        self.context_size = context_size

    def forward(self, x):
        sequence_length = x.size(1)

        positions = torch.arange(
            sequence_length,
            device=x.device
        )

        x = (
            self.token_embedding(x)
            + self.position_embedding(positions)
        )

        mask = torch.triu(
            torch.ones(
                sequence_length,
                sequence_length,
                device=x.device
            ),
            diagonal=1
        ).bool()

        x = self.transformer(
            x,
            mask=mask
        )

        return self.output(x)


if __name__ == "__main__":
    model = OrionTransformer(
        vocab_size=37
    )

    test_input = torch.randint(
        0,
        37,
        (1, 32)
    )

    output = model(test_input)

    print("ORION AI V0.5 LITE")
    print("------------------")
    print("Input shape:", test_input.shape)
    print("Output shape:", output.shape)
    print(
        "Parameters:",
        sum(p.numel() for p in model.parameters())
    )