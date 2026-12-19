import sys
import torch

from PySide6.QtCore import Qt
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from tokenizer import OrionTokenizer
from orion_model import OrionTransformer
from knowledge import find_answer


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


class MessageBubble(QFrame):
    def __init__(self, text, is_user=False):
        super().__init__()

        self.setObjectName(
            "UserBubble" if is_user else "AIBubble"
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 12, 16, 12)
        layout.setSpacing(4)

        name = QLabel(
            "DU" if is_user else "ORION AI"
        )

        name.setObjectName("MessageName")

        message = QLabel(text)
        message.setObjectName("MessageText")
        message.setWordWrap(True)
        message.setTextInteractionFlags(
            Qt.TextSelectableByMouse
        )

        layout.addWidget(name)
        layout.addWidget(message)


class OrionAI(QMainWindow):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("ORION AI")
        self.resize(1100, 700)

        self.conversation = []

        self.setup_ui()

        self.add_message(
            "Hallo! Ich bin ORION AI. 🌌\n\n"
            "Mein Knowledge System und mein KI-Gehirn "
            "sind jetzt verbunden. 🧠"
        )

    def setup_ui(self):
        central = QWidget()
        central.setObjectName("Central")
        self.setCentralWidget(central)

        main_layout = QVBoxLayout(central)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        header = QFrame()
        header.setObjectName("Header")

        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(
            24, 18, 24, 18
        )

        title_layout = QVBoxLayout()
        title_layout.setSpacing(2)

        title = QLabel("ORION AI")
        title.setObjectName("Title")

        subtitle = QLabel(
            "Knowledge + Neural Brain"
        )

        subtitle.setObjectName("Subtitle")

        title_layout.addWidget(title)
        title_layout.addWidget(subtitle)

        status = QLabel("● ONLINE")
        status.setObjectName("Status")

        header_layout.addLayout(title_layout)
        header_layout.addStretch()
        header_layout.addWidget(status)

        main_layout.addWidget(header)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarAlwaysOff
        )

        self.chat_widget = QWidget()

        self.chat_layout = QVBoxLayout(
            self.chat_widget
        )

        self.chat_layout.setContentsMargins(
            30, 25, 30, 25
        )

        self.chat_layout.setSpacing(14)
        self.chat_layout.addStretch()

        self.scroll.setWidget(
            self.chat_widget
        )

        main_layout.addWidget(self.scroll)

        input_frame = QFrame()
        input_frame.setObjectName("InputFrame")

        input_layout = QHBoxLayout(
            input_frame
        )

        input_layout.setContentsMargins(
            20, 15, 20, 15
        )

        input_layout.setSpacing(10)

        self.input = QLineEdit()
        self.input.setObjectName("Input")
        self.input.setPlaceholderText(
            "Nachricht an ORION AI..."
        )

        self.input.setMinimumHeight(48)

        self.input.returnPressed.connect(
            self.send_message
        )

        send_button = QPushButton("➤")

        send_button.setObjectName(
            "SendButton"
        )

        send_button.setMinimumSize(
            52, 48
        )

        send_button.clicked.connect(
            self.send_message
        )

        input_layout.addWidget(self.input)
        input_layout.addWidget(send_button)

        main_layout.addWidget(
            input_frame
        )

        self.apply_style()

    def add_message(
        self,
        text,
        is_user=False
    ):
        bubble = MessageBubble(
            text,
            is_user
        )

        self.chat_layout.insertWidget(
            self.chat_layout.count() - 1,
            bubble
        )

        QApplication.processEvents()

        scrollbar = (
            self.scroll.verticalScrollBar()
        )

        scrollbar.setValue(
            scrollbar.maximum()
        )

    def send_message(self):
        text = self.input.text().strip()

        if not text:
            return

        self.add_message(
            text,
            True
        )

        self.input.clear()

        response = self.generate_response(
            text
        )

        self.conversation.append(
            (text, response)
        )

        if len(self.conversation) > 8:
            self.conversation.pop(0)

        self.add_message(
            response
        )

    def generate_response(self, text):
        knowledge_answer = find_answer(text)

        if knowledge_answer:
            return knowledge_answer

        return self.generate_with_brain(
            text
        )

    def generate_with_brain(self, text):
        context = ""

        recent = self.conversation[-4:]

        for user_text, orion_text in recent:
            context += (
                f"Du: {user_text}\n"
            )

            context += (
                f"Orion: {orion_text}\n"
            )

        context += f"Du: {text}\n"
        context += "Orion:"

        tokens = tokenizer.encode(
            context
        )

        if not tokens:
            return (
                "Darauf habe ich gerade "
                "keine Antwort."
            )

        result = tokens[:]

        for _ in range(120):

            current_context = (
                result[-context_size:]
            )

            if len(current_context) < context_size:
                current_context = (
                    [
                        tokenizer.token_to_id["<PAD>"]
                    ]
                    *
                    (
                        context_size
                        - len(current_context)
                    )
                ) + current_context

            input_tensor = torch.tensor(
                [current_context],
                dtype=torch.long
            )

            with torch.no_grad():
                output = model(
                    input_tensor
                )

            logits = (
                output[:, -1, :]
                .squeeze(0)
            )

            for token_id in set(
                result[-40:]
            ):
                logits[token_id] /= 1.2

            logits /= 0.7

            values, indices = torch.topk(
                logits,
                min(6, logits.size(0))
            )

            probabilities = torch.softmax(
                values,
                dim=-1
            )

            selected = torch.multinomial(
                probabilities,
                1
            )

            next_token = (
                indices[selected].item()
            )

            result.append(
                next_token
            )

            decoded = tokenizer.decode(
                result
            )

            if (
                len(decoded)
                >
                len(context) + 20
            ):
                if decoded.endswith(
                    (".", "?", "!")
                ):
                    break

        generated = result[
            len(tokens):
        ]

        response = tokenizer.decode(
            generated
        ).strip()

        response = response.replace(
            "Orion:",
            ""
        ).strip()

        if not response:
            return (
                "Ich weiß darauf noch "
                "keine gute Antwort. 🤔"
            )

        return response

    def apply_style(self):
        self.setStyleSheet("""
            QMainWindow {
                background: #080b14;
            }

            QWidget#Central {
                background: #080b14;
            }

            QFrame#Header {
                background: #0d1220;
                border-bottom: 1px solid #1c2740;
            }

            QLabel#Title {
                color: #f2f6ff;
                font-size: 25px;
                font-weight: 700;
                letter-spacing: 2px;
            }

            QLabel#Subtitle {
                color: #71809c;
                font-size: 12px;
            }

            QLabel#Status {
                color: #65e6a5;
                font-size: 12px;
                font-weight: 700;
            }

            QScrollArea {
                background: #080b14;
                border: none;
            }

            QScrollBar:vertical {
                background: #080b14;
                width: 10px;
                margin: 0;
            }

            QScrollBar::handle:vertical {
                background: #202b42;
                border-radius: 5px;
                min-height: 40px;
            }

            QScrollBar::add-line:vertical,
            QScrollBar::sub-line:vertical {
                height: 0;
            }

            QFrame#UserBubble {
                background: #17233b;
                border: 1px solid #263858;
                border-radius: 14px;
            }

            QFrame#AIBubble {
                background: #101827;
                border: 1px solid #1c2a43;
                border-radius: 14px;
            }

            QLabel#MessageName {
                color: #7084a8;
                font-size: 10px;
                font-weight: 700;
            }

            QLabel#MessageText {
                color: #e8eefc;
                font-size: 14px;
            }

            QFrame#InputFrame {
                background: #0d1220;
                border-top: 1px solid #1c2740;
            }

            QLineEdit#Input {
                background: #111a2b;
                color: #edf3ff;
                border: 1px solid #263653;
                border-radius: 12px;
                padding: 0 16px;
                font-size: 14px;
            }

            QLineEdit#Input:focus {
                border: 1px solid #4d6fa8;
            }

            QPushButton#SendButton {
                background: #182641;
                color: #dce8ff;
                border: 1px solid #30486d;
                border-radius: 12px;
                font-size: 21px;
                font-weight: 700;
            }

            QPushButton#SendButton:hover {
                background: #203253;
            }

            QPushButton#SendButton:pressed {
                background: #111d31;
            }
        """)


if __name__ == "__main__":
    app = QApplication(sys.argv)

    app.setApplicationName(
        "ORION AI"
    )

    font = QFont(
        "Segoe UI",
        10
    )

    app.setFont(font)

    window = OrionAI()
    window.show()

    sys.exit(
        app.exec()
    )