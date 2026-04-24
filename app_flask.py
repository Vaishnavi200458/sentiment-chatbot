from flask import Flask, render_template, request, jsonify
import torch
import torch.nn as nn
import joblib
import random
import string
import nltk
from nltk.corpus import stopwords

app = Flask(__name__)

class EmotionModel(nn.Module):
    def __init__(self, input_size, num_classes):
        super().__init__()
        self.fc1 = nn.Linear(input_size, 128)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

vectorizer = joblib.load("vectorizer.pkl")
encoder = joblib.load("encoder.pkl")

model = EmotionModel(5000, 6)
model.load_state_dict(torch.load("emotion_model.pth", map_location=torch.device("cpu")))
model.eval()

try:
    stop_words = set(stopwords.words("english"))
except:
    nltk.download("stopwords")
    stop_words = set(stopwords.words("english"))

def preprocess(text):
    text = text.lower()
    text = ''.join([c for c in text if c not in string.punctuation])
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return " ".join(words)

def predict_emotion(text):
    cleaned = preprocess(text)
    vec = vectorizer.transform([cleaned]).toarray()
    vec = torch.tensor(vec, dtype=torch.float32)

    with torch.no_grad():
        output = model(vec)
        _, pred = torch.max(output, 1)

    return encoder.inverse_transform([pred.item()])[0]

def boost_emotion(user_input, predicted_emotion):
    text = user_input.lower()

    if any(word in text for word in [
        "burnt", "fell", "hurt", "lost", "failed", "bad",
        "fever", "sick", "ill", "pain", "hospital",
        "left me", "ignored", "not invited", "rejected", "alone", "friend left"
    ]):
        return "sadness"

    if any(word in text for word in [
        "won", "prize", "topped", "success", "happy", "enjoy", "competition"
    ]):
        return "joy"

    return predicted_emotion

def handle_basic_intent(user_input):
    text = user_input.lower().strip()

    if text in ["hi", "hello", "hey"]:
        return "Hi! How are you feeling today?"

    if text in ["bye", "exit"]:
        return "Take care! I'm here whenever you need to talk."

    if "thank" in text:
        return "You're welcome!"

    if text in ["yes", "yeah", "yup"]:
        return "I'm glad to hear that."

    if text in ["no", "nope"]:
        return "That's okay. Let me know if you want to talk about something else."

    if text in ["good", "fine", "okay", "ok"] or any(
        phrase in text for phrase in ["im good", "i'm good", "i am good", "doing good"]
    ):
        return "That's great to hear!"

    return None

def context_reply(user_input):
    text = user_input.lower()

    if "exam" in text:
        return "Exams can be stressful. Want help figuring it out?"

    if "friend" in text or "invited" in text or "left me" in text:
        return "That sounds really hurtful. Do you want to talk about what happened?"

    if "job" in text:
        return "Work can be overwhelming sometimes. Want to talk about it?"

    if "hospital" in text:
        return "That sounds serious. Are you okay?"

    return None

responses = {
    "sadness": [
        "I'm really sorry you're feeling this way.",
        "That sounds tough. I'm here for you.",
        "That must be hard. Want to talk more about it?",
        "I'm here for you. You're not alone."
    ],
    "joy": [
        "That's amazing!",
        "Wow, congratulations!",
        "That's great to hear! Tell me more!",
        "You must be really proud!"
    ],
    "anger": [
        "I understand your frustration.",
        "That sounds upsetting. Want to share more?",
        "Let's figure this out together."
    ],
    "fear": [
        "That sounds scary. You're not alone.",
        "I'm here with you. Want to talk about it?"
    ],
    "love": [
        "That's really sweet.",
        "Aww, that's nice to hear!"
    ],
    "neutral": [
        "I see. That sounds important.",
        "Tell me more about it.",
        "How did that make you feel?",
        "I'm listening."
    ]
}

def chatbot(user_input):
    intent = handle_basic_intent(user_input)
    if intent:
        return intent

    emotion = predict_emotion(user_input)
    emotion = boost_emotion(user_input, emotion)

    if emotion in ["sadness", "fear", "anger"]:
        context = context_reply(user_input)
        if context:
            return context

    return random.choice(responses[emotion])

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    user_input = request.json["message"]
    reply = chatbot(user_input)
    return jsonify({"reply": reply})

if __name__ == "__main__":
    app.run(debug=True)