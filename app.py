import os
import re
import pickle
from pathlib import Path

import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
from PIL import Image
import numpy as np
import pandas as pd
import gradio as gr
from openai import OpenAI
from huggingface_hub import hf_hub_download
from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Modell laden
# ---------------------------------------------------------------------------

HF_REPO = "tschannn/food101-efficientnet"
MODEL_LOCAL = Path("model")

device = torch.device("cpu")


def load_model():
    model_path = MODEL_LOCAL / "best_model.pth"
    classes_path = MODEL_LOCAL / "classes.txt"

    if not model_path.exists():
        model_path = hf_hub_download(repo_id=HF_REPO, filename="best_model.pth")
        classes_path = hf_hub_download(repo_id=HF_REPO, filename="classes.txt")

    with open(classes_path) as f:
        classes = [line.strip() for line in f]

    net = efficientnet_b0(weights=None)
    net.classifier[1] = torch.nn.Linear(net.classifier[1].in_features, len(classes))
    net.load_state_dict(torch.load(model_path, map_location=device))
    net.eval()

    return net, classes


model, classes = load_model()

transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

# ---------------------------------------------------------------------------
# Naehrwert-Datenbank laden
# ---------------------------------------------------------------------------

def _to_num(val):
    if pd.isna(val):
        return None
    m = re.search(r"[\d.]+", str(val))
    return float(m.group()) if m else None


def _load_nutrition_db():
    csv_path = Path("data/nutrition.csv")
    if not csv_path.exists():
        return None
    df = pd.read_csv(csv_path)
    df["name_lower"] = df["name"].str.lower()
    return df


_nutrition_db = _load_nutrition_db()


# ---------------------------------------------------------------------------
# Naehrwert-Klassifikator laden (ML Numeric Data Block)
# ---------------------------------------------------------------------------

def _load_nutrition_clf():
    clf_path = Path("model/nutrition_classifier.pkl")
    if not clf_path.exists():
        try:
            clf_path = hf_hub_download(repo_id=HF_REPO, filename="nutrition_classifier.pkl")
        except Exception:
            return None
    with open(clf_path, "rb") as f:
        return pickle.load(f)


_nutrition_clf = _load_nutrition_clf()

CALORIE_LABELS = {
    0: "Kalorienarm (≤ 150 kcal/100g)",
    1: "Ausgewogen (151–400 kcal/100g)",
    2: "Energiedicht (> 400 kcal/100g)",
}
_ML_FEATURE_COLS = ["protein", "total_fat", "carbohydrate", "fiber", "sugars"]


def classify_calorie_density(food_name):
    if _nutrition_clf is None or _nutrition_db is None:
        return None

    search_terms = [food_name.lower()] + food_name.lower().split()
    for term in search_terms:
        if len(term) < 3:
            continue
        matches = _nutrition_db[_nutrition_db["name_lower"].str.contains(term, na=False)]
        if len(matches) > 0:
            top = matches.head(3)
            feature_vals = []
            for col in _ML_FEATURE_COLS:
                vals = [v for v in (_to_num(x) for x in top[col]) if v is not None]
                feature_vals.append(sum(vals) / len(vals) if vals else 0.0)
            X = np.array([feature_vals])
            pred = int(_nutrition_clf.predict(X)[0])
            return CALORIE_LABELS[pred]
    return None


def lookup_nutrition(food_name):
    if _nutrition_db is None:
        return None

    search_terms = [food_name.lower()] + food_name.lower().split()
    for term in search_terms:
        if len(term) < 3:
            continue
        matches = _nutrition_db[_nutrition_db["name_lower"].str.contains(term, na=False)]
        if len(matches) > 0:
            top = matches.head(3)
            result = {}
            for col, label in [("calories", "Kalorien"), ("protein", "Protein"),
                                ("total_fat", "Fett"), ("carbohydrate", "Kohlenhydrate")]:
                vals = [v for v in (_to_num(x) for x in top[col]) if v is not None]
                if vals:
                    result[label] = round(sum(vals) / len(vals), 1)
            return result if result else None
    return None


# ---------------------------------------------------------------------------
# Prompt-Varianten fuer den Vergleich
# ---------------------------------------------------------------------------

PROMPTS = {
    "Einfach": (
        "Du bist ein Ernaehrungsberater. Das erkannte Gericht ist: {food}. "
        "Beantworte Fragen zu Naehrwerten und Kalorien auf Deutsch.{nutrition_context}"
    ),
    "Detailliert": (
        "Du bist ein erfahrener Ernaehrungswissenschaftler. Das vom Nutzer hochgeladene Bild "
        "wurde als '{food}' erkannt. Beantworte Fragen zu:\n"
        "- Kalorien und Makronaehrstoffe (Proteine, Kohlenhydrate, Fette) pro typische Portion\n"
        "- Relevante Vitamine und Mineralstoffe\n"
        "- Gesundheitliche Einschaetzung\n"
        "- Tipps zur gesünderen Zubereitung\n\n"
        "Antworte auf Deutsch, konkret und praxisorientiert. "
        "Wenn du dir bei Mengenangaben nicht sicher bist, nenne typische Durchschnittswerte."
        "{nutrition_context}"
    ),
}

# ---------------------------------------------------------------------------
# Vorhersage
# ---------------------------------------------------------------------------

def predict(image):
    if image is None:
        return "", {}, "Bitte lade zuerst ein Bild hoch.", ""

    tensor = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = F.softmax(model(tensor), dim=1)[0]

    top5_probs, top5_idx = probs.topk(5)
    results = {
        classes[i].replace("_", " ").title(): round(p.item(), 4)
        for p, i in zip(top5_probs, top5_idx)
    }

    top_class = classes[top5_idx[0]].replace("_", " ").title()
    confidence = top5_probs[0].item()
    summary = f"{top_class} ({confidence:.0%} Konfidenz)"

    cal_category = classify_calorie_density(top_class) or ""

    return top_class, results, summary, cal_category


# ---------------------------------------------------------------------------
# Chat
# ---------------------------------------------------------------------------

def chat(message, history, food_name, prompt_style):
    if not food_name:
        history = history or []
        history.append({"role": "user", "content": message})
        history.append({"role": "assistant", "content": "Bitte lade zuerst ein Bild hoch, damit ich dir helfen kann."})
        return history, ""

    nutrition = lookup_nutrition(food_name)
    if nutrition:
        parts = ", ".join(f"{k}: {v} g" if k != "Kalorien" else f"{k}: {v} kcal"
                          for k, v in nutrition.items())
        nutrition_context = f"\n\nReferenzwerte aus Naehrwertdatenbank (pro 100g): {parts}."
    else:
        nutrition_context = ""

    cal_category = classify_calorie_density(food_name)
    if cal_category:
        nutrition_context += f" Kaloriendichte-Einordnung (ML-Modell): {cal_category}."

    system_msg = PROMPTS[prompt_style].format(food=food_name, nutrition_context=nutrition_context)
    messages = [{"role": "system", "content": system_msg}]
    for turn in (history or []):
        messages.append({"role": turn["role"], "content": turn["content"]})
    messages.append({"role": "user", "content": message})

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=messages,
        max_tokens=600,
        temperature=0.7,
    )
    reply = response.choices[0].message.content

    history = list(history or [])
    history.append({"role": "user", "content": message})
    history.append({"role": "assistant", "content": reply})
    return history, ""


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------

with gr.Blocks(title="Mahlzeiten-Scanner") as demo:
    gr.Markdown("# Mahlzeiten-Scanner")
    gr.Markdown(
        "Lade ein Foto einer Mahlzeit hoch. Das System erkennt das Gericht und "
        "beantwortet deine Fragen zu Naehrwerten."
    )

    detected_food = gr.State("")

    with gr.Row():
        with gr.Column(scale=1):
            image_input = gr.Image(type="pil", label="Bild hochladen")
            analyze_btn = gr.Button("Analysieren", variant="primary")
            result_label = gr.Label(label="Top-5 Vorhersagen", num_top_classes=5)

        with gr.Column(scale=1):
            result_summary = gr.Textbox(label="Erkanntes Gericht", interactive=False)
            calorie_cat_label = gr.Textbox(label="Kaloriendichte (ML)", interactive=False)
            prompt_radio = gr.Radio(
                choices=["Einfach", "Detailliert"],
                value="Detailliert",
                label="Prompt-Stil",
                info="Einfach: kurze Antworten | Detailliert: ausfuehrliche Ernaehrungsinfos",
            )
            chatbot = gr.Chatbot(label="Ernaehrungscoach", height=350)
            with gr.Row():
                chat_input = gr.Textbox(
                    placeholder="Stell eine Frage zum Gericht...",
                    label="",
                    scale=4,
                )
                send_btn = gr.Button("Senden", scale=1)

    analyze_btn.click(
        fn=predict,
        inputs=[image_input],
        outputs=[detected_food, result_label, result_summary, calorie_cat_label],
    )

    send_btn.click(
        fn=chat,
        inputs=[chat_input, chatbot, detected_food, prompt_radio],
        outputs=[chatbot, chat_input],
    )

    chat_input.submit(
        fn=chat,
        inputs=[chat_input, chatbot, detected_food, prompt_radio],
        outputs=[chatbot, chat_input],
    )

    gr.Examples(
        examples=[["examples/pizza.jpg"], ["examples/sushi.jpg"], ["examples/salad.jpg"]],
        inputs=[image_input],
        label="Beispielbilder",
    )

if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft())
