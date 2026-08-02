"""
app.py
------
Streamlit web app: upload a skin photo and get a simple, plain-language
result anyone can understand. The chat assistant runs fully locally via
Ollama (no API key, no billing, no internet required for the AI part).

For "find me a dermatologist near X" type questions, this app looks up
REAL nearby clinics using OpenStreetMap's free Nominatim + Overpass
services, rather than letting the local LLM guess/hallucinate names.

Usage:
    1. Make sure Ollama is running: `ollama serve` (in a separate terminal)
    2. Make sure you've pulled a model: `ollama pull llama3.2`
    3. streamlit run app.py
"""

import json
import textwrap
import io
import base64
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
import requests
from PIL import Image

MODEL_PATH = "models/skin_disease_model.keras"
CLASS_NAMES_PATH = "models/class_names.json"
IMG_SIZE = (160, 160)

# Local Ollama settings
OLLAMA_URL = "http://localhost:11434/api/chat"
OLLAMA_MODEL = "llama3.2"

# Free, no-API-key location services (OpenStreetMap)
NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
OVERPASS_URL = "https://overpass-api.de/api/interpreter"
OSM_HEADERS = {"User-Agent": "SkinCheckerApp/1.0 (personal project)"}

DERM_KEYWORDS = [
    "dermatologist", "skin doctor", "skin specialist", "skin clinic",
    "best doctor", "find a doctor", "recommend a doctor", "near me",
    "nearby clinic", "where can i", "where is the best",
]

# Everyday names and simple explanations — no medical jargon up front.
# risk: "low" (usually nothing to worry about), "medium" (get it checked),
#       "high" (see a doctor soon)
CLASS_INFO = {
    "melanocytic_nevi": {
        "simple_name": "A Normal Mole",
        "explanation": "This looks like an everyday mole. Most people have several, and they're usually nothing to worry about.",
        "risk": "low",
    },
    "benign_keratosis": {
        "simple_name": "A Harmless Skin Patch",
        "explanation": "This looks like a rough or scaly patch that many people get, especially as they get older or from years in the sun. It's usually harmless.",
        "risk": "low",
    },
    "dermatofibroma": {
        "simple_name": "A Harmless Bump",
        "explanation": "This looks like a small, firm bump under the skin. These are common and not dangerous.",
        "risk": "low",
    },
    "vascular_lesion": {
        "simple_name": "A Blood Vessel Mark",
        "explanation": "This looks like a mark caused by small blood vessels near the surface of the skin, like a birthmark. Usually harmless.",
        "risk": "low",
    },
    "actinic_keratoses": {
        "simple_name": "A Sun-Damaged Patch",
        "explanation": "This looks like a rough, scaly patch caused by years of sun exposure. It's usually not an emergency, but it's a good idea to get it looked at, since it can sometimes turn into something more serious if ignored.",
        "risk": "medium",
    },
    "basal_cell_carcinoma": {
        "simple_name": "A Spot That Needs a Doctor's Check",
        "explanation": "This looks like it could be a common type of skin cancer. The good news: this type is usually slow-growing and very treatable, especially when caught early. It's important to get it checked.",
        "risk": "high",
    },
    "melanoma": {
        "simple_name": "A Spot That Needs Urgent Attention",
        "explanation": "This looks like it could be a more serious type of skin condition that needs prompt medical attention. Please don't wait — get it checked by a doctor as soon as you can.",
        "risk": "high",
    },
}

RISK_STYLE = {
    "low": {"emoji": "🟢", "banner_word": "Looks Okay"},
    "medium": {"emoji": "🟠", "banner_word": "Worth checking"},
    "high": {"emoji": "🔴", "banner_word": "Please see a doctor"},
}


@st.cache_resource
def load_model():
    model = tf.keras.models.load_model(MODEL_PATH)
    with open(CLASS_NAMES_PATH) as f:
        class_names = json.load(f)
    return model, class_names


def preprocess(image: Image.Image) -> np.ndarray:
    image = image.convert("RGB").resize(IMG_SIZE)
    arr = np.array(image, dtype=np.float32)
    return np.expand_dims(arr, axis=0)


def confidence_words(prob: float) -> str:
    """Turn a raw probability into a plain-language confidence phrase."""
    if prob >= 0.75:
        return "pretty sure"
    if prob >= 0.5:
        return "fairly confident"
    if prob >= 0.3:
        return "somewhat confident"
    return "not very confident"


def is_asking_for_dermatologist(question: str) -> bool:
    q = question.lower()
    return any(kw in q for kw in DERM_KEYWORDS)


def geocode_location(place_name: str):
    """Turn a city/area name into (lat, lon) using OpenStreetMap's free
    Nominatim geocoding service. Returns None if not found."""
    try:
        resp = requests.get(
            NOMINATIM_URL,
            params={"q": place_name, "format": "json", "limit": 1},
            headers=OSM_HEADERS,
            timeout=15,
        )
        resp.raise_for_status()
        results = resp.json()
        if not results:
            return None
        return float(results[0]["lat"]), float(results[0]["lon"])
    except requests.exceptions.RequestException:
        return None


def find_dermatologists_nearby(place_name: str, radius_km: float = 15, limit: int = 6):
    """Find real nearby dermatologists/skin clinics using OpenStreetMap
    data (free, no API key). Returns a list of dicts, or None on failure."""
    coords = geocode_location(place_name)
    if coords is None:
        return None
    lat, lon = coords
    radius_m = int(radius_km * 1000)

    query = f"""
    [out:json][timeout:25];
    (
      node["healthcare:speciality"~"dermat", i](around:{radius_m},{lat},{lon});
      node["healthcare"="doctor"]["healthcare:speciality"~"dermat", i](around:{radius_m},{lat},{lon});
      node["amenity"="doctors"]["healthcare:speciality"~"dermat", i](around:{radius_m},{lat},{lon});
      node["amenity"="clinic"]["healthcare:speciality"~"dermat", i](around:{radius_m},{lat},{lon});
      node["amenity"~"clinic|doctors|hospital"]["name"~"skin|derma", i](around:{radius_m},{lat},{lon});
      node["healthcare"]["name"~"skin|derma", i](around:{radius_m},{lat},{lon});
    );
    out center {limit * 3};
    """
    try:
        resp = requests.post(
            OVERPASS_URL, data={"data": query}, headers=OSM_HEADERS, timeout=30
        )
        resp.raise_for_status()
        elements = resp.json().get("elements", [])
    except requests.exceptions.RequestException:
        return None

    results = []
    seen_names = set()
    for el in elements:
        tags = el.get("tags", {})
        name = tags.get("name", "Unnamed clinic")
        if name in seen_names:
            continue
        seen_names.add(name)
        address_parts = [
            tags.get("addr:housenumber", ""),
            tags.get("addr:street", ""),
            tags.get("addr:city", ""),
        ]
        address = " ".join(p for p in address_parts if p).strip()
        results.append(
            {
                "name": name,
                "address": address or "Address not listed in OpenStreetMap",
                "lat": el.get("lat"),
                "lon": el.get("lon"),
            }
        )
        if len(results) >= limit:
            break
    return results


def google_maps_search_link(location: str) -> str:
    """Build a plain Google Maps search URL — no API key needed, since it's
    just a link the user's browser opens."""
    query = f"dermatologist near {location}"
    encoded = requests.utils.quote(query)
    return f"https://www.google.com/maps/search/{encoded}"


def answer_dermatologist_question(location: str):
    """Build a factual (non-AI-generated) answer listing real nearby
    dermatologists, so we never risk the local LLM inventing names.

    Returns a (answer_text, clinics_list) tuple. clinics_list is None or []
    when there's nothing to plot on a map.
    """
    if not location:
        return (
            "I can help you find nearby dermatologists — could you enter your "
            "city or area in the **location box** above the chat first?",
            None,
        )

    clinics = find_dermatologists_nearby(location)
    maps_link = google_maps_search_link(location)

    if clinics is None:
        return (
            "I couldn't reach the location lookup service right now (or your "
            "location wasn't recognized). Please check your internet connection, "
            "double-check the city/area spelling, or try this instead:\n\n"
            f"🗺️ [Search dermatologists near {location} on Google Maps]({maps_link})",
            None,
        )

    if not clinics:
        return (
            f"I couldn't find dermatologist listings near **{location}** in "
            "OpenStreetMap's data — its coverage for Indian clinics is patchy. "
            "Google Maps has much better listings for this, so here's a direct "
            "search link instead:\n\n"
            f"🗺️ [Search dermatologists near {location} on Google Maps]({maps_link})\n\n"
            "You can also check Practo, Justdial, or your health insurer's directory "
            "for verified specialists.",
            None,
        )

    lines = [f"Here are some dermatologists/skin clinics found near **{location}**:\n"]
    for c in clinics:
        lines.append(f"- **{c['name']}** — {c['address']}")
    lines.append(
        f"\n🗺️ For a more complete list, you can also [search Google Maps directly]({maps_link})."
    )
    lines.append(
        "\n📍 *This list comes from OpenStreetMap's community-maintained data and "
        "may be incomplete or outdated. Please verify hours, availability, and "
        "credentials directly with the clinic before visiting.*"
    )
    return "\n".join(lines), clinics


def render_clinics_map(clinics):
    """Show real clinic pins on an interactive map using Streamlit's
    built-in st.map (no extra API key or library needed)."""
    valid_points = [
        {"lat": c["lat"], "lon": c["lon"]}
        for c in clinics
        if c.get("lat") is not None and c.get("lon") is not None
    ]
    if not valid_points:
        return
    df = pd.DataFrame(valid_points)
    st.map(df, zoom=11, size=60, color="#A78BFA")


def chat_with_ai(top_class, info, top_prob, chat_history, user_question):
    """Send the user's question to a local Ollama model, with the photo
    result as context so answers stay relevant to what was actually detected."""
    system_prompt = (
        "You are a friendly, plain-language assistant helping someone understand "
        "the result of an AI skin-spot checker tool. Speak simply, warmly, and "
        "avoid medical jargon. The tool detected the following for their photo:\n\n"
        f"- Detected: {info.get('simple_name', top_class)}\n"
        f"- Confidence: {top_prob*100:.0f}%\n"
        f"- Explanation given to them: {info.get('explanation', '')}\n"
        f"- Risk level: {info.get('risk', 'medium')}\n\n"
        "Answer their questions about this result clearly and reassuringly where "
        "appropriate, but ALWAYS make clear this tool is not a medical diagnosis "
        "and a real doctor should examine anything concerning in person. Never "
        "tell them to skip seeing a doctor. Keep answers short (2-4 sentences) "
        "unless they ask for more detail. You do NOT know the user's real "
        "location or any real clinic names — if asked to recommend a specific "
        "doctor or clinic, say you can't verify real-world listings yourself."
    )

    messages = [{"role": "system", "content": system_prompt}]
    messages += chat_history
    messages.append({"role": "user", "content": user_question})

    response = requests.post(
        OLLAMA_URL,
        json={"model": OLLAMA_MODEL, "messages": messages, "stream": False},
        timeout=120,
    )
    response.raise_for_status()
    return response.json()["message"]["content"]


CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

:root {
    --card: #171225;
    --card-line: rgba(180,140,255,0.14);
    --ink: #F4F1FA;
    --ink-dim: #B7AFC9;
    --ink-mute: #8F87A3;
    --violet: #A78BFA;
    --violet-deep: #7F5AF0;
    --teal: #2DD9C0;
    --amber: #F5A623;
    --danger: #FF6B6B;
}

html, body, [class*="css"] { font-family: 'Inter', sans-serif; color: var(--ink); }

.stApp {
    background: radial-gradient(circle at 25% -10%, #3B2360 0%, #120B1E 55%, #0A0710 100%);
    background-attachment: fixed;
}

h1, h2, h3 { color: var(--ink) !important; font-weight: 600 !important; }
p, span, label, .stMarkdown { color: var(--ink); }

.app-hero {
    background: var(--card);
    border: 1px solid var(--card-line);
    border-radius: 20px;
    padding: 1.7rem 1.9rem;
    margin-bottom: 1.2rem;
    position: relative;
    overflow: hidden;
}
.app-hero-title { font-size: 1.6rem; font-weight: 600; color: var(--ink); margin: 0 0 0.3rem; position: relative; }
.app-hero-sub { font-size: 0.9rem; color: var(--ink-dim); max-width: 500px; line-height: 1.5; position: relative; }

.app-card {
    background: var(--card);
    border: 1px solid var(--card-line);
    border-radius: 18px;
    padding: 1.3rem 1.5rem;
    margin-bottom: 1.1rem;
}

.ring-wrap { display: flex; align-items: center; gap: 1.2rem; margin-bottom: 1rem; }
.ring { position: relative; width: 80px; height: 80px; border-radius: 50%; }
.ring-inner {
    position: absolute; top: 8px; left: 8px; width: 64px; height: 64px;
    border-radius: 50%; background: var(--card);
    display: flex; flex-direction: column; align-items: center; justify-content: center;
}

.risk-meter-wrap { margin: 0.6rem 0 1.1rem 0; }
.risk-meter-track {
    position: relative; height: 8px; border-radius: 999px;
    background: linear-gradient(90deg, var(--teal) 0 33%, var(--violet) 33% 66%, var(--danger) 66% 100%);
}
.risk-meter-marker {
    position: absolute; top: -5px; width: 18px; height: 18px; border-radius: 50%;
    background: #120B1E; border: 3px solid var(--ink); transform: translateX(-50%);
}
.risk-meter-labels { display: flex; justify-content: space-between; font-size: 0.7rem; color: var(--ink-mute); margin-top: 0.5rem; }

.result-banner {
    display: inline-flex; align-items: center; gap: 0.5rem;
    padding: 0.5rem 0.9rem; border-radius: 999px;
    font-weight: 500; font-size: 0.85rem; margin-bottom: 1rem;
}
.result-low    { background: rgba(45,217,192,0.12); color: var(--teal); }
.result-medium { background: rgba(167,139,250,0.15); color: var(--violet); }
.result-high   { background: rgba(255,107,107,0.12); color: var(--danger); }

.class-bars { display: flex; align-items: flex-end; gap: 10px; height: 60px; margin-bottom: 6px; }
.class-bar { width: 14px; border-radius: 4px; background: var(--violet); }
.class-bar-labels { display: flex; gap: 10px; }
.class-bar-label { width: 14px; font-size: 9px; color: var(--ink-mute); text-align: center; }

section[data-testid="stSidebar"] { background: #140F20; border-right: 1px solid var(--card-line); }
section[data-testid="stSidebar"] * { color: var(--ink) !important; }
div[data-testid="stFileUploader"] { background: #140F20; border-radius: 12px; padding: 0.6rem; }
.stChatMessage { background: #140F20 !important; border-radius: 12px !important; }

/* Scan animation shown over the photo while the AI is analyzing it */
.scan-frame { position: relative; border-radius: 14px; overflow: hidden; }
.scan-frame::before {
    content: "";
    position: absolute;
    left: 0; right: 0; height: 3px;
    background: linear-gradient(90deg, transparent, var(--teal), var(--violet), transparent);
    box-shadow: 0 0 10px 2px rgba(45,217,192,0.6);
    animation: scan-sweep 1.6s ease-in-out infinite;
    z-index: 2;
}
.scan-frame::after {
    content: "";
    position: absolute; inset: 0;
    background: linear-gradient(180deg, rgba(45,217,192,0.06), rgba(167,139,250,0.02));
    z-index: 1;
    pointer-events: none;
}
@keyframes scan-sweep {
    0%   { top: 0%; }
    50%  { top: 100%; }
    100% { top: 0%; }
}
.scan-label {
    display: inline-flex; align-items: center; gap: 6px;
    font-size: 12px; color: var(--teal); margin-top: 8px;
}
.scan-dot {
    width: 7px; height: 7px; border-radius: 50%; background: var(--teal);
    animation: scan-pulse 1s ease-in-out infinite;
}
@keyframes scan-pulse {
    0%, 100% { opacity: 0.3; }
    50% { opacity: 1; }
}
</style>
"""


def render_hero():
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    st.markdown(
        textwrap.dedent("""\
        <div class="app-hero">
            <svg width="100%" height="70" viewBox="0 0 600 70" style="position:absolute; top:0; left:0; opacity:0.5;">
                <polyline points="0,50 40,30 80,45 120,15 160,35 200,10 240,40 280,20 320,50 360,25 400,45 440,15 480,38 520,20 560,42 600,28" fill="none" stroke="#A78BFA" stroke-width="1"/>
                <polyline points="0,60 40,45 80,55 120,35 160,50 200,30 240,55 280,38 320,60 360,42 400,58 440,32 480,52 520,38 560,58 600,45" fill="none" stroke="#7F5AF0" stroke-width="0.6"/>
            </svg>
            <div class="app-hero-title">Skin disease detector</div>
            <div class="app-hero-sub">
                Upload a photo of a spot on your skin for a simple, plain-language
                first impression, plus a local AI assistant for follow-up questions.
            </div>
        </div>
        """),
        unsafe_allow_html=True,
    )


def render_risk_meter(risk: str):
    position = {"low": 16, "medium": 50, "high": 84}.get(risk, 50)
    st.markdown(
        textwrap.dedent(f"""\
        <div class="risk-meter-wrap">
            <div class="risk-meter-track">
                <div class="risk-meter-marker" style="left:{position}%;"></div>
            </div>
            <div class="risk-meter-labels">
                <span>Low</span>
                <span>Medium</span>
                <span>High</span>
            </div>
        </div>
        """),
        unsafe_allow_html=True,
    )


def render_confidence_ring(prob: float, simple_name: str):
    pct = round(prob * 100)
    st.markdown(
        textwrap.dedent(f"""\
        <div class="ring-wrap">
            <div class="ring" style="background: conic-gradient(#A78BFA {pct}%, rgba(255,255,255,0.06) 0);">
                <div class="ring-inner">
                    <span style="font-size:16px; font-weight:600; color:var(--ink);">{pct}%</span>
                    <span style="font-size:9px; color:var(--ink-mute);">match</span>
                </div>
            </div>
            <div>
                <p style="font-size:0.78rem; color:var(--ink-mute); margin:0;">Best match</p>
                <p style="font-size:0.95rem; color:var(--ink); margin:0; font-weight:500;">{simple_name}</p>
            </div>
        </div>
        """),
        unsafe_allow_html=True,
    )


def render_class_bars(ranked, class_info):
    max_prob = max(p for _, p in ranked) or 1.0
    bars = "".join(
        f'<div class="class-bar" style="height:{max(6, round((p / max_prob) * 60))}px; '
        f'opacity:{0.35 + 0.65 * (p / max_prob):.2f};"></div>'
        for _, p in ranked[:5]
    )
    labels = "".join(
        f'<span class="class-bar-label">{class_info.get(c, {}).get("simple_name", c)[:5]}</span>'
        for c, _ in ranked[:5]
    )
    st.markdown(
        textwrap.dedent(f"""\
        <p style="font-size:0.78rem; color:var(--ink-mute); margin:0 0 10px;">Confidence by class</p>
        <div class="class-bars">{bars}</div>
        <div class="class-bar-labels">{labels}</div>
        """),
        unsafe_allow_html=True,
    )


def image_to_base64(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def render_scanning_image(image: Image.Image, scanning: bool = True):
    """Show the uploaded/captured photo. When scanning=True, overlays an
    animated scan-line effect (used while the model is analyzing it)."""
    b64 = image_to_base64(image)
    frame_class = "scan-frame" if scanning else ""
    label_html = (
        '<div class="scan-label"><span class="scan-dot"></span>Scanning photo...</div>'
        if scanning else ""
    )
    st.markdown(
        textwrap.dedent(f"""\
        <div class="{frame_class}">
            <img src="data:image/jpeg;base64,{b64}" style="width:100%; border-radius:14px; display:block;" />
        </div>
        {label_html}
        """),
        unsafe_allow_html=True,
    )


def render_result_banner(risk: str, emoji: str, banner_word: str):
    st.markdown(
        f'<div class="result-banner result-{risk}">{banner_word}</div>',
        unsafe_allow_html=True,
    )


def render_breakdown_chart(ranked) -> str:
    """Build a horizontal bar chart (as HTML) showing every class's
    confidence percentage, sorted highest to lowest.

    IMPORTANT: every line below has zero leading whitespace on purpose —
    Streamlit's markdown renderer treats 4+ leading spaces as a code block,
    which would show this as raw text instead of rendering it as HTML.
    """
    rows = []
    for cls, prob in ranked:
        label = CLASS_INFO.get(cls, {}).get("simple_name", cls.replace("_", " ").title())
        pct = prob * 100
        risk = CLASS_INFO.get(cls, {}).get("risk", "medium")
        bar_color = {"low": "#2DD9C0", "medium": "#A78BFA", "high": "#FF6B6B"}[risk]
        row_html = (
            '<div style="margin-bottom:10px;">'
            '<div style="display:flex; justify-content:space-between; font-size:12.5px; color:var(--ink); margin-bottom:4px;">'
            f'<span>{label}</span>'
            f'<span style="color:var(--ink-mute);">{pct:.1f}%</span>'
            '</div>'
            '<div style="height:8px; border-radius:999px; background:rgba(255,255,255,0.06);">'
            f'<div style="height:100%; width:{max(pct, 1.5):.1f}%; border-radius:999px; background:{bar_color};"></div>'
            '</div>'
            '</div>'
        )
        rows.append(row_html)
    return "<div>" + "".join(rows) + "</div>"


def main():
    st.set_page_config(page_title="Skin Disease Detector", page_icon="🩺", layout="centered")
    render_hero()

    with st.sidebar:
        st.markdown("### 🧠 Chat Assistant")
        st.success(f"Ready — running locally via Ollama ({OLLAMA_MODEL})")
        st.caption(
            "No API key needed. Make sure `ollama serve` is running and "
            f"you've pulled the model with `ollama pull {OLLAMA_MODEL}`."
        )
        st.markdown("---")
        st.caption(
            "Ask about your result, or ask for a dermatologist near you — "
            "location questions are answered with real map data, not guesses."
        )

    st.markdown('<div class="app-card">', unsafe_allow_html=True)
    st.info(
        "💙 **A quick note:** This tool gives you a helpful first impression, "
        "not a medical diagnosis. It can make mistakes. If a spot worries you, "
        "please see a doctor — no matter what this tool says."
    )

    upload_tab, scan_tab = st.tabs(["📁 Upload photo", "📷 Scan with camera"])

    uploaded_file = None
    with upload_tab:
        uploaded_file = st.file_uploader(
            "Choose a photo from your device",
            type=["jpg", "jpeg", "png"],
        )
    with scan_tab:
        camera_file = st.camera_input("Take a photo of the spot")
        if camera_file is not None:
            uploaded_file = camera_file

    st.markdown('</div>', unsafe_allow_html=True)

    if uploaded_file is not None:
        st.markdown('<div class="app-card">', unsafe_allow_html=True)
        image = Image.open(uploaded_file)
        image_slot = st.empty()
        with image_slot.container():
            render_scanning_image(image, scanning=True)
        st.markdown('</div>', unsafe_allow_html=True)

        model, class_names = load_model()
        img_array = preprocess(image)

        with st.spinner("Taking a look..."):
            preds = model.predict(img_array, verbose=0)[0]

        # Swap the animated scan overlay for a plain photo now that we're done
        with image_slot.container():
            render_scanning_image(image, scanning=False)

        ranked = sorted(zip(class_names, preds), key=lambda x: x[1], reverse=True)
        top_class, top_prob = ranked[0]
        info = CLASS_INFO.get(top_class, {})
        risk = info.get("risk", "medium")
        style = RISK_STYLE[risk]

        st.markdown('<div class="app-card">', unsafe_allow_html=True)

        render_result_banner(risk, style["emoji"], style["banner_word"])
        render_confidence_ring(top_prob, info.get("simple_name", top_class))
        render_risk_meter(risk)

        st.write(info.get("explanation", ""))

        st.markdown("#### What should you do?")
        if risk == "high":
            st.write("📅 **See a doctor soon.** It's better to get it checked and find out it's nothing, than to wait.")
        elif risk == "medium":
            st.write("📅 **Get it checked when you can.** Not an emergency, but worth mentioning to a doctor.")
        else:
            st.write("👀 **Keep an eye on it.** If it changes size, shape, or color, or starts bothering you, get it checked.")

        st.caption(
            "Remember: this tool looked at one photo and made its best guess. "
            "A doctor can examine it in person, ask about your history, and "
            "use tools this app doesn't have — always the safest next step "
            "for anything that concerns you."
        )

        with st.expander("Want to see everything the tool considered?", expanded=True):
            st.markdown(render_breakdown_chart(ranked), unsafe_allow_html=True)

        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="app-card">', unsafe_allow_html=True)
        st.markdown("#### 💬 Have questions about this result?")

        st.text_input(
            "📍 Your city or area (used only to find nearby dermatologists)",
            key="user_location",
            placeholder="e.g. Guntur, Andhra Pradesh",
        )

        if "chat_history" not in st.session_state:
            st.session_state.chat_history = []

        for msg in st.session_state.chat_history:
            with st.chat_message(msg["role"]):
                st.write(msg["content"])

        user_question = st.chat_input("Ask something, e.g. 'Is this dangerous?' or 'best dermatologist near me'")
        if user_question:
            with st.chat_message("user"):
                st.write(user_question)

            answer = None
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    try:
                        if is_asking_for_dermatologist(user_question):
                            answer, clinics = answer_dermatologist_question(
                                st.session_state.get("user_location", "")
                            )
                            st.write(answer)
                            if clinics:
                                render_clinics_map(clinics)
                        else:
                            answer = chat_with_ai(
                                top_class, info, top_prob,
                                st.session_state.chat_history, user_question,
                            )
                            st.write(answer)
                    except requests.exceptions.ConnectionError:
                        st.error(
                            "Couldn't reach Ollama. Make sure it's running — "
                            "open a terminal and run `ollama serve`, then try again."
                        )
                    except Exception as e:
                        st.error(f"Something went wrong reaching the chat assistant: {e}")

            if answer:
                st.session_state.chat_history.append({"role": "user", "content": user_question})
                st.session_state.chat_history.append({"role": "assistant", "content": answer})

        st.markdown('</div>', unsafe_allow_html=True)


if __name__ == "__main__":
    main()