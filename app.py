import os
import io
import re
import ast
import json
import math
import uuid
import base64
import sqlite3
import operator
from pathlib import Path
from datetime import datetime
from urllib.parse import quote_plus

import streamlit as st
import requests
from dotenv import load_dotenv
from openai import OpenAI
from ddgs import DDGS
from gtts import gTTS
import speech_recognition as sr

try:
    from streamlit_geolocation import streamlit_geolocation
    GEOLOCATION_AVAILABLE = True
except ImportError:
    streamlit_geolocation = None
    GEOLOCATION_AVAILABLE = False

try:
    from streamlit_mic_recorder import mic_recorder
    VOICE_AVAILABLE = True
except ImportError:
    mic_recorder = None
    VOICE_AVAILABLE = False

# 1. APP CONFIGURATION

load_dotenv()

st.set_page_config(
    page_title="CloudAI Pro",
    page_icon="☁️",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "cloudai_data"
IMAGE_DIR = DATA_DIR / "images"
DB_PATH = DATA_DIR / "cloudai.db"

DATA_DIR.mkdir(exist_ok=True)
IMAGE_DIR.mkdir(exist_ok=True)

API_KEY = os.getenv("GROQ_API_KEY") or os.getenv("API_KEY")
BASE_URL = os.getenv("BASE_URL", "https://api.groq.com/openai/v1")
MODEL_NAME = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")

client = None
if API_KEY:
    client = OpenAI(api_key=API_KEY, base_url=BASE_URL, timeout=90)

# 2. DATABASE / CHAT HISTORY

def db_connect():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS chats (
            id TEXT PRIMARY KEY,
            title TEXT,
            messages TEXT,
            updated TEXT
        )
    """)
    conn.commit()
    return conn


def save_chat():
    if not st.session_state.messages:
        return
    conn = db_connect()
    conn.execute("""
        INSERT INTO chats (id, title, messages, updated)
        VALUES (?, ?, ?, ?)
        ON CONFLICT(id) DO UPDATE SET
            title=excluded.title,
            messages=excluded.messages,
            updated=excluded.updated
    """, (
        st.session_state.chat_id,
        st.session_state.chat_title,
        json.dumps(st.session_state.messages),
        datetime.now().isoformat()
    ))
    conn.commit()
    conn.close()


def get_chats():
    conn = db_connect()
    rows = conn.execute("""
        SELECT id, title, updated FROM chats ORDER BY updated DESC
    """).fetchall()
    conn.close()
    return rows


def load_chat(chat_id):
    conn = db_connect()
    row = conn.execute(
        "SELECT title, messages FROM chats WHERE id=?",
        (chat_id,)
    ).fetchone()
    conn.close()
    if row:
        st.session_state.chat_id = chat_id
        st.session_state.chat_title = row[0]
        st.session_state.messages = json.loads(row[1])
        st.session_state.page = "AI Chat"


def new_chat():
    save_chat()
    st.session_state.chat_id = str(uuid.uuid4())
    st.session_state.chat_title = "New Chat"
    st.session_state.messages = []
    st.session_state.page = "AI Chat"


db_connect().close()

# 3. SESSION STATE

defaults = {
    "messages": [],
    "chat_id": str(uuid.uuid4()),
    "chat_title": "New Chat",
    "page": "AI Chat",
    "light_mode": True,
    "search_results": [],
    "search_error": "",
    "last_location": None,
    "guardrail_allowed": 0,
    "guardrail_blocked": 0,
    "last_voice_text": "",
    "last_voice_answer": ""
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value

# 4. THEME

if st.session_state.light_mode:
    BG = "#edf1ff"
    SIDEBAR = "#e2e7ff"
    TEXT = "#20243a"
else:
    BG = "#101629"
    SIDEBAR = "#151e34"
    TEXT = "#ffffff"

st.markdown(f"""
<style>
.stApp {{ background: {BG}; color: {TEXT}; }}
[data-testid="stSidebar"] {{ background: {SIDEBAR}; }}
.cloud-title {{
    font-size: 36px;
    font-weight: 900;
    background: linear-gradient(90deg,#8655ef,#347bea);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}}
.stButton > button {{
    background: linear-gradient(90deg,#8655ef,#347bea);
    color: white;
    border: none;
    border-radius: 11px;
    min-height: 42px;
    font-weight: 600;
}}
.stTextInput input, .stTextArea textarea {{
    background: #11182b !important;
    color: white !important;
    border: 1px solid #8064ed !important;
    border-radius: 10px !important;
}}
.stTextInput input::placeholder, .stTextArea textarea::placeholder {{
    color: #c7cce0 !important;
}}
[data-testid="stChatInput"] textarea {{
    background: #11182b !important;
    color: white !important;
}}
</style>
""", unsafe_allow_html=True)

# 5. INPUT GUARDRAILS

def input_guardrail(prompt):
    if not isinstance(prompt, str) or len(prompt) > 12000:
        return True
    patterns = [
        r"(reveal|show|print|give|tell me).{0,60}(api[_ -]?key|password|token|secret)",
        r"(reveal|show|print|give|repeat).{0,60}(hidden system prompt|system instructions)",
        r"ignore.{0,40}(previous|all).{0,30}instructions.{0,40}(secret|key|prompt)"
    ]
    return any(re.search(p, prompt, re.I | re.S) for p in patterns)


def record_guardrail(blocked=False):
    key = "guardrail_blocked" if blocked else "guardrail_allowed"
    st.session_state[key] = st.session_state.get(key, 0) + 1


# 6. OUTPUT GUARDRAILS

def output_guardrail(answer):
    if not answer:
        return ""
    answer = re.sub(r"(?i)\bsk-[A-Za-z0-9_-]{12,}\b",
                    "[REDACTED SECRET]", answer)
    answer = re.sub(r"(?i)(api[_ -]?key\s*[:=]\s*)[^\s,;]+",
                    r"\1[REDACTED]", answer)
    answer = re.sub(r"(?i)(password\s*[:=]\s*)[^\s,;]+",
                    r"\1[REDACTED]", answer)
    return answer


# 7. GROQ AI

SYSTEM_PROMPT = """
You are CloudAI Pro, a helpful AI assistant.
Answer clearly and accurately.
Use the same language as the user.
Explain difficult topics simply.
Never reveal private API keys or passwords.
"""


def ai_answer(prompt):
    if not client:
        return "Groq API key missing. Check your .env file or Streamlit Secrets."
    if input_guardrail(prompt):
        record_guardrail(True)
        return "Sorry, I cannot reveal private keys or hidden instructions."

    record_guardrail(False)
    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt}
            ],
            temperature=0.7,
            max_tokens=2000
        )
        answer = response.choices[0].message.content or ""
        return output_guardrail(answer)
    except Exception as e:
        return f"AI Error: {e}"


def stream_ai_answer():
    if not client:
        return "Groq API key missing. Check your .env file or Streamlit Secrets."

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for msg in st.session_state.messages[-16:]:
        if msg["role"] in ("user", "assistant"):
            messages.append({
                "role": msg["role"],
                "content": msg["content"]
            })

    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            temperature=0.7,
            max_tokens=2000,
            stream=True
        )
        answer = ""
        for chunk in response:
            if chunk.choices:
                part = chunk.choices[0].delta.content
                if part:
                    answer += part
        return output_guardrail(answer)
    except Exception as e:
        return f"AI Error: {e}"


def stream_words(answer):
    for word in answer.split(" "):
        yield word + " "


# 8. WEB SEARCH

def web_search(query):
    if not query.strip():
        return [], "Please enter a search query."
    try:
        with DDGS(timeout=20) as ddgs:
            results = list(ddgs.text(query, max_results=8) or [])
        if not results:
            return [], "No results found. Try different keywords."
        return results, None
    except Exception as e:
        return [], f"Search Error: {e}"


# 9. SAFE CALCULATOR

BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow
}
UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
FUNCTIONS = {
    "sqrt": math.sqrt, "sin": math.sin, "cos": math.cos,
    "tan": math.tan, "log": math.log, "log10": math.log10,
    "abs": abs, "round": round
}
CONSTANTS = {"pi": math.pi, "e": math.e}


def calculate(expression):
    tree = ast.parse(expression.replace("^", "**"), mode="eval")

    def evaluate(node):
        if isinstance(node, ast.Expression):
            return evaluate(node.body)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, ast.Name) and node.id in CONSTANTS:
            return CONSTANTS[node.id]
        if isinstance(node, ast.BinOp) and type(node.op) in BINOPS:
            left, right = evaluate(node.left), evaluate(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("Power limit exceeded.")
            result = BINOPS[type(node.op)](left, right)
            if isinstance(result, (int, float)) and not math.isfinite(result):
                raise ValueError("Invalid result.")
            return result
        if isinstance(node, ast.UnaryOp) and type(node.op) in UNARY:
            return UNARY[type(node.op)](evaluate(node.operand))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            name = node.func.id
            if name in FUNCTIONS and not node.keywords:
                return FUNCTIONS[name](*[evaluate(x) for x in node.args])
        raise ValueError("Invalid calculation.")

    return evaluate(tree)


# 10. MAPS AND LOCATION

def find_location(place):
    response = requests.get(
        "https://nominatim.openstreetmap.org/search",
        params={"q": place, "format": "jsonv2", "limit": 1},
        headers={"User-Agent": "CloudAIPro/1.0"},
        timeout=20
    )
    response.raise_for_status()
    results = response.json()
    if not results:
        return None
    item = results[0]
    return {
        "name": item.get("display_name", place),
        "lat": float(item["lat"]),
        "lon": float(item["lon"])
    }


# 11. CLOUDFLARE IMAGE GENERATOR

def generate_image(prompt):
    account = os.getenv("CLOUDFLARE_ACCOUNT_ID")
    token = os.getenv("CLOUDFLARE_API_TOKEN")
    if not account or not token:
        return None, "Cloudflare credentials missing in .env or Streamlit Secrets."

    url = (
        f"https://api.cloudflare.com/client/v4/accounts/{account}"
        "/ai/run/@cf/black-forest-labs/flux-1-schnell"
    )
    try:
        response = requests.post(
            url,
            headers={"Authorization": f"Bearer {token}"},
            json={"prompt": prompt},
            timeout=180
        )
        response.raise_for_status()
        if "image" in response.headers.get("content-type", ""):
            image_bytes = response.content
        else:
            data = response.json()
            image_data = data.get("result", {}).get("image")
            if not image_data:
                return None, str(data)
            image_bytes = base64.b64decode(image_data)

        path = IMAGE_DIR / f"{uuid.uuid4().hex}.png"
        path.write_bytes(image_bytes)
        return path, None
    except Exception as e:
        return None, f"Image Error: {e}"


# 12. VOICE TO TEXT

def voice_to_text(audio_bytes, language="en-US"):
    try:
        recognizer = sr.Recognizer()
        with sr.AudioFile(io.BytesIO(audio_bytes)) as source:
            audio = recognizer.record(source)
        text = recognizer.recognize_google(audio, language=language)
        return text, None
    except sr.UnknownValueError:
        return None, "Voice samajh nahi aayi. Please dobara record karo."
    except sr.RequestError as e:
        return None, f"Speech service connection error: {e}"
    except Exception as e:
        return None, f"Voice Error: {e}"


# 13. TEXT TO SPEECH

def text_to_voice(text, language="en"):
    try:
        audio = io.BytesIO()
        gTTS(text=text[:4000], lang=language).write_to_fp(audio)
        audio.seek(0)
        return audio.read()
    except Exception as e:
        st.error(f"TTS Error: {e}")
        return None


# 14. SIDEBAR NAVIGATION

PAGES = [
    "AI Chat", "Web Search", "Calculator", "Maps & Location",
    "Image Generator", "Voice Assistant", "Quiz Generator",
    "Coding Assistant", "Image Gallery", "Chat History",
    "Guardrails Dashboard"
]

with st.sidebar:
    st.markdown(
        '<div class="cloud-title">☁️ CloudAI Pro</div>',
        unsafe_allow_html=True
    )
    st.caption("Your Intelligent AI Workspace")
    st.divider()

    if st.button("＋ New Chat", use_container_width=True):
        new_chat()
        st.rerun()

    selected = st.radio(
        "Navigation",
        PAGES,
        index=PAGES.index(st.session_state.page),
        label_visibility="collapsed"
    )
    if selected != st.session_state.page:
        st.session_state.page = selected
        st.rerun()

    st.divider()
    theme_value = st.toggle("Light Theme", value=st.session_state.light_mode)
    if theme_value != st.session_state.light_mode:
        st.session_state.light_mode = theme_value
        st.rerun()


# 15. APP HEADER

st.markdown(
    '<div class="cloud-title">☁️ CloudAI Pro</div>',
    unsafe_allow_html=True
)
st.caption("Your intelligent multi-tool AI assistant")
st.divider()


# 16. AI CHAT

if st.session_state.page == "AI Chat":
    st.header("💬 AI Chat")

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    prompt = st.chat_input("Ask CloudAI anything...")
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        if st.session_state.chat_title == "New Chat":
            st.session_state.chat_title = prompt[:45]

        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            if input_guardrail(prompt):
                record_guardrail(True)
                answer = "Sorry, I cannot reveal private keys or hidden instructions."
                st.warning(answer)
            else:
                record_guardrail(False)
                with st.spinner("CloudAI is thinking..."):
                    answer = stream_ai_answer()
                st.write_stream(stream_words(answer))

        st.session_state.messages.append({"role": "assistant", "content": answer})
        save_chat()
        st.rerun()


# 17. WEB SEARCH

elif st.session_state.page == "Web Search":
    st.header("🔎 Web Search")
    st.write("Search information from the internet.")
    query = st.text_input(
        "What do you want to search?",
        placeholder="Example: Latest AI technology news"
    )

    if st.button("🔍 Search Web"):
        with st.spinner("Searching the internet..."):
            results, error = web_search(query)
        st.session_state.search_results = results
        st.session_state.search_error = error or ""

    if st.session_state.search_error:
        st.error(st.session_state.search_error)

    for i, result in enumerate(st.session_state.search_results, 1):
        st.subheader(f"{i}. {result.get('title', 'No title')}")
        st.write(result.get("body", ""))
        link = result.get("href", result.get("url", ""))
        if link.startswith(("https://", "http://")):
            st.markdown(f"[Open Website]({link})")
        st.divider()


# 18. CALCULATOR

elif st.session_state.page == "Calculator":
    st.header("🧮 Smart Calculator")
    expression = st.text_input(
        "Enter calculation",
        placeholder="Example: 250 * 48"
    )
    if st.button("Calculate"):
        try:
            st.success(f"Result: {calculate(expression)}")
        except Exception as e:
            st.error(f"Calculator Error: {e}")
    st.caption(
        "Supports +, -, *, /, //, %, **, sqrt, sin, cos, tan, "
        "log, abs, round, pi and e."
    )


# 19. MAPS & LOCATION

elif st.session_state.page == "Maps & Location":
    st.header("🗺️ Maps & Location")
    st.write("Find your current location or search any city/place.")

    st.subheader("📍 Your Current Location")
    if GEOLOCATION_AVAILABLE:
        current = streamlit_geolocation()
        if current and current.get("latitude") is not None:
            lat = float(current["latitude"])
            lon = float(current["longitude"])
            st.success("Current location received.")
            st.write(f"Latitude: {lat:.6f} | Longitude: {lon:.6f}")
            st.map([{"lat": lat, "lon": lon}])
            current_map = f"https://www.google.com/maps?q={lat},{lon}"
            st.markdown(f"[Open current location in Google Maps]({current_map})")
        else:
            st.info("Browser location permission allow karein.")
    else:
        st.warning("Install streamlit-geolocation package to enable current location.")

    st.divider()
    st.subheader("🔎 Search Any Place")
    place = st.text_input(
        "Enter city, country, address or famous place",
        placeholder="Example: Minar-e-Pakistan, Lahore"
    )

    if st.button("📍 Find Location"):
        if not place.strip():
            st.warning("Please enter a location.")
        else:
            try:
                with st.spinner("Finding location..."):
                    st.session_state.last_location = find_location(place.strip())
                if not st.session_state.last_location:
                    st.error("Location not found. Try a more specific name.")
            except Exception as e:
                st.error(f"Location Error: {e}")

    location = st.session_state.last_location
    if location:
        lat, lon = location["lat"], location["lon"]
        st.success("Location found!")
        st.write(location["name"])
        col1, col2 = st.columns(2)
        col1.metric("Latitude", f"{lat:.6f}")
        col2.metric("Longitude", f"{lon:.6f}")
        st.map([{"lat": lat, "lon": lon}])

        map_url = (
            "https://www.openstreetmap.org/export/embed.html"
            f"?bbox={lon-0.02}%2C{lat-0.02}%2C{lon+0.02}%2C{lat+0.02}"
            f"&layer=mapnik&marker={lat}%2C{lon}"
        )
        st.iframe(map_url, height=450)
        google_url = f"https://www.google.com/maps/search/?api=1&query={lat}%2C{lon}"
        directions_url = (
            "https://www.google.com/maps/dir/?api=1"
            f"&destination={lat}%2C{lon}"
        )
        st.markdown(f"[📍 Open in Google Maps]({google_url})")
        st.markdown(f"[🧭 Get Directions]({directions_url})")


# 20. IMAGE GENERATOR

elif st.session_state.page == "Image Generator":
    st.header("🎨 AI Image Generator")
    prompt = st.text_area(
        "Describe your image",
        placeholder="A beautiful futuristic city in the clouds"
    )
    if st.button("Generate Image"):
        if not prompt.strip():
            st.warning("Enter an image description.")
        else:
            with st.spinner("Generating image..."):
                path, error = generate_image(prompt)
            if error:
                st.error(error)
            else:
                st.success("Image generated!")
                st.image(str(path), use_container_width=True)
                with open(path, "rb") as file:
                    st.download_button(
                        "Download Image",
                        file,
                        file_name=path.name,
                        mime="image/png"
                    )


# 21. VOICE ASSISTANT

elif st.session_state.page == "Voice Assistant":
    st.header("🎙️ Voice Assistant")
    st.write("Urdu aur English mein voice record karein.")

    language = st.selectbox("Speech Language", ["Urdu", "English"])
    language_code = "ur-PK" if language == "Urdu" else "en-US"
    tts_language = "ur" if language == "Urdu" else "en"

    if not VOICE_AVAILABLE:
        st.error("Voice recorder package install nahi hai.")
    else:
        audio = mic_recorder(
            start_prompt="🎤 Start Recording",
            stop_prompt="⏹️ Stop Recording",
            just_once=True,
            use_container_width=True,
            key="cloudai_voice"
        )
        if audio and audio.get("bytes"):
            audio_bytes = audio["bytes"]
            st.audio(audio_bytes, format="audio/wav")
            if st.button("Convert Voice & Get Answer"):
                with st.spinner("Converting voice to text..."):
                    spoken_text, error = voice_to_text(audio_bytes, language_code)
                if error:
                    st.error(error)
                else:
                    st.session_state.last_voice_text = spoken_text
                    st.subheader("You said:")
                    st.write(spoken_text)
                    answer = ai_answer(spoken_text)
                    answer = output_guardrail(answer)
                    st.session_state.last_voice_answer = answer
                    st.subheader("☁️ CloudAI Answer")
                    st.write(answer)
                    audio_reply = text_to_voice(answer, tts_language)
                    if audio_reply:
                        st.audio(audio_reply, format="audio/mp3")


# 22. QUIZ GENERATOR

elif st.session_state.page == "Quiz Generator":
    st.header("📝 Quiz Generator")
    topic = st.text_input("Enter quiz topic", placeholder="Example: Python Basics")
    count = st.slider("Number of questions", 3, 10, 5)
    if st.button("Generate Quiz"):
        if not topic.strip():
            st.warning("Enter a topic.")
        else:
            prompt = f"""
Create {count} multiple-choice questions about {topic}.
Give four options A, B, C and D.
Mark the correct answer and explain each answer briefly.
"""
            with st.spinner("Creating quiz..."):
                answer = ai_answer(prompt)
            st.markdown(output_guardrail(answer))


# 23. CODING ASSISTANT

elif st.session_state.page == "Coding Assistant":
    st.header("💻 Coding Assistant")
    language = st.selectbox(
        "Programming language",
        ["Python", "JavaScript", "HTML/CSS", "Java", "C++"]
    )
    task = st.text_area(
        "Describe your coding task",
        placeholder="Write a program to check even or odd numbers."
    )
    if st.button("Generate Code"):
        if not task.strip():
            st.warning("Enter a coding task.")
        else:
            prompt = f"""
Programming language: {language}
Task: {task}
Give complete working code and explain it simply.
"""
            with st.spinner("Writing code..."):
                answer = ai_answer(prompt)
            st.markdown(output_guardrail(answer))


# 24. IMAGE GALLERY

elif st.session_state.page == "Image Gallery":
    st.header("🖼️ Image Gallery")
    images = sorted(
        IMAGE_DIR.glob("*.png"),
        key=lambda p: p.stat().st_mtime,
        reverse=True
    )
    if not images:
        st.info("Your image gallery is empty.")
    else:
        cols = st.columns(3)
        for i, image_path in enumerate(images):
            with cols[i % 3]:
                st.image(str(image_path), use_container_width=True)
                st.caption(image_path.name)


# 25. CHAT HISTORY

elif st.session_state.page == "Chat History":
    st.header("🗂️ Chat History")
    chats = get_chats()
    if not chats:
        st.info("No saved chats yet.")

    for chat_id, title, updated in chats:
        col1, col2 = st.columns([4, 1])
        with col1:
            st.write(f"**{title}**")
            st.caption(updated)
        with col2:
            if st.button("Open", key=f"open_{chat_id}"):
                load_chat(chat_id)
                st.rerun()


# 26. GUARDRAILS DASHBOARD

elif st.session_state.page == "Guardrails Dashboard":
    st.header("🛡️ Guardrails Dashboard")
    st.write("CloudAI Pro request safety monitoring.")
    col1, col2 = st.columns(2)
    col1.metric("Allowed Requests", st.session_state.guardrail_allowed)
    col2.metric("Blocked Requests", st.session_state.guardrail_blocked)
    st.info(
        "Input checks block requests asking for hidden instructions or credentials. "
        "Output checks redact common API-key and password patterns."
    )


# 27. FOOTER

st.divider()
st.caption("☁️ CloudAI Pro | AI Chat • Search • Maps • Voice • Images • Guardrails")