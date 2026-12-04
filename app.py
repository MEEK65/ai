import asyncio
import atexit
import base64
import binascii
import json
import os
import threading
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import anthropic
import edge_tts
import mysql.connector
import requests
from apscheduler.schedulers.background import BackgroundScheduler
from dotenv import load_dotenv
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
from google import genai
from werkzeug.utils import secure_filename

load_dotenv()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
AUDIO_FOLDER = os.path.join(BASE_DIR, "audio_exports")
DATA_FILE = os.path.join(BASE_DIR, "data_store.json")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(AUDIO_FOLDER, exist_ok=True)

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "gif", "webp", "mp4", "mov"}

app = Flask(__name__, static_folder=BASE_DIR)
CORS(app)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024  # 50 MB max upload

store_lock = threading.Lock()


def default_store() -> Dict[str, Any]:
    return {
        "products": [],
        "customers": [],
        "orders": [],
        "posts": [],
        "campaigns": [],
        "social_connections": [
            {"id": 1, "platform": "Instagram", "account_name": "@balajijeweltrends", "connected": False},
            {"id": 2, "platform": "Facebook", "account_name": "Balaji Jewel Trends", "connected": False},
            {"id": 3, "platform": "WhatsApp", "account_name": "Balaji Jewel Trends Business", "connected": False},
        ],
        "settings": {},
        "notifications": [],
    }


def load_store() -> Dict[str, Any]:
    with store_lock:
        if not os.path.exists(DATA_FILE):
            data = default_store()
            with open(DATA_FILE, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            return data
        with open(DATA_FILE, "r", encoding="utf-8") as f:
            try:
                data = json.load(f)
            except json.JSONDecodeError:
                data = default_store()
        for k, v in default_store().items():
            if k not in data:
                data[k] = v
        return data


def save_store(data: Dict[str, Any]) -> None:
    with store_lock:
        with open(DATA_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)


def next_id(items: List[Dict[str, Any]]) -> int:
    return max((int(item.get("id", 0)) for item in items), default=0) + 1


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def mysql_connection():
    """Open the configured MySQL database or fail with a useful configuration error."""
    required = ("MYSQL_HOST", "MYSQL_USER", "MYSQL_DATABASE")
    missing = [key for key in required if not os.getenv(key, "").strip()]
    if missing:
        raise RuntimeError(f"MySQL configuration is missing: {', '.join(missing)}")
    return mysql.connector.connect(
        host=os.environ["MYSQL_HOST"].strip(),
        port=int(os.getenv("MYSQL_PORT", "3306")),
        user=os.environ["MYSQL_USER"].strip(),
        password=os.getenv("MYSQL_PASSWORD", ""),
        database=os.environ["MYSQL_DATABASE"].strip(),
        connection_timeout=8,
    )


def require_mysql():
    try:
        return mysql_connection()
    except (mysql.connector.Error, ValueError, RuntimeError) as exc:
        app.logger.error("MySQL connection failed: %s", exc)
        raise RuntimeError("MySQL is unavailable. Check MYSQL_* settings and apply schema.sql.") from exc


# ---------------------------------------------------------------------------
# Static, Media & Audio Serving
# ---------------------------------------------------------------------------

@app.route("/")
def serve_index():
    return send_from_directory(BASE_DIR, "index.html")


@app.route("/uploads/<path:filename>")
def serve_upload(filename: str):
    return send_from_directory(app.config["UPLOAD_FOLDER"], filename)


@app.route("/audio/<path:filename>")
def serve_audio(filename: str):
    return send_from_directory(AUDIO_FOLDER, filename)


@app.route("/download/<path:filename>")
def download_audio(filename: str):
    return send_from_directory(AUDIO_FOLDER, filename, as_attachment=True)


@app.route("/api/upload-media", methods=["POST"])
def upload_media():
    if "file" not in request.files:
        return jsonify({"error": "No file part in request"}), 400
    file = request.files["file"]
    if not file or file.filename == "":
        return jsonify({"error": "No file selected"}), 400
    if not allowed_file(file.filename):
        return jsonify({"error": "Unsupported file type"}), 400

    ext = file.filename.rsplit(".", 1)[1].lower()
    safe_name = secure_filename(file.filename.rsplit(".", 1)[0]) or "media"
    unique_name = f"{safe_name}_{uuid.uuid4().hex[:8]}.{ext}"
    save_path = os.path.join(app.config["UPLOAD_FOLDER"], unique_name)
    file.save(save_path)

    base_url = os.getenv("PUBLIC_BASE_URL", request.host_url.rstrip("/")).rstrip("/")
    public_url = f"{base_url}/uploads/{unique_name}"
    return jsonify({"url": public_url, "filename": unique_name}), 201


# ---------------------------------------------------------------------------
# AI Content & Voiceover Generation
# ---------------------------------------------------------------------------

def call_llm(prompt: str, provider: str = "auto") -> Tuple[Optional[str], str]:
    """Call Claude or Gemini based on provider ('claude', 'gemini', 'auto')."""
    pref = (provider or os.getenv("PREFERRED_AI_ENGINE", "auto")).strip().lower()
    anthropic_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()

    has_claude = bool(anthropic_key and not anthropic_key.startswith("your_"))
    has_gemini = bool(gemini_key and not gemini_key.startswith("your_"))

    order = (
        ["claude", "gemini"] if pref == "claude"
        else ["gemini", "claude"] if pref == "gemini"
        else ["claude", "gemini"]
    )

    for engine in order:
        if engine == "claude" and has_claude:
            try:
                client = anthropic.Anthropic(api_key=anthropic_key)
                msg = client.messages.create(
                    model=os.getenv("ANTHROPIC_MODEL", "claude-3-5-sonnet-latest"),
                    max_tokens=600,
                    messages=[{"role": "user", "content": prompt}],
                )
                text = "".join(
                    block.text for block in msg.content if getattr(block, "type", "") == "text"
                ).strip()
                if text:
                    return text, "claude"
            except Exception as exc:
                app.logger.warning("Claude API failed: %s", exc)

        if engine == "gemini" and has_gemini:
            try:
                client = genai.Client(api_key=gemini_key)
                resp = client.models.generate_content(
                    model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
                    contents=prompt,
                )
                text = (resp.text or "").strip()
                if text:
                    return text, "gemini"
            except Exception as exc:
                app.logger.warning("Gemini API failed: %s", exc)

    return None, "fallback"


@app.route("/api/generate-post", methods=["POST"])
def generate_post():
    data = request.get_json(silent=True) or {}
    product_name = (data.get("product") or "").strip()
    description = (data.get("description") or "").strip()
    content_type = (data.get("content_type") or "Instagram Post").strip()
    language = (data.get("language") or "English").strip()
    provider = (data.get("provider") or "auto").strip().lower()

    if not product_name:
        return jsonify({"error": "Product name is required"}), 400

    prompt = (
        f"You are a senior social media copywriter for Balaji Jewel Trends, a luxury Indian jewellery brand.\n"
        f"Write an engaging {content_type} in {language} for the following jewellery piece:\n"
        f"- Product Name: {product_name}\n"
        f"- Details: {description or 'Handcrafted fine jewellery'}\n\n"
        f"Requirements:\n"
        f"1. Warm, aspirational, conversion-focused tone suited for Indian jewellery buyers.\n"
        f"2. Include a clear call-to-action (e.g., DM to order, visit showroom, WhatsApp us).\n"
        f"3. End with 6-10 relevant jewellery hashtags.\n"
        f"Return only the ready-to-publish caption and hashtags."
    )

    generated_text, used_provider = call_llm(prompt, provider)
    if not generated_text:
        details = description or "Handcrafted fine jewellery"
        if language.lower() == "hindi":
            generated_text = f"✨ पेश है {product_name}! ✨\n\n{details}\n\nआज ही ऑर्डर करें या हमारे शोरूम पर पधारें।\n\n#BalajiJewelTrends #IndianJewellery #GoldJewellery"
        elif language.lower() == "hinglish":
            generated_text = f"✨ Introducing {product_name}! ✨\n\n{details}\n\nApni favourite jewellery aaj hi book karein! DM ya WhatsApp karein.\n\n#BalajiJewelTrends #IndianJewellery #BridalJewellery"
        else:
            generated_text = f"✨ Discover {product_name}! ✨\n\n{details}\n\nDM us or visit Balaji Jewel Trends to make it yours today.\n\n#BalajiJewelTrends #FineJewellery #LuxuryJewels"

    return jsonify({"content": generated_text, "provider": used_provider})


def anthropic_json(prompt: str) -> Dict[str, Any]:
    api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    if not api_key or api_key.startswith("your_"):
        raise RuntimeError("ANTHROPIC_API_KEY is not configured.")
    response = requests.post(
        "https://api.anthropic.com/v1/messages",
        headers={
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        },
        json={
            "model": os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-5"),
            "max_tokens": 2200,
            "tools": [{"type": "web_search_20250305", "name": "web_search", "max_uses": 4}],
            "messages": [{"role": "user", "content": prompt}],
        },
        timeout=60,
    )
    if not response.ok:
        try:
            error = response.json().get("error", {}).get("message", "Anthropic API request failed.")
        except (ValueError, AttributeError):
            error = "Anthropic API request failed."
        raise RuntimeError(f"Anthropic API error (HTTP {response.status_code}): {error}")
    message = response.json()
    if not isinstance(message, dict):
        raise ValueError("Claude returned an unexpected response. Please retry.")
    content = message.get("content") or []
    text = "".join(
        block.get("text", "") for block in content
        if isinstance(block, dict) and block.get("type") == "text"
    ).strip()
    if not text:
        raise ValueError("Claude returned no text. Please retry.")
    if text.startswith("```"):
        text = text.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    try:
        result = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError("Claude returned invalid JSON. Please retry.") from exc
    if not isinstance(result, dict):
        raise ValueError("Claude returned an unexpected response. Please retry.")
    return result


@app.route("/api/ai-researcher", methods=["POST"])
def ai_researcher():
    data = request.get_json(silent=True) or {}
    if not isinstance(data, dict):
        return jsonify({"error": "A JSON object is required."}), 400
    raw_category = data.get("category")
    category = raw_category.strip() if isinstance(raw_category, str) else ""
    categories = {"Bridal Gold", "Diamond", "Daily Wear", "Festive"}
    if category not in categories:
        return jsonify({"error": f"Category must be one of: {', '.join(sorted(categories))}"}), 400

    prompt = f"""You are a senior Indian jewellery social-content strategist for Balaji Jewel Trends.
Create useful, conversion-focused content for the category "{category}" as of {datetime.now().strftime('%B %Y')}.
Base buyer-psychology notes on plausible Indian jewellery shopping motivations; do not invent statistics, claim live web research, or state unverifiable trends as facts.
Return ONLY valid JSON with exactly these keys:
{{
  "buyer_psychology": ["3 concise category-relevant insights"],
  "sources": [{{"title": "Source title", "url": "https://..."}}, {{"title": "Source title", "url": "https://..."}}],
  "reel_script": {{
    "hook_3_seconds": "A spoken/on-screen opening hook",
    "scenes": [{{"time": "0-3s", "visual": "shot direction", "voiceover": "spoken line"}}],
    "voiceover": "Complete, natural voiceover text"
  }},
  "caption": "High-converting Instagram/Facebook caption with a WhatsApp or website sales CTA and relevant hashtags",
  "image_prompt": "Detailed luxury jewellery photography prompt for Gemini Image Generation; include composition, lighting, materials, background, camera style, and negative constraints"
}}
Use web search for recent India-specific buyer and jewellery-market context. Cite 2-4 real sources from your search in "sources"; never invent a source or URL. Use 4-6 short scenes, avoid misleading product claims, and make the CTA actionable without inventing a business URL or phone number."""
    try:
        return jsonify(anthropic_json(prompt))
    except (requests.RequestException, ValueError, RuntimeError) as exc:
        app.logger.warning("AI trend research failed: %s", exc)
        return jsonify({"error": str(exc)}), 502


@app.route("/api/generate-image", methods=["POST"])
def generate_image():
    data = request.get_json(silent=True) or {}
    if not isinstance(data, dict):
        return jsonify({"error": "A JSON object is required."}), 400
    raw_prompt = data.get("image_prompt")
    image_prompt = raw_prompt.strip() if isinstance(raw_prompt, str) else ""
    if not image_prompt:
        return jsonify({"error": "An image_prompt is required"}), 400
    if len(image_prompt) > 4000:
        return jsonify({"error": "image_prompt must be 4000 characters or fewer"}), 400
    caption = data.get("caption")
    if not isinstance(caption, str) or not caption.strip():
        return jsonify({"error": "A caption is required to save this image for approval."}), 400
    video_script = data.get("video_script") or ""
    raw_platform = data.get("platform") or "Instagram"
    platform = raw_platform.strip() if isinstance(raw_platform, str) else ""
    if not isinstance(video_script, str) or platform not in ("Instagram", "Facebook", "WhatsApp"):
        return jsonify({"error": "A valid video script and platform are required."}), 400
    hashtags = data.get("hashtags") or ""
    if not isinstance(hashtags, str):
        return jsonify({"error": "Hashtags must be text."}), 400
    title = data.get("title") or data.get("category") or "AI Jewellery Post"
    if not isinstance(title, str):
        return jsonify({"error": "Post title must be text."}), 400

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key.startswith("your_"):
        return jsonify({"error": "GEMINI_API_KEY is not configured."}), 503
    try:
        db_check = require_mysql()
        db_check.close()
    except RuntimeError as exc:
        return jsonify({"error": str(exc)}), 503

    model = os.getenv("GEMINI_IMAGE_MODEL", "imagen-3.0-generate-002").strip()
    try:
        response = requests.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:predict",
            params={"key": api_key},
            json={
                "instances": [{"prompt": image_prompt}],
                "parameters": {"sampleCount": 1, "aspectRatio": "1:1"},
            },
            timeout=90,
        )
        response_data = response.json()
        if not isinstance(response_data, dict):
            return jsonify({"error": "Gemini returned an invalid image response."}), 502
        if not response.ok:
            app.logger.warning("Gemini Imagen request failed: HTTP %s", response.status_code)
            return jsonify({"error": "Gemini image generation failed. Check API access and model configuration."}), 502
        predictions = response_data.get("predictions") or []
        encoded_image = (
            predictions[0].get("bytesBase64Encoded")
            if predictions and isinstance(predictions[0], dict) else None
        )
        if not encoded_image:
            return jsonify({"error": "Gemini returned no generated image."}), 502
        image_bytes = base64.b64decode(encoded_image, validate=True)
        if not image_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
            return jsonify({"error": "Gemini returned an unsupported image format."}), 502
    except (requests.RequestException, ValueError, KeyError, binascii.Error) as exc:
        app.logger.warning("Gemini image generation failed: %s", exc)
        return jsonify({"error": "Gemini image generation failed. Please retry."}), 502

    filename = f"ai_jewellery_{uuid.uuid4().hex}.png"
    try:
        with open(os.path.join(UPLOAD_FOLDER, filename), "wb") as image_file:
            image_file.write(image_bytes)
    except OSError as exc:
        app.logger.error("Could not save generated image: %s", exc)
        return jsonify({"error": "Could not save the generated image to local storage."}), 500
    base_url = os.getenv("PUBLIC_BASE_URL", request.host_url.rstrip("/")).rstrip("/")
    image_url = f"{base_url}/uploads/{filename}"

    title = title.strip()[:255]
    caption = caption.strip()

    connection = None
    try:
        connection = require_mysql()
        cursor = connection.cursor()
        cursor.execute(
            """INSERT INTO posts
               (platform, title, caption, hashtags, media_url, image_url, video_script, ai_generated, status)
               VALUES (%s, %s, %s, %s, %s, %s, %s, TRUE, 'Pending Approval')""",
            (platform, title, caption, hashtags, image_url, image_url, video_script),
        )
        connection.commit()
        post_id = cursor.lastrowid
    except (mysql.connector.Error, RuntimeError) as exc:
        try:
            os.remove(os.path.join(UPLOAD_FOLDER, filename))
        except OSError:
            app.logger.warning("Could not remove image after database failure: %s", filename)
        app.logger.error("Could not save generated image for approval: %s", exc)
        return jsonify({"error": str(exc)}), 503
    finally:
        if connection:
            connection.close()

    return jsonify({
        "id": post_id, "title": title, "platform": platform, "caption": caption,
        "video_script": video_script, "image_url": image_url, "media_url": image_url,
        "status": "Pending Approval",
    }), 201


def build_manager_report_text(language: str = "English") -> str:
    store = load_store()
    posts = store.get("posts", [])
    campaigns = store.get("campaigns", [])
    products = store.get("products", [])
    orders = store.get("orders", [])

    published = [p for p in posts if p.get("status") == "Published"]
    approved = [p for p in posts if p.get("status") == "Approved"]
    failed = [p for p in posts if p.get("status") == "Failed"]

    lang = (language or "English").strip().lower()
    if lang == "hindi":
        parts = [
            "नमस्ते! मैं बालाजी ज्वेल ट्रेंड्स का एआई मैनेजर हूँ। यहाँ आज की कार्य रिपोर्ट है।",
            f"कुल {len(published)} पोस्ट सफलतापूर्वक पब्लिश हो चुकी हैं, {len(approved)} पोस्ट शेड्यूल के लिए तैयार हैं, और {len(failed)} पोस्ट असफल हुई हैं।",
            f"अभी {len(campaigns)} व्हाट्सएप कैंपेन, {len(products)} प्रोडक्ट्स और {len(orders)} ऑर्डर्स सिस्टम में दर्ज हैं।",
        ]
        if published:
            latest = published[-1]
            parts.append(f"आखिरी पब्लिश पोस्ट {latest.get('platform', 'सोशल मीडिया')} पर थी: {latest.get('title', 'ज्वेलरी पोस्ट')}।")
        if failed:
            parts.append(f"कृपया ध्यान दें: {failed[-1].get('platform', '')} पर एक पोस्ट असफल हुई है।")
        return " ".join(parts)

    if lang == "hinglish":
        parts = [
            "Namaste! Main Balaji Jewel Trends ka AI Manager hoon. Yeh rahi aapki latest work report.",
            f"Abhi tak {len(published)} posts successfully publish ho chuki hain, {len(approved)} posts scheduled aur approved hain, aur {len(failed)} posts fail hui hain.",
            f"System mein {len(campaigns)} WhatsApp campaigns, {len(products)} products aur {len(orders)} orders active hain.",
        ]
        if published:
            latest = published[-1]
            parts.append(f"Latest published post {latest.get('platform', 'social media')} par thi: {latest.get('title', 'Jewellery post')}.")
        if failed:
            parts.append(f"Dhyan dein: {failed[-1].get('platform', '')} par ek post fail hui hai.")
        return " ".join(parts)

    parts = [
        "Hello! This is your AI Manager for Balaji Jewel Trends with your latest work report.",
        f"We have {len(published)} published posts, {len(approved)} approved posts queued for scheduling, and {len(failed)} failed posts.",
        f"Your workspace currently tracks {len(campaigns)} WhatsApp campaigns, {len(products)} jewellery products, and {len(orders)} customer orders.",
    ]
    if published:
        latest = published[-1]
        parts.append(f"The most recent published post on {latest.get('platform', 'social media')} was {latest.get('title', 'a jewellery update')}.")
    if failed:
        parts.append(f"Action needed: a post on {failed[-1].get('platform', 'social media')} failed to publish.")
    return " ".join(parts)


@app.route("/api/manager-report", methods=["POST"])
def manager_report():
    data = request.get_json(silent=True) or {}
    language = (data.get("language") or "English").strip()
    provider = (data.get("provider") or "auto").strip().lower()
    base_report = build_manager_report_text(language)
    llm_prompt = (
        f"You are the AI Social Media Manager for Balaji Jewel Trends. "
        f"Rewrite the following status facts into a natural, concise 3-4 sentence spoken work report in {language} "
        f"(no markdown, no emojis, ready for text-to-speech):\n\n{base_report}"
    )
    polished, used_provider = call_llm(llm_prompt, provider)
    return jsonify({"report": polished or base_report, "language": language, "provider": used_provider})


@app.route("/api/generate-voice", methods=["POST"])
def generate_voice():
    data = request.get_json(silent=True) or {}
    mode = (data.get("mode") or "custom").strip().lower()
    language = (data.get("language") or "English").strip()
    text = (data.get("text") or "").strip()
    if mode == "report" or not text:
        if mode == "report":
            text = build_manager_report_text(language)

    voice = (data.get("voice") or "en-IN-NeerjaNeural").strip()

    allowed_voices = {
        "en-IN-NeerjaNeural",
        "en-IN-PrabhatNeural",
        "hi-IN-SwaraNeural",
        "hi-IN-MadhurNeural",
    }
    if voice not in allowed_voices:
        voice = "en-IN-NeerjaNeural"

    if not text:
        return jsonify({"error": "Text is required to generate voiceover"}), 400

    filename = f"voice_{uuid.uuid4().hex[:10]}.mp3"
    output_path = os.path.join(AUDIO_FOLDER, filename)

    async def _synthesize():
        communicate = edge_tts.Communicate(text=text, voice=voice)
        await communicate.save(output_path)

    try:
        asyncio.run(_synthesize())
        return jsonify({
            "audio_url": f"/audio/{filename}",
            "download_url": f"/download/{filename}",
            "filename": filename,
            "voice": voice,
            "report": text if mode == "report" else None,
        })
    except Exception as exc:
        return jsonify({"error": f"Voice generation failed: {str(exc)}"}), 500


# ---------------------------------------------------------------------------
# Products, Customers, Orders, Campaigns CRUD (data_store.json)
# ---------------------------------------------------------------------------

@app.route("/api/products", methods=["GET", "POST"])
def products_collection():
    store = load_store()
    if request.method == "GET":
        return jsonify(list(reversed(store["products"])))

    data = request.get_json(silent=True) or {}
    name = (data.get("name") or "").strip()
    if not name:
        return jsonify({"error": "Product name is required"}), 400

    item = {
        "id": next_id(store["products"]),
        "name": name,
        "category": data.get("category", "General"),
        "metal": data.get("metal", "22K Gold"),
        "price": float(data.get("price") or 0),
        "stock": int(data.get("stock") or 0),
        "description": data.get("description", ""),
        "image_url": data.get("image_url", ""),
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    store["products"].append(item)
    save_store(store)
    return jsonify(item), 201


@app.route("/api/products/<int:item_id>", methods=["PUT", "DELETE"])
def product_item(item_id: int):
    store = load_store()
    if request.method == "DELETE":
        store["products"] = [p for p in store["products"] if p["id"] != item_id]
        save_store(store)
        return jsonify({"deleted": item_id})

    data = request.get_json(silent=True) or {}
    for p in store["products"]:
        if p["id"] == item_id:
            p.update({
                "name": data.get("name", p["name"]),
                "category": data.get("category", p["category"]),
                "metal": data.get("metal", p["metal"]),
                "price": float(data.get("price", p["price"])),
                "stock": int(data.get("stock", p["stock"])),
                "description": data.get("description", p.get("description", "")),
                "image_url": data.get("image_url", p.get("image_url", "")),
            })
            save_store(store)
            return jsonify(p)
    return jsonify({"error": "Product not found"}), 404


@app.route("/api/customers", methods=["GET", "POST"])
def customers_collection():
    store = load_store()
    if request.method == "GET":
        return jsonify(list(reversed(store["customers"])))

    data = request.get_json(silent=True) or {}
    name = (data.get("name") or "").strip()
    phone = (data.get("phone") or "").strip()
    if not name or not phone:
        return jsonify({"error": "Customer name and phone are required"}), 400

    item = {
        "id": next_id(store["customers"]),
        "name": name,
        "phone": phone,
        "email": data.get("email", ""),
        "city": data.get("city", ""),
        "consent": bool(data.get("consent", True)),
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    store["customers"].append(item)
    save_store(store)
    return jsonify(item), 201


@app.route("/api/customers/<int:item_id>", methods=["PUT", "DELETE"])
def customer_item(item_id: int):
    store = load_store()
    if request.method == "DELETE":
        store["customers"] = [c for c in store["customers"] if c["id"] != item_id]
        save_store(store)
        return jsonify({"deleted": item_id})

    data = request.get_json(silent=True) or {}
    for c in store["customers"]:
        if c["id"] == item_id:
            c.update({
                "name": data.get("name", c["name"]),
                "phone": data.get("phone", c["phone"]),
                "email": data.get("email", c.get("email", "")),
                "city": data.get("city", c.get("city", "")),
                "consent": bool(data.get("consent", c.get("consent", True))),
            })
            save_store(store)
            return jsonify(c)
    return jsonify({"error": "Customer not found"}), 404


@app.route("/api/orders", methods=["GET", "POST"])
def orders_collection():
    store = load_store()
    if request.method == "GET":
        return jsonify(list(reversed(store["orders"])))

    data = request.get_json(silent=True) or {}
    customer_name = (data.get("customer_name") or "").strip()
    product_name = (data.get("product_name") or "").strip()
    if not customer_name or not product_name:
        return jsonify({"error": "Customer name and product name are required"}), 400

    item = {
        "id": next_id(store["orders"]),
        "customer_id": data.get("customer_id"),
        "customer_name": customer_name,
        "product_name": product_name,
        "amount": float(data.get("amount") or 0),
        "status": data.get("status", "Pending"),
        "order_date": data.get("order_date") or datetime.now().strftime("%Y-%m-%d"),
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    store["orders"].append(item)
    save_store(store)
    return jsonify(item), 201


@app.route("/api/orders/<int:item_id>", methods=["PUT", "DELETE"])
def order_item(item_id: int):
    store = load_store()
    if request.method == "DELETE":
        store["orders"] = [o for o in store["orders"] if o["id"] != item_id]
        save_store(store)
        return jsonify({"deleted": item_id})

    data = request.get_json(silent=True) or {}
    for o in store["orders"]:
        if o["id"] == item_id:
            o.update({
                "customer_name": data.get("customer_name", o["customer_name"]),
                "product_name": data.get("product_name", o["product_name"]),
                "amount": float(data.get("amount", o["amount"])),
                "status": data.get("status", o["status"]),
                "order_date": data.get("order_date", o["order_date"]),
            })
            save_store(store)
            return jsonify(o)
    return jsonify({"error": "Order not found"}), 404


@app.route("/api/campaigns", methods=["GET", "POST"])
def campaigns_collection():
    store = load_store()
    if request.method == "GET":
        return jsonify(list(reversed(store["campaigns"])))

    data = request.get_json(silent=True) or {}
    name = (data.get("name") or "").strip()
    if not name:
        return jsonify({"error": "Campaign name is required"}), 400

    item = {
        "id": next_id(store["campaigns"]),
        "name": name,
        "platform": data.get("platform", "Instagram"),
        "budget": float(data.get("budget") or 0),
        "status": data.get("status", "Active"),
        "start_date": data.get("start_date"),
        "end_date": data.get("end_date"),
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    store["campaigns"].append(item)
    save_store(store)
    return jsonify(item), 201


@app.route("/api/campaigns/<int:item_id>", methods=["PUT", "DELETE"])
def campaign_item(item_id: int):
    store = load_store()
    if request.method == "DELETE":
        store["campaigns"] = [c for c in store["campaigns"] if c["id"] != item_id]
        save_store(store)
        return jsonify({"deleted": item_id})

    data = request.get_json(silent=True) or {}
    for c in store["campaigns"]:
        if c["id"] == item_id:
            c.update({
                "name": data.get("name", c["name"]),
                "platform": data.get("platform", c["platform"]),
                "budget": float(data.get("budget", c["budget"])),
                "status": data.get("status", c["status"]),
                "start_date": data.get("start_date", c.get("start_date")),
                "end_date": data.get("end_date", c.get("end_date")),
            })
            save_store(store)
            return jsonify(c)
    return jsonify({"error": "Campaign not found"}), 404


# ---------------------------------------------------------------------------
# Posts CRUD, Publishing & Notifications
# ---------------------------------------------------------------------------

def normalize_datetime(dt_str: Optional[str]) -> Optional[str]:
    if not dt_str:
        return None
    cleaned = dt_str.strip().replace("T", " ")
    if len(cleaned) == 16:
        cleaned += ":00"
    return cleaned


@app.route("/api/posts", methods=["GET", "POST"])
def posts_collection():
    store = load_store()
    if request.method == "GET":
        return jsonify(list(reversed(store["posts"])))

    data = request.get_json(silent=True) or {}
    platform = (data.get("platform") or "Instagram").strip()
    title = (data.get("title") or "Untitled Post").strip()
    caption = (data.get("caption") or "").strip()
    if not caption:
        return jsonify({"error": "Post caption is required"}), 400

    scheduled_at = normalize_datetime(data.get("scheduled_at"))
    status = data.get("status") or ("Approved" if scheduled_at else "Draft")

    item = {
        "id": next_id(store["posts"]),
        "platform": platform,
        "title": title,
        "caption": caption,
        "hashtags": data.get("hashtags", ""),
        "media_url": data.get("media_url", ""),
        "status": status,
        "scheduled_at": scheduled_at,
        "published_at": None,
        "external_post_id": None,
        "error_message": None,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    store["posts"].append(item)
    save_store(store)
    return jsonify(item), 201


@app.route("/api/posts/<int:post_id>", methods=["PUT", "DELETE"])
def post_item(post_id: int):
    store = load_store()
    if request.method == "DELETE":
        store["posts"] = [p for p in store["posts"] if p["id"] != post_id]
        save_store(store)
        return jsonify({"deleted": post_id})

    data = request.get_json(silent=True) or {}
    for p in store["posts"]:
        if p["id"] == post_id:
            if "scheduled_at" in data:
                p["scheduled_at"] = normalize_datetime(data["scheduled_at"])
            for field in ("platform", "title", "caption", "hashtags", "media_url", "status"):
                if field in data:
                    p[field] = data[field]
            save_store(store)
            return jsonify(p)
    return jsonify({"error": "Post not found"}), 404


def publish_to_instagram(post: Dict[str, Any]) -> str:
    version = os.getenv("META_GRAPH_API_VERSION", "v21.0")
    ig_user_id = os.getenv("IG_USER_ID", "").strip()
    token = os.getenv("META_ACCESS_TOKEN", "").strip()
    if not ig_user_id or not token:
        raise RuntimeError("IG_USER_ID or META_ACCESS_TOKEN is not configured in .env")

    media_url = (post.get("media_url") or "").strip()
    if not media_url:
        raise RuntimeError("Instagram requires an image_url (upload media first)")

    full_caption = f"{post.get('caption', '')}\n\n{post.get('hashtags', '')}".strip()

    create_url = f"https://graph.facebook.com/{version}/{ig_user_id}/media"
    create_resp = requests.post(
        create_url,
        data={"image_url": media_url, "caption": full_caption, "access_token": token},
        timeout=30,
    )
    create_data = create_resp.json()
    if not create_resp.ok or "id" not in create_data:
        raise RuntimeError(f"Instagram container error: {create_data}")

    publish_url = f"https://graph.facebook.com/{version}/{ig_user_id}/media_publish"
    pub_resp = requests.post(
        publish_url,
        data={"creation_id": create_data["id"], "access_token": token},
        timeout=30,
    )
    pub_data = pub_resp.json()
    if not pub_resp.ok or "id" not in pub_data:
        raise RuntimeError(f"Instagram publish error: {pub_data}")

    return str(pub_data["id"])


def publish_to_facebook(post: Dict[str, Any]) -> str:
    version = os.getenv("META_GRAPH_API_VERSION", "v21.0")
    page_id = os.getenv("FB_PAGE_ID", "").strip()
    token = os.getenv("META_ACCESS_TOKEN", "").strip()
    if not page_id or not token:
        raise RuntimeError("FB_PAGE_ID or META_ACCESS_TOKEN is not configured in .env")

    full_message = f"{post.get('caption', '')}\n\n{post.get('hashtags', '')}".strip()
    media_url = (post.get("media_url") or "").strip()

    if media_url:
        url = f"https://graph.facebook.com/{version}/{page_id}/photos"
        payload = {"url": media_url, "caption": full_message, "access_token": token}
    else:
        url = f"https://graph.facebook.com/{version}/{page_id}/feed"
        payload = {"message": full_message, "access_token": token}

    resp = requests.post(url, data=payload, timeout=30)
    data = resp.json()
    if not resp.ok or "id" not in data:
        raise RuntimeError(f"Facebook publish error: {data}")

    return str(data["id"])


def publish_to_whatsapp(post: Dict[str, Any], customers: List[Dict[str, Any]]) -> str:
    version = os.getenv("META_GRAPH_API_VERSION", "v21.0")
    phone_number_id = os.getenv("WHATSAPP_PHONE_NUMBER_ID", "").strip()
    token = os.getenv("WHATSAPP_ACCESS_TOKEN", "").strip()
    template_name = os.getenv("WHATSAPP_TEMPLATE_NAME", "jewellery_promo").strip()
    template_lang = os.getenv("WHATSAPP_TEMPLATE_LANG", "en_US").strip()

    if not phone_number_id or not token:
        raise RuntimeError("WHATSAPP_PHONE_NUMBER_ID or WHATSAPP_ACCESS_TOKEN is not configured in .env")

    opted_in = [c for c in customers if c.get("consent", True)]
    if not opted_in:
        raise RuntimeError("No opted-in customers (consent = true) found for WhatsApp broadcast")

    url = f"https://graph.facebook.com/{version}/{phone_number_id}/messages"
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}

    sent_ids: List[str] = []
    errors: List[str] = []

    for cust in opted_in:
        phone = "".join(ch for ch in str(cust.get("phone", "")) if ch.isdigit())
        if not phone:
            continue
        payload = {
            "messaging_product": "whatsapp",
            "to": phone,
            "type": "template",
            "template": {
                "name": template_name,
                "language": {"code": template_lang},
            },
        }
        resp = requests.post(url, json=payload, headers=headers, timeout=20)
        data = resp.json()
        if resp.ok and data.get("messages"):
            sent_ids.append(data["messages"][0]["id"])
        else:
            errors.append(f"{phone}: {data}")

    if not sent_ids:
        raise RuntimeError(f"WhatsApp broadcast failed for all recipients: {'; '.join(errors)}")

    return f"wa_batch:{len(sent_ids)}_sent"


def send_whatsapp_owner_alert(message: str) -> None:
    admin_phone = "".join(ch for ch in os.getenv("ADMIN_WHATSAPP_PHONE", "") if ch.isdigit())
    phone_number_id = os.getenv("WHATSAPP_PHONE_NUMBER_ID", "").strip()
    token = os.getenv("WHATSAPP_ACCESS_TOKEN", "").strip()
    version = os.getenv("META_GRAPH_API_VERSION", "v21.0")

    if not admin_phone or not phone_number_id or not token:
        return

    try:
        url = f"https://graph.facebook.com/{version}/{phone_number_id}/messages"
        headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
        payload = {
            "messaging_product": "whatsapp",
            "to": admin_phone,
            "type": "text",
            "text": {"body": message[:4000]},
        }
        requests.post(url, json=payload, headers=headers, timeout=15)
    except Exception as exc:
        app.logger.warning("WhatsApp owner alert failed: %s", exc)


def send_webhook_alert(payload: Dict[str, Any]) -> None:
    webhook_url = os.getenv("NOTIFICATION_WEBHOOK_URL", "").strip()
    if not webhook_url:
        return
    try:
        requests.post(webhook_url, json=payload, timeout=10)
    except Exception as exc:
        app.logger.warning("Webhook alert failed: %s", exc)


def send_publish_notification(
    store: Dict[str, Any],
    post_id: int,
    platform: str,
    status: str,
    post_preview: str,
    error_message: Optional[str] = None,
) -> None:
    now_str = datetime.now().strftime("%I:%M %p, %d %b %Y")
    preview = (post_preview or "").strip().replace("\n", " ")[:80]
    if status == "Published":
        msg = f"Posted to {platform} at {now_str}: \"{preview}\""
    else:
        msg = f"Failed on {platform} at {now_str}: {error_message or 'Unknown error'}"

    store["notifications"].append({
        "id": next_id(store["notifications"]),
        "post_id": post_id,
        "platform": platform,
        "status": status,
        "message": msg,
        "is_read": False,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    })
    save_store(store)

    send_whatsapp_owner_alert(f"[Balaji Jewel Trends] {msg}")
    send_webhook_alert({
        "post_id": post_id,
        "platform": platform,
        "status": status,
        "message": msg,
        "timestamp": now_str,
    })


def execute_publish_post(post_id: int) -> Tuple[bool, Dict[str, Any]]:
    store = load_store()
    post = next((p for p in store["posts"] if p["id"] == post_id), None)
    if not post:
        return False, {"error": "Post not found"}

    platform = (post.get("platform") or "").lower()
    try:
        if "instagram" in platform:
            external_id = publish_to_instagram(post)
        elif "facebook" in platform:
            external_id = publish_to_facebook(post)
        elif "whatsapp" in platform:
            external_id = publish_to_whatsapp(post, store["customers"])
        else:
            raise RuntimeError(f"Unsupported platform: {post.get('platform')}")

        post["status"] = "Published"
        post["published_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        post["external_post_id"] = external_id
        post["error_message"] = None
        save_store(store)
        send_publish_notification(store, post_id, post.get("platform", ""), "Published", post.get("caption", ""))
        return True, post
    except Exception as exc:
        err_msg = str(exc)
        post["status"] = "Failed"
        post["error_message"] = err_msg
        save_store(store)
        send_publish_notification(store, post_id, post.get("platform", ""), "Failed", post.get("caption", ""), err_msg)
        return False, {"error": err_msg, "post": post}


@app.route("/api/posts/<int:post_id>/publish", methods=["POST"])
def publish_post_endpoint(post_id: int):
    ok, result = execute_publish_post(post_id)
    if ok:
        return jsonify(result)
    status_code = 404 if result.get("error") == "Post not found" else 400
    return jsonify(result), status_code


@app.route("/api/approval-queue", methods=["GET"])
def approval_queue():
    connection = None
    try:
        connection = require_mysql()
        cursor = connection.cursor(dictionary=True)
        cursor.execute(
            """SELECT id, platform, title, caption, hashtags, media_url, image_url,
                      video_script, status, created_at
               FROM posts WHERE status = 'Pending Approval' ORDER BY created_at DESC"""
        )
        return jsonify(cursor.fetchall())
    except (mysql.connector.Error, RuntimeError) as exc:
        app.logger.error("Could not load approval queue: %s", exc)
        return jsonify({"error": str(exc)}), 503
    finally:
        if connection:
            connection.close()


@app.route("/api/posts/<int:post_id>/approve-and-publish", methods=["POST"])
def approve_and_publish(post_id: int):
    data = request.get_json(silent=True) or {}
    if not isinstance(data, dict):
        return jsonify({"error": "A JSON object is required."}), 400
    connection = None
    try:
        connection = require_mysql()
        cursor = connection.cursor(dictionary=True)
        cursor.execute("SELECT * FROM posts WHERE id = %s FOR UPDATE", (post_id,))
        post = cursor.fetchone()
        if not post:
            connection.rollback()
            return jsonify({"error": "Post not found"}), 404
        if post["status"] != "Pending Approval":
            connection.rollback()
            return jsonify({"error": "Only posts pending approval can be published."}), 409

        caption = data.get("caption", post["caption"])
        video_script = data.get("video_script", post.get("video_script") or "")
        platform = data.get("platform", post["platform"])
        if not isinstance(caption, str) or not caption.strip():
            connection.rollback()
            return jsonify({"error": "Caption cannot be empty."}), 400
        if not isinstance(video_script, str):
            connection.rollback()
            return jsonify({"error": "Video script must be text."}), 400
        if platform not in ("Instagram", "Facebook", "WhatsApp"):
            connection.rollback()
            return jsonify({"error": "Platform must be Instagram, Facebook, or WhatsApp."}), 400

        cursor.execute(
            """UPDATE posts SET caption = %s, video_script = %s, platform = %s,
                      status = 'Approved', error_message = NULL WHERE id = %s""",
            (caption.strip(), video_script, platform, post_id),
        )
        connection.commit()
        post.update({
            "caption": caption.strip(),
            "video_script": video_script,
            "platform": platform,
            "media_url": post.get("image_url") or post.get("media_url") or "",
        })
    except (mysql.connector.Error, RuntimeError) as exc:
        if connection:
            connection.rollback()
        app.logger.error("Could not approve post %s: %s", post_id, exc)
        return jsonify({"error": str(exc)}), 503
    finally:
        if connection:
            connection.close()

    try:
        platform_lower = platform.lower()
        if platform_lower == "instagram":
            external_id = publish_to_instagram(post)
        elif platform_lower == "facebook":
            external_id = publish_to_facebook(post)
        else:
            external_id = publish_to_whatsapp(post, load_store().get("customers", []))
        status = "Published"
        error_message = None
    except Exception as exc:
        app.logger.error("Auto-publish failed for post %s: %s", post_id, exc)
        external_id = None
        status = "Failed"
        error_message = str(exc)

    connection = None
    try:
        connection = require_mysql()
        cursor = connection.cursor()
        cursor.execute(
            """UPDATE posts SET status = %s, published_at = %s,
                      external_post_id = %s, error_message = %s WHERE id = %s""",
            (
                status,
                datetime.now() if status == "Published" else None,
                external_id,
                error_message,
                post_id,
            ),
        )
        connection.commit()
    except (mysql.connector.Error, RuntimeError) as exc:
        app.logger.error("Could not record publish result for post %s: %s", post_id, exc)
        return jsonify({"error": "Publish was attempted, but its result could not be saved. Check the social account before retrying."}), 503
    finally:
        if connection:
            connection.close()

    notify_store = load_store()
    send_publish_notification(
        notify_store, post_id, platform, status, caption.strip(), error_message
    )
    if status == "Failed":
        return jsonify({"error": error_message, "status": status, "id": post_id}), 502
    return jsonify({
        "id": post_id, "status": status, "platform": platform,
        "external_post_id": external_id, "published_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    })


@app.route("/api/growth-stats", methods=["GET"])
def growth_stats():
    connection = None
    try:
        connection = require_mysql()
        cursor = connection.cursor(dictionary=True)
        cursor.execute(
            """SELECT COALESCE(SUM(reach), 0) AS total_reach,
                      COALESCE(SUM(views), 0) AS total_views,
                      COALESCE(SUM(inquiries), 0) AS total_inquiries,
                      COALESCE(SUM(sales_generated), 0) AS total_sales
               FROM posts"""
        )
        totals = cursor.fetchone()
        cursor.execute(
            """SELECT DATE_FORMAT(created_at, '%x-W%v') AS week,
                      COALESCE(SUM(reach), 0) AS reach,
                      COALESCE(SUM(sales_generated), 0) AS sales
               FROM posts
               WHERE created_at >= DATE_SUB(CURDATE(), INTERVAL 7 WEEK)
               GROUP BY YEARWEEK(created_at, 3), DATE_FORMAT(created_at, '%x-W%v')
               ORDER BY YEARWEEK(created_at, 3)"""
        )
        weekly = cursor.fetchall()
        cursor.execute(
            """SELECT id, title, platform, image_url, caption, reach, views,
                      inquiries, sales_generated
               FROM posts WHERE ai_generated = TRUE
               ORDER BY views DESC, reach DESC LIMIT 10"""
        )
        top_posts = cursor.fetchall()
        return jsonify({
            "totals": {key: float(value or 0) for key, value in totals.items()},
            "weekly": [
                {"week": item["week"], "reach": int(item["reach"] or 0), "sales": float(item["sales"] or 0)}
                for item in weekly
            ],
            "top_posts": [
                {**item, "sales_generated": float(item["sales_generated"] or 0)}
                for item in top_posts
            ],
        })
    except (mysql.connector.Error, RuntimeError) as exc:
        app.logger.error("Could not load growth stats: %s", exc)
        return jsonify({"error": str(exc)}), 503
    finally:
        if connection:
            connection.close()


# ---------------------------------------------------------------------------
# Social Connections, Settings & Notifications
# ---------------------------------------------------------------------------

@app.route("/api/social", methods=["GET", "POST", "PUT"])
def social_connections():
    store = load_store()
    if request.method == "GET":
        return jsonify(store["social_connections"])

    data = request.get_json(silent=True) or {}
    platform = (data.get("platform") or "").strip()
    if not platform:
        return jsonify({"error": "Platform is required"}), 400

    for item in store["social_connections"]:
        if item["platform"].lower() == platform.lower():
            item["account_name"] = data.get("account_name", item["account_name"])
            item["connected"] = bool(data.get("connected", item["connected"]))
            save_store(store)
            return jsonify(item)

    new_item = {
        "id": next_id(store["social_connections"]),
        "platform": platform,
        "account_name": data.get("account_name", ""),
        "connected": bool(data.get("connected", False)),
    }
    store["social_connections"].append(new_item)
    save_store(store)
    return jsonify(new_item)


@app.route("/api/settings", methods=["GET", "POST", "PUT"])
def app_settings():
    store = load_store()
    if request.method == "GET":
        return jsonify(store["settings"])

    data = request.get_json(silent=True) or {}
    for k, v in data.items():
        store["settings"][str(k)] = str(v)
    save_store(store)
    return jsonify(store["settings"])


@app.route("/api/notifications", methods=["GET"])
def get_notifications():
    store = load_store()
    items = list(reversed(store["notifications"]))[:25]
    unread_count = sum(1 for n in store["notifications"] if not n.get("is_read", False))
    return jsonify({"notifications": items, "unread_count": unread_count})


@app.route("/api/notifications/read", methods=["POST"])
def mark_notifications_read():
    store = load_store()
    for n in store["notifications"]:
        n["is_read"] = True
    save_store(store)
    return jsonify({"ok": True})


# ---------------------------------------------------------------------------
# Background Auto-Scheduler (APScheduler)
# ---------------------------------------------------------------------------

def process_scheduled_posts():
    """Check for Approved posts whose scheduled_at <= now and publish them."""
    try:
        store = load_store()
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        due_ids = [
            p["id"]
            for p in store["posts"]
            if p.get("status") == "Approved"
            and p.get("scheduled_at")
            and p["scheduled_at"] <= now_str
        ]
        for post_id in due_ids:
            execute_publish_post(post_id)
    except Exception as exc:
        app.logger.error("Scheduler error: %s", exc)


scheduler = BackgroundScheduler(daemon=True)
scheduler.add_job(process_scheduled_posts, "interval", seconds=60, id="auto_publish_job")
scheduler.start()
atexit.register(lambda: scheduler.shutdown(wait=False))


if __name__ == "__main__":
    port = int(os.getenv("PORT", "5000"))
    debug = os.getenv("FLASK_DEBUG", "True").lower() == "true"
    app.run(host="0.0.0.0", port=port, debug=debug, use_reloader=False)
