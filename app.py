import os
import json
import base64
from flask import Flask, render_template, request, jsonify
from google import genai
from google.genai import types

app = Flask(__name__, static_folder="static", template_folder="templates")

# Initialize Gemini Client
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None

@app.route("/")
def index():
    return render_template("index.html")

# 1. OCR Multimodal Extraction Route
@app.route("/api/ocr", methods=["POST"])
def ocr_endpoint():
    if not client:
        # Fallback Mock if GEMINI_API_KEY is not set
        return jsonify({
            "name": "Aarav Sharma",
            "dob": "1995-08-14",
            "gender": "Male",
            "idNumber": "5482 9102 3819",
            "address": "Flat 402, Green Valley Apartments, Andheri West, Mumbai, Maharashtra 400053",
            "phone": "+91 98765 43210",
            "email": "aarav.sharma@example.com"
        })

    data = request.get_json() or {}
    image_data_uri = data.get("image", "")

    try:
        # Extract base64 payload
        if "," in image_data_uri:
            header, base64_str = image_data_uri.split(",", 1)
            mime_type = header.split(";")[0].split(":")[1]
        else:
            base64_str = image_data_uri
            mime_type = "image/jpeg"

        image_bytes = base64.b64decode(base64_str)

        prompt = """
        Perform structured OCR on this identity document (Aadhaar / PAN / Passport).
        Extract and return ONLY a valid JSON object matching this schema:
        {
          "name": "Full Name",
          "dob": "YYYY-MM-DD",
          "gender": "Male" or "Female" or "Other",
          "idNumber": "Document ID number",
          "address": "Permanent address if present",
          "phone": "Phone number if present",
          "email": "Email address if present"
        }
        """

        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[
                prompt,
                types.Part.from_bytes(data=image_bytes, mime_type=mime_type)
            ],
            config=types.GenerateContentConfig(
                response_mime_type="application/json"
            )
        )

        extracted_json = json.loads(response.text)
        return jsonify(extracted_json)

    except Exception as e:
        return jsonify({"error": str(e)}), 500

# 2. AI Assistant Chat Route
@app.route("/api/chat", methods=["POST"])
def chat_endpoint():
    data = request.get_json() or {}
    user_prompt = data.get("prompt", "")

    if not client:
        return jsonify({
            "reply": f"Here is practical advice for: '{user_prompt}'. Make sure all names match your official Aadhaar marksheet."
        })

    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=f"You are FormEase AI, a helpful application form tutor. Answer the user's question clearly and concisely: {user_prompt}"
        )
        return jsonify({"reply": response.text})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)