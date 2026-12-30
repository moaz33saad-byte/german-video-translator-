from flask import Flask, request, jsonify
from flask_cors import CORS
from faster_whisper import WhisperModel
from deep_translator import GoogleTranslator
import yt_dlp
import os
import tempfile

app = Flask(__name__)
CORS(app)

model = WhisperModel("base", device="cpu", compute_type="int8")
translator = GoogleTranslator(source="de", target="ar")

@app.route("/")
def home():
    return "German Translator Engine is running!"

@app.route("/translate", methods=["POST"])
def translate_video():
    data = request.get_json()
    url = data.get("url", "")

    if not url:
        return jsonify({"error": "Video URL is required"}), 400

    try:
        with tempfile.TemporaryDirectory() as folder:
            output = os.path.join(folder, "audio.%(ext)s")

            options = {
                "format": "bestaudio/best",
                "outtmpl": output,
                "quiet": True,
                "noplaylist": True
            }

            with yt_dlp.YoutubeDL(options) as ydl:
                ydl.download([url])

            audio_file = next(
                os.path.join(folder, f)
                for f in os.listdir(folder)
            )

            segments, info = model.transcribe(
                audio_file,
                language="de",
                word_timestamps=True
            )

            results = []

            for segment in segments:
                german = segment.text.strip()
                try:
                    arabic = translator.translate(german)
                except Exception:
                    arabic = "تعذرت الترجمة"

                words = []
                if segment.words:
                    for word in segment.words:
                        words.append({
                            "text": word.word,
                            "start": word.start,
                            "end": word.end
                        })

                results.append({
                    "start": segment.start,
                    "end": segment.end,
                    "german": german,
                    "arabic": arabic,
                    "words": words
                })

            return jsonify({
                "language": info.language,
                "segments": results
            })

    except Exception as error:
        return jsonify({"error": str(error)}), 500

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
