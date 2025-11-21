import os
import warnings
import time
import wave
import base64
import io
from flask import Flask, request, jsonify, send_file
from PIL import Image
import ollama
from google import genai
from dotenv import load_dotenv
from piper import PiperVoice

warnings.filterwarnings("ignore")
load_dotenv()

app = Flask(__name__)

# Configuration
OLLAMA_MODEL = "llava:7b"

# Global variables
genai_client = None
piper_voice = None


def check_ollama_connection():
    try:
        ollama.list()
        print(f"Connected to Ollama successfully. Using model: {OLLAMA_MODEL}")
    except Exception as e:
        print("Warning: Cannot connect to Ollama server.")
        print("Please run 'ollama serve' or open the Ollama app.")
        print(f"Error: {e}")


def load_piper_voice():
    global piper_voice
    if piper_voice is not None:
        return piper_voice

    voice_path = os.environ.get('PIPER_VOICE_PATH')

    if voice_path and os.path.exists(voice_path):
        print(f"Loading Piper voice from: {voice_path}")
        piper_voice = PiperVoice.load(voice_path)
    else:
        possible_paths = [
            os.path.join(os.path.dirname(__file__), 'models', 'vi_VN-vivos-x_low.onnx'),
            './models/vi_VN-vivos-x_low.onnx',
            './vi_VN-vivos-x_low.onnx'
        ]

        for path in possible_paths:
            if os.path.exists(path):
                print(f"Loading Piper voice from: {path}")
                piper_voice = PiperVoice.load(path)
                break
    
    if piper_voice:
        print("Piper voice loaded successfully.")
    else:
        print("Piper voice not found. TTS will be disabled.")

    return piper_voice


def get_genai_client():
    global genai_client
    if genai_client is not None:
        return genai_client
    api_key = os.environ.get('GEMINI_API_KEY') or os.environ.get('GOOGLE_API_KEY')
    if not api_key:
        print("Warning: Missing GEMINI_API_KEY or GOOGLE_API_KEY")
        return None
    genai_client = genai.Client(api_key=api_key)
    return genai_client


def synthesize_speech(text):
    voice = load_piper_voice()
    if voice is None:
        return None

    try:
        audio_buffer = io.BytesIO()
        with wave.open(audio_buffer, "wb") as wav_file:
            voice.synthesize_wav(text, wav_file)

        audio_buffer.seek(0)
        return audio_buffer.getvalue()
    except Exception as e:
        print(f"TTS Error: {e}")
        return None


def analyse_image_with_ollama(image_bytes):
    try:
        start_time = time.time()
        
        response = ollama.chat(
            model=OLLAMA_MODEL,
            messages=[
                {
                    'role': 'user',
                    'content': 'Describe this image in detail',
                    'images': [image_bytes]
                }
            ]
        )
        
        caption = response['message']['content']
        total_time = time.time() - start_time
        
        print(f"Ollama image analysis completed in {total_time:.3f}s")
        return caption

    except Exception as e:
        print(f"Ollama analysis error: {e}")
        return "Error processing the image with Ollama."


@app.route('/caption', methods=['POST'])
def caption_image():
    try:
        if 'image' not in request.files:
            return jsonify({'error': 'No image file provided'}), 400

        file = request.files['image']
        if file.filename == '':
            return jsonify({'error': 'No image selected'}), 400

        image_bytes = file.read()
        total_start = time.time()

        cap_start = time.time()
        caption = analyse_image_with_ollama(image_bytes)
        captioning_time = time.time() - cap_start

        trans_start = time.time()
        translated = None
        try:
            client = get_genai_client()
            if client:
                response = client.models.generate_content(
                    model='gemini-2.5-flash',
                    contents=[f"Translate this text to Vietnamese. Respond with ONLY the translated sentence:\n{caption}"]
                )
                translated = getattr(response, 'text', None) or str(response)
        except Exception as translate_err:
            print(f"Translation error: {translate_err}")

        translating_time = time.time() - trans_start

        audio_start = time.time()
        audio_base64 = None
        include_audio = request.form.get('include_audio', 'true').lower() == 'true'

        if include_audio:
            text_to_speak = translated if translated else caption
            if text_to_speak:
                audio_data = synthesize_speech(text_to_speak)
                if audio_data:
                    audio_base64 = base64.b64encode(audio_data).decode('utf-8')

        audio_time = time.time() - audio_start
        total_time = time.time() - total_start

        response_data = {
            'original_caption': caption,
            'translated_caption': translated,
            'timing': {
                'captioning': round(captioning_time, 2),
                'translating': round(translating_time, 2),
                'audio': round(audio_time, 2),
                'total': round(total_time, 2)
            }
        }

        if include_audio and audio_base64:
            response_data['audio'] = {
                'data': audio_base64,
                'format': 'wav',
                'encoding': 'base64'
            }

        return jsonify(response_data)

    except Exception as e:
        print(f"/caption endpoint error: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({'status': 'healthy', 'backend': 'Ollama + Gemini + Piper'})


@app.route('/', methods=['GET'])
def home():
    return jsonify({
        'message': f'Image Captioning API using Ollama ({OLLAMA_MODEL})',
        'endpoints': ['/caption', '/health']
    })


if __name__ == '__main__':
    print("Starting Flask API with Ollama backend...")
    
    check_ollama_connection()
    load_piper_voice()

    app.run(host='0.0.0.0', port=5000, debug=False)
