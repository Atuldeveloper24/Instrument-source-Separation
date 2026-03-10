"""
Fast End-to-end test with simplified prompt.
"""
import torch
import json
import os
import librosa
import soundfile as sf
from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor
from qwen_omni_utils import process_mm_info

MODEL_NAME = "Qwen/Qwen2.5-Omni-7B"
# Use the local file that exists
AUDIO_FILE = "../Music-Source-Separation-Training-main/indic-canary/audio-hi.wav"

if not os.path.exists(AUDIO_FILE):
    print(f"Error: Audio file not found at {AUDIO_FILE}")
    exit(1)

# Step 1: Create a short 10s version for speed
print("[0/4] Preparing 10s audio...")
audio, sr = librosa.load(AUDIO_FILE, sr=16000, duration=10)
sf.write("temp_short.wav", audio, sr)
SHORT_AUDIO = "temp_short.wav"

# Step 2: Load processor
print(f"[1/4] Loading processor from {MODEL_NAME}...")
processor = Qwen2_5OmniProcessor.from_pretrained(MODEL_NAME, trust_remote_code=True)

# Step 3: Load model
print(f"[2/4] Loading model on GPU...")
model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float16,
    device_map="auto",
    trust_remote_code=True
)
model.disable_talker()
model.eval()
print(f"Model loaded on: {model.device}")

# Step 4: Run inference
print(f"[3/4] Running inference on: {SHORT_AUDIO}...")

SYSTEM_PROMPT = """You are an expert musicologist and orchestral conductor.
Analyze the audio and return structured musical insights in JSON format.

Extract the following:
1. Metadata: BPM, Time Signature, Key, Duration, Dynamic Range.
2. Instruments: List all detected instruments, Primary instrument, Supporting instruments.
3. Rhythm: Beat structure, Groove type, Syncopation.
4. Melody: Scale used, Dominant notes.
5. Structure: Sections (Intro, Verse, Chorus, etc.), Chorus timestamp.
6. Style & Genre: Genre, Mood, Cultural influence.
7. Production: Reverb level, Mixing clarity (Low/Med/High).
8. Emotional Analysis: Emotional arc, psychological impact.

Return the output strictly in this JSON format:
{
  "metadata": {
    "bpm": "estimated bpm",
    "time_signature": "e.g. 4/4",
    "key": "e.g. G Major",
    "duration": "seconds",
    "dynamic_range": "e.g. Wide/Compressed"
  },
  "instruments": {
    "detected_list": [],
    "primary": "instrument name",
    "supporting": [],
    "classification": "acoustic/electronic"
  },
  "rhythm": {
    "beat_structure": "",
    "groove_type": "",
    "syncopation": "yes/no"
  },
  "melody": {
    "scale": "",
    "dominant_notes": []
  },
  "structure": {
    "sections": "",
    "chorus_timestamp": ""
  },
  "style": {
    "genre": "",
    "sub_genre": "",
    "mood": ""
  },
  "production": {
    "reverb_level": "",
    "mixing_clarity": ""
  },
  "emotional_analysis": {
    "emotional_arc": "",
    "impact": ""
  },
  "musical_complexity_index": 0,
  "confidence_score": 0
}

Provide ONLY the JSON response, no additional text."""

conversation = [
    {
        "role": "system",
        "content": [{"type": "text", "text": SYSTEM_PROMPT}],
    },
    {
        "role": "user",
        "content": [
            {"type": "audio", "audio": SHORT_AUDIO},
            {"type": "text", "text": "Analyze this audio."},
        ],
    },
]

text = processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
audios, images, videos = process_mm_info(conversation, False)

inputs = processor(
    text=text,
    audio=audios,
    images=images,
    videos=videos,
    return_tensors="pt",
    padding=True,
)
inputs = inputs.to(model.device)

with torch.inference_mode():
    output_ids = model.generate(
        **inputs,
        generation_mode="text",
        thinker_max_new_tokens=512,
    )

input_len = inputs["input_ids"].shape[-1]
generated_ids = output_ids[:, input_len:]
response = processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()

print(f"\n[4/4] === MODEL RESPONSE ===\n{response}\n=== END ===\n")
