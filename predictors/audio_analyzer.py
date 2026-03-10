import os
import sys
import json
import torch
import librosa
import numpy as np
import pandas as pd
import gc
from typing import Optional

try:
    from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor, BitsAndBytesConfig
    from qwen_omni_utils import process_mm_info
    HAS_QWEN_OMNI = True
except ImportError:
    HAS_QWEN_OMNI = False


class AudioAnalyzerPredictor:
    """
    Uses the Qwen2.5-Omni-7B-Instruct model to analyze instrument audio and provide
    detailed information about instruments present, chorus, notes, tempo, mood, etc.
    
    This predictor takes the separated instrument audio and sends it to the 
    Qwen2.5-Omni model for comprehensive music analysis.
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-Omni-7B",
        max_new_tokens: int = 2048,
        analysis_sample_rate: int = 16000,
        max_audio_duration: int = 30,
    ):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.analysis_sample_rate = analysis_sample_rate
        self.max_audio_duration = max_audio_duration

        print(f"[AudioAnalyzerPredictor] Loading Qwen 2.5 Omni model: {model_name}")
        
        try:
            # We skip quantization for 7B model to speed up loading and improve accuracy, 
            # since it fits easily in 24GB VRAM.
            quantization_config = None
            
            if HAS_QWEN_OMNI:
                self.processor = Qwen2_5OmniProcessor.from_pretrained(model_name, trust_remote_code=True)
                self.model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
                    model_name,
                    torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                    device_map="auto" if self.device == "cuda" else None,
                    quantization_config=None,
                    trust_remote_code=True
                )
            else:
                from transformers import AutoModel, AutoProcessor
                self.processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
                self.model = AutoModel.from_pretrained(
                    model_name,
                    torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                    device_map="auto" if self.device == "cuda" else None,
                    quantization_config=quantization_config,
                    trust_remote_code=True
                )
            
            # Disable audio output generation if the method exists
            if hasattr(self.model, "disable_talker"):
                self.model.disable_talker()
                print("[AudioAnalyzerPredictor] Talker disabled (saving VRAM)")

            self.model.eval()
            print(f"[AudioAnalyzerPredictor] Model loaded successfully on {self.device}")
        except Exception as e:
            print(f"[AudioAnalyzerPredictor] Error loading model: {e}")
            import traceback
            traceback.print_exc()
            self.model = None
            self.processor = None

    def _load_audio_for_analysis(self, audio_path: str) -> Optional[np.ndarray]:
        """Load and prepare audio for the Qwen model."""
        try:
            audio, sr = librosa.load(
                audio_path, sr=self.analysis_sample_rate, mono=True
            )
            
            # Truncate to max duration to avoid memory issues
            max_samples = self.max_audio_duration * self.analysis_sample_rate
            if len(audio) > max_samples:
                audio = audio[:max_samples]
            
            return audio
        except Exception as e:
            print(f"[AudioAnalyzerPredictor] Error loading audio {audio_path}: {e}")
            return None

    def _build_analysis_prompt(self) -> str:
        """Build a simplified but expert music analysis prompt."""
        return """You are an expert musicologist and orchestral conductor.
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

    def _analyze_single_audio(self, audio_path: str) -> dict:
        """Analyze a single audio file using Qwen2.5-Omni."""
        if self.model is None or self.processor is None:
            return {"error": "Model not loaded", "audio_path": audio_path}

        audio = self._load_audio_for_analysis(audio_path)
        if audio is None:
            return {"error": "Failed to load audio", "audio_path": audio_path}

        try:
            conversation = [
                {
                    "role": "system",
                    "content": [{"type": "text", "text": self._build_analysis_prompt()}],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "audio", "audio": audio_path},
                        {
                            "type": "text",
                            "text": "Analyze this instrumental music audio and provide the detailed JSON analysis.",
                        },
                    ],
                },
            ]

            # Process with Qwen logic
            text = self.processor.apply_chat_template(
                conversation, add_generation_prompt=True, tokenize=False
            )
            
            # Extract media using qwen-omni-utils
            if HAS_QWEN_OMNI:
                audios, images, videos = process_mm_info(conversation, use_audio_in_video=False)
                inputs = self.processor(
                    text=text,
                    audio=audios,
                    images=images,
                    videos=videos,
                    return_tensors="pt",
                    padding=True,
                )
            else:
                # Fallback for AutoProcessor
                audios, images, videos = self.processor._extract_media(conversation)
                inputs = self.processor(
                    text=text,
                    audios=audios,
                    images=images,
                    videos=videos,
                    return_tensors="pt",
                    padding=True,
                )
            
            inputs = inputs.to(self.model.device)

            with torch.inference_mode():
                output_ids = self.model.generate(
                    **inputs,
                    generation_mode="text",
                    thinker_max_new_tokens=self.max_new_tokens,
                )

            # Decode only the new tokens
            input_len = inputs["input_ids"].shape[-1]
            generated_ids = output_ids[:, input_len:]
            response_text = self.processor.batch_decode(
                generated_ids, skip_special_tokens=True
            )[0].strip()

            # Try to parse as JSON
            try:
                # Clean up the response (remove markdown code blocks if present)
                clean_response = response_text
                if "```json" in clean_response:
                    clean_response = clean_response.split("```json")[-1].split("```")[0]
                elif "```" in clean_response:
                    clean_response = clean_response.split("```")[-1].split("```")[0]
                
                clean_response = clean_response.strip()
                analysis = json.loads(clean_response)
                # analysis["audio_path"] = audio_path # Don't clutter JSON if not needed, or add if wanted
                return analysis
            except json.JSONDecodeError:
                return {
                    "audio_path": audio_path,
                    "raw_response": response_text,
                    "parse_error": "Could not parse JSON from model response",
                }

        except Exception as e:
            return {
                "error": str(e),
                "audio_path": audio_path,
            }

    def __call__(self, batch: pd.DataFrame):
        """Process a batch of audio files for analysis."""
        # Use instrument_audio_path if available, otherwise fall back to audio_filepath
        if "instrument_audio_path" in batch.columns:
            audio_paths = batch["instrument_audio_path"].tolist()
        else:
            audio_paths = batch["audio_filepath"].tolist()

        analysis_results = []
        for audio_path in audio_paths:
            if not audio_path or not isinstance(audio_path, str) or audio_path.startswith("Error"):
                analysis_results.append(json.dumps({"error": "No valid audio path"}))
                continue

            print(f"  [AudioAnalyzer] Analyzing: {os.path.basename(audio_path)}")
            result = self._analyze_single_audio(audio_path)
            analysis_results.append(json.dumps(result, ensure_ascii=False))

        batch["instrument_analysis"] = analysis_results

        # Cleanup
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return batch
