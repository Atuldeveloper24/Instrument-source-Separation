import os
import sys
import torch
import librosa
import numpy as np
import soundfile as sf
import pandas as pd
from argparse import Namespace
import torch.nn as nn
import gc

# Add the Music-Source-Separation-Training-main project root to sys.path 
# so we can import its utils and model code
mss_project_root = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "Music-Source-Separation-Training-main"
)
if mss_project_root not in sys.path:
    sys.path.insert(0, mss_project_root)

from utils.settings import get_model_from_config
from utils.model_utils import load_start_checkpoint, prefer_target_instrument, _getWindowingArray
from utils.audio_utils import normalize_audio, denormalize_audio


class InstrumentSeparationPredictor:
    """
    Extracts the INSTRUMENT (non-vocal) audio from a music mix.
    
    Strategy: Uses the same BS-Roformer vocal separation model to extract vocals,
    then subtracts the vocals from the original mix to get a clean instrumental track.
    This is more reliable than using a separate instrumental model since the vocal
    model is typically better trained and we get a cleaner subtraction.
    """

    def __init__(
        self,
        model_type: str,
        config_path: str,
        weights_path: str,
        batch_size_override: int = None,
        output_sample_rate: int = 44100,
    ):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model_type = model_type
        # We always extract vocals first, then subtract to get instruments
        self.target_instrument = "vocals"
        self.output_sample_rate = output_sample_rate

        # Initialize model from Music-Source-Separation-Training-main
        self.model, self.config = get_model_from_config(model_type, config_path)

        # Load weights
        args = Namespace(
            start_check_point=weights_path,
            model_type=model_type,
            lora_checkpoint_loralib=None,
        )
        if weights_path and os.path.exists(weights_path):
            checkpoint = torch.load(weights_path, map_location="cpu", weights_only=False)
            load_start_checkpoint(args, self.model, checkpoint, type_="inference")

        self.model = self.model.to(self.device).eval()
        self.sample_rate = getattr(self.config.audio, "sample_rate", 44100)

        # Inference settings
        if batch_size_override:
            self.batch_size = batch_size_override
        else:
            self.batch_size = getattr(self.config.inference, "batch_size", 1)

        if "chunk_size" in self.config.inference:
            self.chunk_size = self.config.inference.chunk_size
        else:
            self.chunk_size = self.config.audio.chunk_size

        self.num_overlap = getattr(self.config.inference, "num_overlap", 2)
        self.fade_size = self.chunk_size // 10
        self.step = self.chunk_size // self.num_overlap
        self.border = self.chunk_size - self.step
        self.windowing_array = _getWindowingArray(self.chunk_size, self.fade_size).to(
            self.device
        )

        print(f"[InstrumentSeparationPredictor] Loaded model '{model_type}' on {self.device}")
        print(f"  Config: {config_path}")
        print(f"  Weights: {weights_path}")
        print(f"  Strategy: Extract vocals then subtract from mix -> instruments")
        print(f"  Output sample rate: {self.output_sample_rate} Hz")

    def _prepare_mix(self, audio_path):
        """Load and pad a single audio mix."""
        try:
            mix, sr = librosa.load(audio_path, sr=self.sample_rate, mono=False)
            if len(mix.shape) == 1:
                mix = np.stack([mix, mix], axis=0)

            length_init = mix.shape[-1]
            norm_params = None
            if getattr(self.config.inference, "normalize", False):
                mix, norm_params = normalize_audio(mix)

            mix_tensor = torch.tensor(mix, dtype=torch.float32)

            # Padding for generic mode
            if length_init > 2 * self.border and self.border > 0:
                mix_tensor = nn.functional.pad(
                    mix_tensor, (self.border, self.border), mode="reflect"
                )

            return {
                "mix": mix_tensor,
                "original_mix_np": mix,  # Keep original numpy for subtraction
                "norm_params": norm_params,
                "length_init": length_init,
                "sr": sr,
                "path": audio_path,
                "error": None,
            }
        except Exception as e:
            return {"error": str(e), "path": audio_path}

    def __call__(self, batch: pd.DataFrame, output_audio_dir: str):
        audio_paths = batch["audio_filepath"].tolist()

        # 1. Load and Prepare all mixes in the batch
        prepared_mixes = []
        for p in audio_paths:
            base_name = os.path.splitext(os.path.basename(p))[0]
            output_path = os.path.join(output_audio_dir, f"{base_name}_instruments.wav")
            if os.path.exists(output_path):
                prepared_mixes.append(
                    {"path": p, "already_separated_path": output_path, "error": None}
                )
            else:
                prepared_mixes.append(self._prepare_mix(p))

        # Filter out errors and already-processed files
        active_mixes = [
            m
            for m in prepared_mixes
            if m["error"] is None and "already_separated_path" not in m
        ]
        results_map = {
            m["path"]: m["already_separated_path"]
            for m in prepared_mixes
            if "already_separated_path" in m
        }

        if not active_mixes:
            if not results_map:
                batch["instrument_audio_path"] = [m["error"] for m in prepared_mixes]
                return batch
            else:
                batch["instrument_audio_path"] = batch["audio_filepath"].map(
                    lambda p: results_map.get(p, "Error during processing")
                )
                return batch

        # 2. Gather ALL chunks from ALL songs into one unified queue
        global_chunk_queue = []
        song_metadata = []

        num_instruments = len(prefer_target_instrument(self.config))

        for song_idx, m in enumerate(active_mixes):
            mix = m["mix"]
            i = 0
            while i < mix.shape[1]:
                part = mix[:, i : i + self.chunk_size]
                chunk_len = part.shape[-1]

                if chunk_len < self.chunk_size:
                    part = nn.functional.pad(part, (0, self.chunk_size - chunk_len))

                global_chunk_queue.append(part)
                song_metadata.append(
                    {"song_idx": song_idx, "start": i, "chunk_len": chunk_len}
                )
                i += self.step

            # Initialize results buffers on CPU
            req_shape = (num_instruments, 2, m["mix"].shape[1])
            m["result"] = torch.zeros(req_shape, dtype=torch.float32, device="cpu")
            m["counter"] = torch.zeros(req_shape, dtype=torch.float32, device="cpu")

        # 3. Global Batch Inference
        use_amp = getattr(self.config.training, "use_amp", True)

        total_chunks = len(global_chunk_queue)
        for i in range(0, total_chunks, self.batch_size):
            end_idx = min(i + self.batch_size, total_chunks)
            chunk_batch = torch.stack(global_chunk_queue[i:end_idx], dim=0).to(
                self.device
            )
            meta_batch = song_metadata[i:end_idx]

            with torch.amp.autocast(device_type=self.device, enabled=use_amp):
                with torch.inference_mode():
                    x_batch = self.model(chunk_batch)

                    for j, meta in enumerate(meta_batch):
                        m = active_mixes[meta["song_idx"]]
                        start = meta["start"]
                        clen = meta["chunk_len"]

                        window = self.windowing_array.clone()
                        if start == 0:
                            window[: self.fade_size] = 1
                        if start + clen >= m["mix"].shape[1]:
                            window[-self.fade_size :] = 1

                        result_chunk = x_batch[j, ..., :clen].cpu()
                        window_cpu = window[:clen].cpu()

                        m["result"][..., start : start + clen] += (
                            result_chunk * window_cpu
                        )
                        m["counter"][..., start : start + clen] += window_cpu

        # 4. Finalize: subtract vocals from mix to get instruments
        results_map = {}
        for m in active_mixes:
            # Reconstruct the vocals estimate
            estimated = (m["result"] / m["counter"]).cpu().numpy()
            np.nan_to_num(estimated, copy=False, nan=0.0)

            # Remove padding
            if m["length_init"] > 2 * self.border and self.border > 0:
                estimated = estimated[..., self.border : -self.border]

            # Get vocals
            instr_list = prefer_target_instrument(self.config)
            target_idx = 0
            if self.target_instrument in instr_list:
                target_idx = instr_list.index(self.target_instrument)

            vocals = estimated[target_idx]
            if m["norm_params"] is not None:
                vocals = denormalize_audio(vocals, m["norm_params"])

            # INSTRUMENT EXTRACTION: subtract vocals from the original mix
            original_mix = m["original_mix_np"]
            
            # Ensure shapes match (trim to shortest)
            min_len = min(original_mix.shape[-1], vocals.shape[-1])
            original_mix = original_mix[..., :min_len]
            vocals = vocals[..., :min_len]
            
            instruments = original_mix - vocals

            # Save at the desired output sample rate (keep stereo for better instrument quality)
            target_sr = self.output_sample_rate
            
            # Resample if needed
            if m["sr"] != target_sr:
                # Resample each channel
                instruments_resampled = []
                for ch in range(instruments.shape[0]):
                    instruments_resampled.append(
                        librosa.resample(instruments[ch], orig_sr=m["sr"], target_sr=target_sr)
                    )
                instruments = np.stack(instruments_resampled, axis=0)

            # Save
            os.makedirs(output_audio_dir, exist_ok=True)
            base_name = os.path.splitext(os.path.basename(m["path"]))[0]
            output_path = os.path.join(output_audio_dir, f"{base_name}_instruments.wav")
            
            # Save as stereo WAV (transpose for soundfile: expects (samples, channels))
            if instruments.ndim == 2 and instruments.shape[0] == 2:
                sf.write(output_path, instruments.T, target_sr, subtype="PCM_16")
            else:
                sf.write(output_path, instruments.flatten(), target_sr, subtype="PCM_16")
            
            results_map[m["path"]] = output_path
            print(f"  [InstrumentSeparator] Saved: {output_path}")

            # Clean up
            del m["result"]
            del m["counter"]
            del m["mix"]
            del m["original_mix_np"]

        # Final Cleanup
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Map results back to the batch dataframe
        batch["instrument_audio_path"] = batch["audio_filepath"].map(
            lambda p: results_map.get(p, "Error during processing")
        )
        return batch
