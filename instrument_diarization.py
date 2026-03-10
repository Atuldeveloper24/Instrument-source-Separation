#!/usr/bin/env python3
"""
Instrument Diarization: Identify WHEN each instrument is playing in separated audio.

Two approaches implemented:
  Approach 1: Frequency-Band Energy Detection
    - Splits audio into frequency bands mapped to instrument types
    - Computes RMS energy per band over time
    - Thresholds to find active segments with timestamps
    
  Approach 2: Onset Detection + Chromagram (Spectral Flux)
    - Uses spectral flux for onset detection across bands
    - Uses chromagram (DFT-based) for pitch activity tracking
    - Provides more granular musical detail

Dependencies: numpy, scipy, soundfile, matplotlib (NO librosa/numba needed)
"""

import os
import sys
import json
import argparse
import numpy as np
import soundfile as sf
from scipy import signal as scipy_signal
from scipy.ndimage import uniform_filter1d
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
import warnings
warnings.filterwarnings('ignore')

try:
    import torch
    import demucs
    from demucs.pretrained import get_model
    from demucs.apply import apply_model
    HAS_DEMUCS = True
except ImportError:
    HAS_DEMUCS = False


# ============================================================================
# PURE NUMPY/SCIPY AUDIO UTILITIES (no librosa needed)
# ============================================================================
def load_audio_mono(path, target_sr=None):
    """Load audio file and convert to mono float32."""
    y, sr = sf.read(path, dtype='float32')
    if y.ndim > 1:
        y = np.mean(y, axis=1)
    
    # Resample if needed
    if target_sr is not None and sr != target_sr:
        num_samples = int(len(y) * target_sr / sr)
        y = scipy_signal.resample(y, num_samples)
        sr = target_sr
    
    return y, sr


def compute_rms(y, frame_length=2048, hop_length=1024):
    """Compute RMS energy per frame."""
    # Pad signal
    pad_length = frame_length // 2
    y_padded = np.pad(y, (pad_length, pad_length), mode='reflect')
    
    n_frames = 1 + (len(y_padded) - frame_length) // hop_length
    rms = np.zeros(n_frames)
    
    for i in range(n_frames):
        start = i * hop_length
        frame = y_padded[start:start + frame_length]
        rms[i] = np.sqrt(np.mean(frame ** 2))
    
    return rms


def amplitude_to_db(S, ref=None, amin=1e-10):
    """Convert amplitude to decibels."""
    if ref is None:
        ref = np.max(S)
    ref = max(ref, amin)
    return 20.0 * np.log10(np.maximum(S, amin) / ref)


def frames_to_time(frames, sr, hop_length):
    """Convert frame indices to time in seconds."""
    return np.asarray(frames) * hop_length / sr


def compute_stft(y, n_fft=2048, hop_length=512, window='hann'):
    """Compute Short-Time Fourier Transform magnitude."""
    win = scipy_signal.get_window(window, n_fft)
    
    # Pad the signal
    pad_length = n_fft // 2
    y_padded = np.pad(y, (pad_length, pad_length), mode='reflect')
    
    n_frames = 1 + (len(y_padded) - n_fft) // hop_length
    stft_mag = np.zeros((n_fft // 2 + 1, n_frames))
    
    for i in range(n_frames):
        start = i * hop_length
        frame = y_padded[start:start + n_fft] * win
        spectrum = np.fft.rfft(frame)
        stft_mag[:, i] = np.abs(spectrum)
    
    return stft_mag


def compute_mel_spectrogram(y, sr, n_fft=2048, hop_length=512, n_mels=128):
    """Compute mel spectrogram using scipy/numpy."""
    # Get STFT magnitude
    S = compute_stft(y, n_fft=n_fft, hop_length=hop_length)
    
    # Create mel filterbank
    fmin = 0
    fmax = sr / 2
    mel_fmin = 2595.0 * np.log10(1.0 + fmin / 700.0)
    mel_fmax = 2595.0 * np.log10(1.0 + fmax / 700.0)
    mel_points = np.linspace(mel_fmin, mel_fmax, n_mels + 2)
    hz_points = 700.0 * (10.0 ** (mel_points / 2595.0) - 1.0)
    
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    mel_fb = np.zeros((n_mels, len(freqs)))
    
    for i in range(n_mels):
        lower = hz_points[i]
        center = hz_points[i + 1]
        upper = hz_points[i + 2]
        
        for j, f in enumerate(freqs):
            if lower <= f <= center and center > lower:
                mel_fb[i, j] = (f - lower) / (center - lower)
            elif center < f <= upper and upper > center:
                mel_fb[i, j] = (upper - f) / (upper - center)
    
    # Apply filterbank
    mel_spec = mel_fb @ (S ** 2)
    
    return mel_spec, freqs


def compute_chromagram(y, sr, n_fft=4096, hop_length=512):
    """Compute chromagram (12 pitch classes) from STFT."""
    S = compute_stft(y, n_fft=n_fft, hop_length=hop_length)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    
    # Map each frequency bin to a chroma (pitch class)
    n_chroma = 12
    chroma = np.zeros((n_chroma, S.shape[1]))
    
    for j, f in enumerate(freqs):
        if f < 20:  # Skip very low frequencies
            continue
        # MIDI note number
        midi = 69 + 12 * np.log2(f / 440.0 + 1e-10)
        pitch_class = int(round(midi)) % 12
        chroma[pitch_class, :] += S[j, :] ** 2
    
    # Normalize each frame
    norm = np.max(chroma, axis=0, keepdims=True) + 1e-10
    chroma = chroma / norm
    
    return chroma


def compute_spectral_centroid(S, freqs):
    """Compute spectral centroid from STFT magnitude."""
    S_power = S ** 2
    centroid = np.sum(freqs[:, None] * S_power, axis=0) / (np.sum(S_power, axis=0) + 1e-10)
    return centroid


def compute_spectral_rolloff(S, freqs, percent=0.85):
    """Compute spectral rolloff frequency."""
    S_power = S ** 2
    total_energy = np.cumsum(S_power, axis=0)
    threshold = percent * total_energy[-1, :]
    
    rolloff = np.zeros(S.shape[1])
    for i in range(S.shape[1]):
        idx = np.searchsorted(total_energy[:, i], threshold[i])
        if idx < len(freqs):
            rolloff[i] = freqs[idx]
    return rolloff


def detect_onsets_spectral_flux(S, sr, hop_length, threshold_factor=1.5):
    """Detect onsets using spectral flux (difference between consecutive frames)."""
    # Spectral flux: sum of positive differences 
    diff = np.diff(S, axis=1)
    diff = np.maximum(diff, 0)  # only positive changes (new energy)
    flux = np.sum(diff, axis=0)
    
    # Normalize
    if np.max(flux) > 0:
        flux = flux / np.max(flux)
    
    # Adaptive threshold
    mean_flux = uniform_filter1d(flux, size=max(1, int(sr / hop_length)))  # 1 second window
    threshold = mean_flux * threshold_factor + np.median(flux) * 0.5
    
    # Find peaks above threshold
    peaks, properties = scipy_signal.find_peaks(
        flux, height=threshold, distance=int(0.05 * sr / hop_length)  # min 50ms between onsets
    )
    
    onset_times = peaks * hop_length / sr
    
    return onset_times, flux


# ============================================================================
# CONFIGURATION: Frequency bands mapped to instrument families
# ============================================================================
INSTRUMENT_BANDS = {
    "Sub Bass (Bass Guitar/Synth Bass)": {
        "freq_range": (20, 120),
        "color": "#FF6B6B",
        "short_name": "Bass"
    },
    "Kick Drum / Low Percussion": {
        "freq_range": (60, 250),
        "color": "#FFA07A",
        "short_name": "Kick/Low Perc"
    },
    "Guitar / Piano (Low-Mid)": {
        "freq_range": (250, 1000),
        "color": "#4ECDC4",
        "short_name": "Guitar/Piano"
    },
    "Snare / Claps / Mid Percussion": {
        "freq_range": (1000, 4000),
        "color": "#45B7D1",
        "short_name": "Snare/Claps"
    },
    "Flute / Violin / High Melody": {
        "freq_range": (2000, 8000),
        "color": "#96CEB4",
        "short_name": "Flute/Violin"
    },
    "Hi-Hat / Cymbals / High Percussion": {
        "freq_range": (8000, 16000),
        "color": "#DDA0DD",
        "short_name": "Hi-Hat/Cymbals"
    },
}


# ============================================================================
# APPROACH 1: Frequency-Band Energy Detection
# ============================================================================
class FrequencyBandAnalyzer:
    """
    Splits audio into frequency bands and computes energy envelopes.
    Each band roughly corresponds to an instrument family.
    """
    
    def __init__(self, sr=44100, hop_length=1024, frame_length=2048,
                 threshold_db=-35, min_segment_duration=0.3):
        self.sr = sr
        self.hop_length = hop_length
        self.frame_length = frame_length
        self.threshold_db = threshold_db
        self.min_segment_duration = min_segment_duration
    
    def bandpass_filter(self, y, low_freq, high_freq):
        """Apply a bandpass filter to isolate a frequency range."""
        nyquist = self.sr / 2.0
        low = max(low_freq / nyquist, 0.001)
        high = min(high_freq / nyquist, 0.999)
        
        if low >= high:
            return np.zeros_like(y)
        
        try:
            b, a = scipy_signal.butter(4, [low, high], btype='band')
            return scipy_signal.filtfilt(b, a, y)
        except Exception:
            return np.zeros_like(y)
    
    def find_active_segments(self, rms_db, times):
        """Find contiguous regions where energy exceeds threshold."""
        is_active = rms_db > self.threshold_db
        
        # Apply minimum segment duration filter (morphological closing)
        min_frames = int(self.min_segment_duration * self.sr / self.hop_length)
        if min_frames > 1:
            kernel = np.ones(min_frames)
            is_active_smooth = np.convolve(is_active.astype(float), kernel, mode='same')
            is_active = is_active_smooth > (min_frames * 0.3)
        
        segments = []
        in_segment = False
        start_time = 0
        
        for i, active in enumerate(is_active):
            if active and not in_segment:
                start_time = times[i]
                in_segment = True
            elif not active and in_segment:
                end_time = times[i]
                if end_time - start_time >= self.min_segment_duration:
                    segments.append({
                        "start": round(float(start_time), 2),
                        "end": round(float(end_time), 2),
                        "duration": round(float(end_time - start_time), 2)
                    })
                in_segment = False
        
        if in_segment:
            end_time = times[-1]
            if end_time - start_time >= self.min_segment_duration:
                segments.append({
                    "start": round(float(start_time), 2),
                    "end": round(float(end_time), 2),
                    "duration": round(float(end_time - start_time), 2)
                })
        
        return segments, is_active
    
    def analyze(self, audio_path):
        """Run full frequency-band analysis on an audio file."""
        print(f"\n{'='*70}")
        print(f"APPROACH 1: Frequency-Band Energy Detection")
        print(f"{'='*70}")
        print(f"Loading: {os.path.basename(audio_path)}")
        
        y, sr = load_audio_mono(audio_path, target_sr=self.sr)
        duration = len(y) / sr
        print(f"Duration: {duration:.1f}s | Sample Rate: {sr} Hz")
        
        # Time axis
        n_frames = 1 + len(y) // self.hop_length
        times = frames_to_time(np.arange(n_frames), sr, self.hop_length)
        
        results = {}
        
        for band_name, band_info in INSTRUMENT_BANDS.items():
            low, high = band_info["freq_range"]
            short = band_info["short_name"]
            
            # Filter to frequency band
            y_band = self.bandpass_filter(y, low, high)
            
            # Compute energy
            rms = compute_rms(y_band, self.frame_length, self.hop_length)
            
            # Ensure matching length
            min_len = min(len(rms), len(times))
            rms = rms[:min_len]
            band_times = times[:min_len]
            
            # Convert to dB
            rms_db = amplitude_to_db(rms)
            
            # Find active segments
            segments, is_active = self.find_active_segments(rms_db, band_times)
            
            active_pct = np.sum(is_active) / len(is_active) * 100 if len(is_active) > 0 else 0
            
            results[short] = {
                "band_name": band_name,
                "freq_range_hz": [low, high],
                "color": band_info["color"],
                "times": band_times,
                "rms": rms,
                "rms_db": rms_db,
                "is_active": is_active,
                "segments": segments,
                "active_percentage": round(active_pct, 1),
                "num_segments": len(segments)
            }
            
            print(f"  {short:20s} | {low:5d}-{high:5d} Hz | "
                  f"Active: {active_pct:5.1f}% | Segments: {len(segments)}")
        
        return results, duration


# ============================================================================
# APPROACH 2: Onset Detection + Chromagram Analysis
# ============================================================================
class OnsetChromaAnalyzer:
    """
    Uses onset detection (spectral flux) and chromagram analysis for 
    more granular musical information about instrument activity.
    """
    
    def __init__(self, sr=44100, hop_length=512, n_fft=2048):
        self.sr = sr
        self.hop_length = hop_length
        self.n_fft = n_fft
    
    def compute_onset_by_band(self, y):
        """Compute onset detection per frequency band using spectral flux."""
        # Full STFT
        S = compute_stft(y, n_fft=self.n_fft, hop_length=self.hop_length)
        freqs = np.fft.rfftfreq(self.n_fft, 1.0 / self.sr)
        
        n_bins = S.shape[0]
        n_frames = S.shape[1]
        times = frames_to_time(np.arange(n_frames), self.sr, self.hop_length)
        
        # Define frequency band ranges for different instrument families
        band_groups = {
            "Low (Bass/Kick)": (20, 200),
            "Low-Mid (Guitar/Piano)": (200, 1000),
            "Mid (Snare/Claps)": (1000, 4000),
            "High-Mid (Flute/Strings)": (4000, 8000),
            "High (Hi-Hat/Cymbals)": (8000, 16000),
        }
        
        results = {}
        
        for name, (f_low, f_high) in band_groups.items():
            # Get bin indices for this frequency range
            bin_mask = (freqs >= f_low) & (freqs <= f_high)
            S_band = S[bin_mask, :]
            
            if S_band.shape[0] == 0:
                continue
            
            # Mean energy across band
            mean_energy = np.mean(S_band, axis=0)
            mean_energy_db = amplitude_to_db(mean_energy)
            
            # Onset detection via spectral flux on this band
            onset_times, flux = detect_onsets_spectral_flux(
                S_band, self.sr, self.hop_length, threshold_factor=1.3
            )
            
            onset_density = len(onset_times) / (times[-1] + 1e-8)
            
            results[name] = {
                "times": times,
                "energy": mean_energy,
                "energy_db": mean_energy_db,
                "onset_flux": flux,
                "onset_times": onset_times.tolist(),
                "num_onsets": len(onset_times),
                "onset_density": onset_density,
                "freq_range": (f_low, f_high)
            }
        
        return results, S, freqs
    
    def analyze(self, audio_path):
        """Run full onset + chroma analysis."""
        print(f"\n{'='*70}")
        print(f"APPROACH 2: Onset Detection + Chromagram Analysis")
        print(f"{'='*70}")
        print(f"Loading: {os.path.basename(audio_path)}")
        
        y, sr = load_audio_mono(audio_path, target_sr=self.sr)
        duration = len(y) / sr
        print(f"Duration: {duration:.1f}s | Sample Rate: {sr} Hz")
        
        # 1. Onset detection per frequency band
        print("Computing onset detection per band...")
        onset_results, S, freqs = self.compute_onset_by_band(y)
        
        for name, data in onset_results.items():
            print(f"  {name:30s} | Onsets: {data['num_onsets']:4d} | "
                  f"Density: {data['onset_density']:.2f}/sec")
        
        # 2. Chromagram
        print("Computing chromagram...")
        chroma = compute_chromagram(y, sr, n_fft=4096, hop_length=self.hop_length)
        chroma_times = frames_to_time(np.arange(chroma.shape[1]), sr, self.hop_length)
        
        # 3. Spectral features
        print("Computing spectral features...")
        centroid = compute_spectral_centroid(S, freqs)
        rolloff = compute_spectral_rolloff(S, freqs)
        spec_times = frames_to_time(np.arange(S.shape[1]), sr, self.hop_length)
        
        spectral = {
            "times": spec_times,
            "centroid": centroid,
            "rolloff": rolloff
        }
        
        return {
            "onset_bands": onset_results,
            "chroma": chroma,
            "chroma_times": chroma_times,
            "spectral": spectral,
            "duration": duration
        }


# ============================================================================
# APPROACH 3: Demucs-based True Instrument Separation
# ============================================================================
class DemucsAnalyzer:
    """
    Uses htdemucs_6s to separate audio into 6 individual instrument stems.
    Then identifies activity thresholds for each isolated stem.
    """
    def __init__(self, device="cuda" if torch.cuda.is_available() else "cpu"):
        self.device = device
        self.model = None
        if HAS_DEMUCS:
            print(f"Initializing Demucs htdemucs_6s on {device}...")
            self.model = get_model("htdemucs_6s")
            self.model.to(device)
            self.model.eval()
        else:
            print("Demucs not found. Please install with: pip install demucs")

    def separate(self, audio_path):
        """Separate audio into 6 stems using soundfile for loading (avoids ffmpeg issues)."""
        # Load audio using soundfile (more robust than torchaudio in this env)
        y, sr = sf.read(audio_path, dtype='float32')
        if y.ndim == 1:
            # Mono to stereo
            y = np.stack([y, y], axis=1)
        
        # Convert to torch tensor [batch, channels, length]
        wav = torch.from_numpy(y.T).to(self.device).unsqueeze(0)
        
        # Apply model with very aggressive memory saving
        print(f"Applying htdemucs_6s separation (aggressive memory saving mode)...")
        try:
            with torch.no_grad():
                # shifts=1 and split=True are the safest for minimal VRAM
                sources = apply_model(self.model, wav, device=self.device, 
                                     split=True, shifts=1)[0]
        except torch.OutOfMemoryError:
            print("❌ GPU Out of Memory! Falling back to CPU for separation (this will be slow)...")
            # Move model and data to CPU
            self.model.cpu()
            wav_cpu = wav.cpu()
            with torch.no_grad():
                sources = apply_model(self.model, wav_cpu, device="cpu", split=True)[0]
            # Move model back to GPU for next time (optional)
            self.model.to(self.device)
        
        # Free GPU memory immediately
        if self.device == "cuda":
            torch.cuda.empty_cache()
        
        # Sources shape: [6, 2, length]
        # Order: drums, bass, other, vocals, guitar, piano
        stems = {
            "Drums": sources[0].cpu().numpy(),
            "Bass": sources[1].cpu().numpy(),
            "Other": sources[2].cpu().numpy(),
            "Vocals": sources[3].cpu().numpy(),
            "Guitar": sources[4].cpu().numpy(),
            "Piano": sources[5].cpu().numpy()
        }
        return stems, sr

    def analyze(self, audio_path, threshold_db=-40):
        """Analyze activity per stem."""
        if self.model is None:
            return None, 0
            
        stems, sr = self.separate(audio_path)
        duration = stems["Drums"].shape[1] / sr
        
        # Frame settings for energy calculation
        hop_length = 1024
        frame_length = 2048
        
        results = {}
        
        # We process all EXCEPT vocals for instrument diarization
        for name, data in stems.items():
            if name == "Vocals": continue
            
            # Convert to mono
            y_mono = np.mean(data, axis=0)
            
            # Compute RMS energy
            rms = compute_rms(y_mono, frame_length, hop_length)
            times = frames_to_time(np.arange(len(rms)), sr, hop_length)
            
            # Convert to dB
            rms_db = amplitude_to_db(rms)
            
            # Find active segments (reuse same logic from FrequencyBandAnalyzer)
            analyzer = FrequencyBandAnalyzer(sr=sr, threshold_db=threshold_db)
            segments, is_active = analyzer.find_active_segments(rms_db, times)
            
            active_pct = np.sum(is_active) / len(is_active) * 100 if len(is_active) > 0 else 0
            
            # Color mapping
            colors = {
                "Drums": "#FFA07A", "Bass": "#FF6B6B", "Guitar": "#4ECDC4", 
                "Piano": "#45B7D1", "Other": "#DDA0DD"
            }
            
            # Frequency range info for JSON consistency
            freq_ranges = {
                "Drums": [20, 16000], "Bass": [20, 500], "Guitar": [80, 5000],
                "Piano": [27, 4200], "Other": [20, 20000]
            }
            
            results[name] = {
                "band_name": name,
                "freq_range_hz": freq_ranges.get(name, [0, 0]),
                "color": colors.get(name, "#FFFFFF"),
                "times": times,
                "rms": rms,
                "rms_db": rms_db,
                "is_active": is_active,
                "segments": segments,
                "active_percentage": round(active_pct, 1),
                "num_segments": len(segments)
            }
            
            print(f"  {name:10s} | Active: {active_pct:5.1f}% | Segments: {len(segments)}")
            
        return results, duration


# ============================================================================
# VISUALIZATION
# ============================================================================
class DiarizationVisualizer:
    """Generate beautiful heatmap and timeline visualizations."""
    
    @staticmethod
    def plot_approach1_heatmap(band_results, duration, output_path, song_name=""):
        """Generate heatmap for Approach 1 (Frequency-Band Energy)."""
        instruments = list(band_results.keys())
        n_instruments = len(instruments)
        
        fig = plt.figure(figsize=(24, 14))
        fig.patch.set_facecolor('#1a1a2e')
        
        gs = gridspec.GridSpec(n_instruments + 2, 1,
                               height_ratios=[1] * n_instruments + [0.3, 2],
                               hspace=0.15)
        
        title = f"Instrument Activity Heatmap — Approach 1: Frequency Band Energy"
        if song_name:
            title += f"\n{song_name}"
        fig.suptitle(title, fontsize=16, fontweight='bold', color='white', y=0.98)
        
        # --- Individual instrument activity strips ---
        for idx, (inst_name, data) in enumerate(band_results.items()):
            ax = fig.add_subplot(gs[idx])
            ax.set_facecolor('#16213e')
            
            times = data["times"]
            rms_db = data["rms_db"]
            color = data["color"]
            
            # Normalize energy for display
            rms_norm = (rms_db - rms_db.min()) / (rms_db.max() - rms_db.min() + 1e-8)
            
            ax.fill_between(times, 0, rms_norm, alpha=0.6, color=color)
            ax.plot(times, rms_norm, color=color, linewidth=0.5, alpha=0.8)
            
            # Highlight active regions
            for seg in data["segments"]:
                ax.axvspan(seg["start"], seg["end"], alpha=0.15, color=color)
            
            ax.set_xlim(0, duration)
            ax.set_ylim(0, 1.1)
            ax.set_ylabel(inst_name, fontsize=8, color='white', rotation=0,
                         labelpad=100, ha='right', va='center')
            ax.tick_params(colors='white', labelsize=7)
            ax.set_yticks([])
            
            if idx < n_instruments - 1:
                ax.set_xticks([])
            
            pct = data["active_percentage"]
            ax.text(duration * 0.99, 0.8, f"{pct:.0f}% active",
                   fontsize=7, color='white', alpha=0.7, ha='right')
        
        # --- Combined heatmap ---
        ax_heat = fig.add_subplot(gs[-1])
        ax_heat.set_facecolor('#16213e')
        
        max_len = max(len(d["rms_db"]) for d in band_results.values())
        heatmap_matrix = np.zeros((n_instruments, max_len))
        
        for idx, (inst_name, data) in enumerate(band_results.items()):
            rms_db = data["rms_db"]
            rms_norm = (rms_db - rms_db.min()) / (rms_db.max() - rms_db.min() + 1e-8)
            heatmap_matrix[idx, :len(rms_norm)] = rms_norm
        
        colors_list = ['#16213e', '#0f3460', '#e94560', '#ff6b6b', '#ffd93d']
        cmap = LinearSegmentedColormap.from_list('instrument', colors_list, N=256)
        
        ref_times = band_results[instruments[0]]["times"]
        im = ax_heat.imshow(
            heatmap_matrix, aspect='auto', cmap=cmap,
            extent=[0, ref_times[-1], -0.5, n_instruments - 0.5],
            origin='lower', interpolation='bilinear'
        )
        
        ax_heat.set_yticks(range(n_instruments))
        ax_heat.set_yticklabels(instruments, fontsize=9, color='white')
        ax_heat.set_xlabel("Time (seconds)", fontsize=11, color='white')
        ax_heat.set_title("Combined Heatmap", fontsize=12, color='white', pad=10)
        ax_heat.tick_params(colors='white')
        
        for t in range(0, int(duration), 30):
            ax_heat.axvline(x=t, color='white', alpha=0.1, linewidth=0.5)
        
        cbar = plt.colorbar(im, ax=ax_heat, orientation='horizontal',
                           fraction=0.05, pad=0.15)
        cbar.set_label('Relative Energy', color='white', fontsize=9)
        cbar.ax.tick_params(colors='white')
        
        plt.savefig(output_path, dpi=150, bbox_inches='tight',
                   facecolor=fig.get_facecolor())
        plt.close()
        print(f"\n✅ Approach 1 heatmap saved: {output_path}")
    
    @staticmethod
    def plot_approach2_visualization(onset_results, chroma, chroma_times,
                                      spectral, duration, output_path, song_name=""):
        """Generate visualization for Approach 2 (Onset + Chroma)."""
        fig = plt.figure(figsize=(24, 18))
        fig.patch.set_facecolor('#1a1a2e')
        
        gs = gridspec.GridSpec(4, 1, height_ratios=[2, 3, 2, 1.5], hspace=0.3)
        
        title = f"Instrument Activity — Approach 2: Onset Detection + Chromagram"
        if song_name:
            title += f"\n{song_name}"
        fig.suptitle(title, fontsize=16, fontweight='bold', color='white', y=0.98)
        
        band_colors = ['#FF6B6B', '#FFA07A', '#4ECDC4', '#45B7D1', '#DDA0DD']
        band_names = list(onset_results.keys())
        
        # --- Panel 1: Onset Strength per Band ---
        ax1 = fig.add_subplot(gs[0])
        ax1.set_facecolor('#16213e')
        
        for idx, (name, data) in enumerate(onset_results.items()):
            times = data["times"]
            # Use the flux or energy for display
            flux = data.get("onset_flux", data["energy"])
            min_len = min(len(times) - 1, len(flux))  # flux is 1 shorter due to diff
            
            if min_len <= 0:
                continue
            
            flux_display = flux[:min_len]
            flux_norm = flux_display / (np.max(flux_display) + 1e-8)
            
            ax1.fill_between(
                times[1:min_len + 1],
                idx, idx + flux_norm * 0.9,
                alpha=0.6, color=band_colors[idx % len(band_colors)],
                label=name
            )
        
        ax1.set_yticks([i + 0.45 for i in range(len(band_names))])
        ax1.set_yticklabels(band_names, fontsize=8, color='white')
        ax1.set_xlim(0, duration)
        ax1.set_title("Onset Strength (Spectral Flux) by Frequency Band", fontsize=12,
                      color='white', pad=10)
        ax1.tick_params(colors='white')
        
        # Mark onset times with dots
        for idx, (name, data) in enumerate(onset_results.items()):
            onset_times = data["onset_times"]
            display_onsets = onset_times[:500]
            ax1.scatter(display_onsets, [idx + 0.5] * len(display_onsets),
                       s=2, color=band_colors[idx % len(band_colors)], alpha=0.5, zorder=5)
        
        # --- Panel 2: Chromagram ---
        ax2 = fig.add_subplot(gs[1])
        ax2.set_facecolor('#16213e')
        
        chroma_cmap = LinearSegmentedColormap.from_list(
            'chroma', ['#16213e', '#0f3460', '#e94560', '#ffd93d'], N=256
        )
        
        im2 = ax2.imshow(chroma, aspect='auto', cmap=chroma_cmap,
                         extent=[0, chroma_times[-1], 0, 12],
                         origin='lower', interpolation='bilinear')
        
        note_names = ['C', 'C#', 'D', 'D#', 'E', 'F',
                      'F#', 'G', 'G#', 'A', 'A#', 'B']
        ax2.set_yticks(np.arange(12) + 0.5)
        ax2.set_yticklabels(note_names, fontsize=9, color='white')
        ax2.set_title("Chromagram (Pitch Activity Over Time)",
                      fontsize=12, color='white', pad=10)
        ax2.tick_params(colors='white')
        
        cbar2 = plt.colorbar(im2, ax=ax2, orientation='vertical',
                            fraction=0.02, pad=0.02)
        cbar2.set_label('Energy', color='white', fontsize=8)
        cbar2.ax.tick_params(colors='white', labelsize=7)
        
        # --- Panel 3: Spectral Features ---
        ax3 = fig.add_subplot(gs[2])
        ax3.set_facecolor('#16213e')
        
        spec_times = spectral["times"]
        centroid = spectral["centroid"]
        rolloff = spectral["rolloff"]
        
        ax3.plot(spec_times, centroid, color='#4ECDC4', linewidth=0.8,
                alpha=0.8, label='Spectral Centroid')
        ax3.plot(spec_times, rolloff, color='#FF6B6B', linewidth=0.5,
                alpha=0.5, label='Spectral Rolloff')
        ax3.fill_between(spec_times, centroid, alpha=0.2, color='#4ECDC4')
        
        ax3.set_xlim(0, duration)
        ax3.set_title("Spectral Centroid & Rolloff (Timbre Tracking)",
                      fontsize=12, color='white', pad=10)
        ax3.set_ylabel("Frequency (Hz)", fontsize=9, color='white')
        ax3.tick_params(colors='white')
        ax3.legend(loc='upper right', fontsize=8,
                  facecolor='#16213e', edgecolor='white', labelcolor='white')
        
        # --- Panel 4: Onset Density Timeline ---
        ax4 = fig.add_subplot(gs[3])
        ax4.set_facecolor('#16213e')
        
        window_sec = 5.0
        n_windows = int(duration / window_sec) + 1
        window_centers = np.arange(n_windows) * window_sec + window_sec / 2
        bar_width = window_sec / (len(band_names) + 1)
        
        for idx, (name, data) in enumerate(onset_results.items()):
            onset_times_arr = np.array(data["onset_times"])
            densities = []
            for w in range(n_windows):
                t_start = w * window_sec
                t_end = (w + 1) * window_sec
                count = np.sum((onset_times_arr >= t_start) & (onset_times_arr < t_end))
                densities.append(count / window_sec)
            
            positions = window_centers[:len(densities)] + idx * bar_width
            ax4.bar(positions, densities,
                   width=bar_width * 0.9, alpha=0.7,
                   color=band_colors[idx % len(band_colors)], label=name)
        
        ax4.set_xlim(0, duration)
        ax4.set_title("Onset Density (events/sec per 5s window)",
                      fontsize=12, color='white', pad=10)
        ax4.set_xlabel("Time (seconds)", fontsize=11, color='white')
        ax4.set_ylabel("Onsets/sec", fontsize=9, color='white')
        ax4.tick_params(colors='white')
        ax4.legend(loc='upper right', fontsize=6, ncol=2,
                  facecolor='#16213e', edgecolor='white', labelcolor='white')
        
        plt.savefig(output_path, dpi=150, bbox_inches='tight',
                   facecolor=fig.get_facecolor())
        plt.close()
        print(f"✅ Approach 2 visualization saved: {output_path}")
    
    @staticmethod
    def plot_comparison_summary(band_results, onset_results, duration,
                                 output_path, song_name=""):
        """Side-by-side comparison of both approaches."""
        fig, axes = plt.subplots(2, 1, figsize=(24, 10))
        fig.patch.set_facecolor('#1a1a2e')
        
        title = f"Comparison: Approach 1 vs Approach 2"
        if song_name:
            title += f"  —  {song_name}"
        fig.suptitle(title, fontsize=16, fontweight='bold', color='white', y=1.02)
        
        # --- Approach 1: Activity timeline ---
        ax1 = axes[0]
        ax1.set_facecolor('#16213e')
        
        instruments = list(band_results.keys())
        for idx, (inst_name, data) in enumerate(band_results.items()):
            for seg in data["segments"]:
                ax1.barh(idx, seg["end"] - seg["start"], left=seg["start"],
                        height=0.7, color=data["color"], alpha=0.7)
        
        ax1.set_yticks(range(len(instruments)))
        ax1.set_yticklabels(instruments, fontsize=9, color='white')
        ax1.set_xlim(0, duration)
        ax1.set_title("Approach 1: Active Regions (Energy > Threshold)",
                      fontsize=12, color='white')
        ax1.set_xlabel("Time (seconds)", fontsize=10, color='white')
        ax1.tick_params(colors='white')
        
        for t in range(0, int(duration), 30):
            ax1.axvline(x=t, color='white', alpha=0.1)
        
        # --- Approach 2: Onset events ---
        ax2 = axes[1]
        ax2.set_facecolor('#16213e')
        
        band_colors = ['#FF6B6B', '#FFA07A', '#4ECDC4', '#45B7D1', '#DDA0DD']
        band_names = list(onset_results.keys())
        
        for idx, (name, data) in enumerate(onset_results.items()):
            onset_times = data["onset_times"][:1000]
            ax2.scatter(onset_times, [idx] * len(onset_times),
                       s=3, color=band_colors[idx % len(band_colors)], alpha=0.6)
        
        ax2.set_yticks(range(len(band_names)))
        ax2.set_yticklabels(band_names, fontsize=9, color='white')
        ax2.set_xlim(0, duration)
        ax2.set_title("Approach 2: Onset Events (Note/Hit Start Times)",
                      fontsize=12, color='white')
        ax2.set_xlabel("Time (seconds)", fontsize=10, color='white')
        ax2.tick_params(colors='white')
        
        for t in range(0, int(duration), 30):
            ax2.axvline(x=t, color='white', alpha=0.1)
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight',
                   facecolor=fig.get_facecolor())
        plt.close()
        print(f"✅ Comparison visualization saved: {output_path}")


# ============================================================================
# JSON OUTPUT
# ============================================================================
def generate_json_output(band_results, onset_results, duration, audio_path):
    """Generate structured JSON with all timestamp data."""
    output = {
        "audio_file": audio_path,
        "duration_seconds": round(duration, 2),
        "approach_1_frequency_band_activity": {},
        "approach_2_onset_detection": {},
    }
    
    for inst_name, data in band_results.items():
        output["approach_1_frequency_band_activity"][inst_name] = {
            "freq_range_hz": data["freq_range_hz"],
            "active_percentage": data["active_percentage"],
            "num_segments": data["num_segments"],
            "segments": data["segments"]
        }
    
    for band_name, data in onset_results.items():
        output["approach_2_onset_detection"][band_name] = {
            "num_onsets": data["num_onsets"],
            "onset_density_per_second": round(data["onset_density"], 3),
            "freq_range_hz": list(data.get("freq_range", (0, 0))),
            "onset_timestamps": [round(t, 3) for t in data["onset_times"][:200]]
        }
    
    return output


# ============================================================================
# MAIN PROCESSING
# ============================================================================
def process_single_file(audio_path, output_dir, mode="demucs", threshold_db=-35):
    """Process a single audio file with selected approach."""
    os.makedirs(output_dir, exist_ok=True)
    basename = os.path.splitext(os.path.basename(audio_path))[0]
    safe_name = basename[:100]
    
    # 1. Choose Analyzer
    if mode == "demucs" and HAS_DEMUCS:
        analyzer = DemucsAnalyzer()
        band_results, duration = analyzer.analyze(audio_path, threshold_db=threshold_db)
    else:
        print(f"Using basic frequency-band analyzer (mode={mode})")
        analyzer = FrequencyBandAnalyzer(threshold_db=threshold_db)
        band_results, duration = analyzer.analyze(audio_path)
    
    # 2. Onset Analysis (for detailed charts)
    onset_analyzer = OnsetChromaAnalyzer()
    onset_results = onset_analyzer.analyze(audio_path)
    
    # 3. Visualizations
    viz = DiarizationVisualizer()
    
    heatmap_path = os.path.join(output_dir, f"{safe_name}_heatmap.png")
    viz.plot_approach1_heatmap(band_results, duration, heatmap_path, basename)
    
    comparison_path = os.path.join(output_dir, f"{safe_name}_comparison.png")
    viz.plot_comparison_summary(band_results, onset_results["onset_bands"], 
                                duration, comparison_path, basename)
                                
    # 4. JSON Output
    json_data = generate_json_output(band_results, onset_results["onset_bands"], duration, audio_path)
    json_path = os.path.join(output_dir, f"{safe_name}_diarization.json")
    with open(json_path, 'w') as f:
        json.dump(json_data, f, indent=2)
        
    # --- Print Summary ---
    print(f"\n{'='*70}\nSUMMARY: {basename}\n{'='*70}")
    for inst, data in band_results.items():
        count = data["num_segments"]
        pct = data["active_percentage"]
        print(f"  {inst:12s} | {pct:5.1f}% active | {count:3d} segments")
    
    print(f"\nOutputs saved to: {output_dir}")
    return json_data


def main():
    parser = argparse.ArgumentParser(description="True Instrument Diarization using Demucs or Frequency Bands")
    parser.add_argument("--input", "-i", type=str, required=True, help="Path to audio file or directory")
    parser.add_argument("--output-dir", "-o", type=str, default="diarization_output", help="Output directory")
    parser.add_argument("--mode", "-m", type=str, default="demucs", choices=["demucs", "basic"], help="Analysis mode")
    parser.add_argument("--threshold", "-t", type=float, default=-35, help="Energy threshold in dB")
    
    args = parser.parse_args()
    
    if os.path.isfile(args.input):
        process_single_file(args.input, args.output_dir, args.mode, args.threshold)
    elif os.path.isdir(args.input):
        files = sorted([os.path.join(args.input, f) for f in os.listdir(args.input) 
                       if f.lower().endswith(('.wav', '.mp3', '.m4a', '.flac'))])
        for f in files:
            process_single_file(f, args.output_dir, args.mode, args.threshold)
    else:
        print(f"Error: {args.input} not found")

if __name__ == "__main__":
    main()
