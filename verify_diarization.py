#!/usr/bin/env python3
"""
Verification Tool for Instrument Diarization
=============================================
This tool lets you LISTEN to specific frequency bands at specific timestamps
so you can verify whether the diarization results are accurate.

It extracts audio segments filtered to each frequency band, so you can hear
exactly what the algorithm "heard" in each band at each time.

It also generates detailed spectrograms for visual verification.
"""

import os
import sys
import json
import argparse
import numpy as np
import soundfile as sf
from scipy import signal as scipy_signal
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
import warnings
warnings.filterwarnings('ignore')


# Same band definitions as the main script
INSTRUMENT_BANDS = {
    "Bass": {"freq_range": (20, 120), "color": "#FF6B6B"},
    "Kick/Low Perc": {"freq_range": (60, 250), "color": "#FFA07A"},
    "Guitar/Piano": {"freq_range": (250, 1000), "color": "#4ECDC4"},
    "Snare/Claps": {"freq_range": (1000, 4000), "color": "#45B7D1"},
    "Flute/Violin": {"freq_range": (2000, 8000), "color": "#96CEB4"},
    "Hi-Hat/Cymbals": {"freq_range": (8000, 16000), "color": "#DDA0DD"},
}


def load_audio_mono(path, target_sr=None):
    """Load audio file and convert to mono float32."""
    y, sr = sf.read(path, dtype='float32')
    if y.ndim > 1:
        y_mono = np.mean(y, axis=1)
    else:
        y_mono = y
    return y_mono, y, sr


def bandpass_filter(y, sr, low_freq, high_freq):
    """Apply a bandpass filter."""
    nyquist = sr / 2.0
    low = max(low_freq / nyquist, 0.001)
    high = min(high_freq / nyquist, 0.999)
    if low >= high:
        return np.zeros_like(y)
    b, a = scipy_signal.butter(4, [low, high], btype='band')
    return scipy_signal.filtfilt(b, a, y)


def extract_verification_segments(audio_path, output_dir, 
                                    start_sec=0, end_sec=30,
                                    segment_label="segment"):
    """
    Extract audio filtered to each frequency band for a specific time range.
    This lets you LISTEN to what the algorithm detected in each band.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    y_mono, y_stereo, sr = load_audio_mono(audio_path)
    duration = len(y_mono) / sr
    
    # Clamp times
    start_sec = max(0, start_sec)
    end_sec = min(duration, end_sec)
    
    start_sample = int(start_sec * sr)
    end_sample = int(end_sec * sr)
    
    print(f"\n{'='*60}")
    print(f"VERIFICATION: Extracting {start_sec:.1f}s - {end_sec:.1f}s")
    print(f"{'='*60}")
    print(f"Audio: {os.path.basename(audio_path)}")
    print(f"Total duration: {duration:.1f}s | SR: {sr} Hz")
    print(f"Segment: {start_sec:.1f}s → {end_sec:.1f}s ({end_sec-start_sec:.1f}s)")
    
    # Extract the time segment (keep stereo if available for better listening)
    if y_stereo.ndim > 1:
        y_seg_stereo = y_stereo[start_sample:end_sample]
    else:
        y_seg_stereo = y_stereo[start_sample:end_sample]
    
    y_seg_mono = y_mono[start_sample:end_sample]
    
    # 1. Save the FULL (unfiltered) segment
    full_path = os.path.join(output_dir, f"{segment_label}_FULL_mix.wav")
    sf.write(full_path, y_seg_stereo, sr)
    print(f"\n  ✅ Full mix:        {os.path.basename(full_path)}")
    
    # 2. Save each frequency band as separate audio
    band_audios = {}
    for band_name, band_info in INSTRUMENT_BANDS.items():
        low, high = band_info["freq_range"]
        
        # Filter mono signal
        y_filtered = bandpass_filter(y_seg_mono, sr, low, high)
        
        # Normalize to prevent clipping
        max_val = np.max(np.abs(y_filtered))
        if max_val > 0:
            y_filtered = y_filtered / max_val * 0.9
        
        # Compute energy to check if there's anything audible
        rms = np.sqrt(np.mean(y_filtered ** 2))
        rms_db = 20 * np.log10(max(rms, 1e-10))
        
        band_path = os.path.join(output_dir, f"{segment_label}_{band_name.replace('/', '_')}.wav")
        sf.write(band_path, y_filtered.astype(np.float32), sr)
        
        is_audible = "🔊 AUDIBLE" if rms_db > -50 else "🔇 quiet"
        print(f"  ✅ {band_name:20s} ({low:5d}-{high:5d} Hz): "
              f"{os.path.basename(band_path)}  [{is_audible}, {rms_db:.1f} dB]")
        
        band_audios[band_name] = {
            "audio": y_filtered,
            "rms_db": rms_db,
            "color": band_info["color"]
        }
    
    # 3. Generate detailed spectrogram for this segment
    print(f"\n  Generating spectrogram...")
    generate_verification_spectrogram(
        y_seg_mono, sr, band_audios, 
        start_sec, end_sec, output_dir, segment_label
    )
    
    return band_audios


def generate_verification_spectrogram(y_seg, sr, band_audios,
                                        start_sec, end_sec, 
                                        output_dir, segment_label):
    """Generate a detailed spectrogram showing exactly what's in each band."""
    
    fig = plt.figure(figsize=(20, 16))
    fig.patch.set_facecolor('#1a1a2e')
    
    n_bands = len(band_audios)
    gs = gridspec.GridSpec(n_bands + 1, 2, 
                           width_ratios=[4, 1],
                           hspace=0.35, wspace=0.1)
    
    fig.suptitle(
        f"🔍 Verification Spectrogram: {start_sec:.1f}s → {end_sec:.1f}s\n"
        f"Listen to the extracted .wav files to verify each band",
        fontsize=14, fontweight='bold', color='white', y=0.98
    )
    
    # Full spectrogram at top
    ax_full = fig.add_subplot(gs[0, 0])
    ax_full.set_facecolor('#16213e')
    
    n_fft = 4096
    hop = 256
    f, t, Sxx = scipy_signal.spectrogram(
        y_seg, sr, nperseg=n_fft, noverlap=n_fft-hop, 
        scaling='spectrum'
    )
    
    Sxx_db = 10 * np.log10(Sxx + 1e-10)
    
    cmap = LinearSegmentedColormap.from_list(
        'spec', ['#16213e', '#0f3460', '#e94560', '#ffd93d', '#ffffff'], N=256
    )
    
    t_shifted = t + start_sec
    
    ax_full.pcolormesh(t_shifted, f, Sxx_db, shading='auto', cmap=cmap, 
                       vmin=Sxx_db.max() - 80, vmax=Sxx_db.max())
    ax_full.set_ylim(20, 16000)
    ax_full.set_yscale('log')
    ax_full.set_ylabel('Freq (Hz)', color='white', fontsize=9)
    ax_full.set_title('Full Spectrogram (all frequencies)', color='#4ecdc4', fontsize=11)
    ax_full.tick_params(colors='white', labelsize=8)
    
    # Draw frequency band boundaries
    for band_name, band_info in INSTRUMENT_BANDS.items():
        low, high = band_info["freq_range"]
        ax_full.axhline(y=low, color=band_audios[band_name]["color"], 
                       alpha=0.5, linewidth=1, linestyle='--')
        ax_full.axhline(y=high, color=band_audios[band_name]["color"],
                       alpha=0.5, linewidth=1, linestyle='--')
    
    # Energy meter for full mix
    ax_meter = fig.add_subplot(gs[0, 1])
    ax_meter.set_facecolor('#16213e')
    full_rms = 20 * np.log10(max(np.sqrt(np.mean(y_seg**2)), 1e-10))
    ax_meter.barh(0, max(0, full_rms + 60), color='#ffd93d', height=0.6)
    ax_meter.set_xlim(0, 60)
    ax_meter.set_yticks([0])
    ax_meter.set_yticklabels(['Full'], color='white', fontsize=8)
    ax_meter.set_title('Energy (dB)', color='white', fontsize=9)
    ax_meter.tick_params(colors='white', labelsize=7)
    
    # Per-band spectrograms
    for idx, (band_name, band_data) in enumerate(band_audios.items()):
        ax = fig.add_subplot(gs[idx + 1, 0])
        ax.set_facecolor('#16213e')
        
        y_band = band_data["audio"]
        color = band_data["color"]
        
        # Compute spectrogram for this band
        f_b, t_b, Sxx_b = scipy_signal.spectrogram(
            y_band, sr, nperseg=min(2048, len(y_band)//4 + 1), 
            noverlap=min(1024, len(y_band)//8), scaling='spectrum'
        )
        Sxx_b_db = 10 * np.log10(Sxx_b + 1e-10)
        t_b_shifted = t_b + start_sec
        
        # Waveform + energy envelope
        time_axis = np.linspace(start_sec, end_sec, len(y_band))
        
        ax.plot(time_axis, y_band, color=color, linewidth=0.3, alpha=0.6)
        
        # RMS envelope
        frame_len = max(1, sr // 10)  # 100ms frames
        n_frames = len(y_band) // frame_len
        if n_frames > 0:
            rms_env = np.array([
                np.sqrt(np.mean(y_band[i*frame_len:(i+1)*frame_len]**2))
                for i in range(n_frames)
            ])
            rms_times = np.linspace(start_sec, end_sec, n_frames)
            
            # Normalize for display
            max_rms = np.max(rms_env) if np.max(rms_env) > 0 else 1
            rms_norm = rms_env / max_rms
            
            ax.fill_between(rms_times, -rms_norm, rms_norm, 
                          alpha=0.3, color=color)
        
        low, high = INSTRUMENT_BANDS[band_name]["freq_range"]
        ax.set_ylabel(f"{band_name}\n({low}-{high} Hz)", 
                      color=color, fontsize=8, rotation=0,
                      labelpad=80, ha='right', va='center')
        ax.set_xlim(start_sec, end_sec)
        ax.tick_params(colors='white', labelsize=7)
        ax.set_yticks([])
        
        if idx < n_bands - 1:
            ax.set_xticks([])
        else:
            ax.set_xlabel('Time (seconds)', color='white', fontsize=10)
        
        # Energy meter
        ax_m = fig.add_subplot(gs[idx + 1, 1])
        ax_m.set_facecolor('#16213e')
        rms_db = band_data["rms_db"]
        bar_val = max(0, rms_db + 60)
        ax_m.barh(0, bar_val, color=color, height=0.6, alpha=0.8)
        ax_m.set_xlim(0, 60)
        ax_m.set_yticks([0])
        label = "🔊" if rms_db > -50 else "🔇"
        ax_m.set_yticklabels([f'{label} {rms_db:.0f}dB'], 
                             color='white', fontsize=7)
        ax_m.tick_params(colors='white', labelsize=7)
    
    spec_path = os.path.join(output_dir, f"{segment_label}_spectrogram.png")
    plt.savefig(spec_path, dpi=150, bbox_inches='tight', 
               facecolor=fig.get_facecolor())
    plt.close()
    print(f"  ✅ Spectrogram:     {os.path.basename(spec_path)}")


def verify_from_json(json_path, audio_path, output_dir, num_segments=3):
    """
    Auto-verify: Pick interesting segments from diarization JSON and extract them.
    """
    with open(json_path) as f:
        data = json.load(f)
    
    duration = data["duration_seconds"]
    
    print(f"\n{'#'*60}")
    print(f"AUTO-VERIFICATION from: {os.path.basename(json_path)}")
    print(f"{'#'*60}")
    
    # Strategy: Pick segments from different parts of the song
    # 1. Beginning (first 30s)
    # 2. Middle 
    # 3. A section where Hi-Hat/Cymbals change (interesting transition)
    
    segments_to_verify = [
        (0, min(15, duration), "beginning_0s-15s"),
        (max(0, duration * 0.3), min(duration, duration * 0.3 + 15), 
         f"middle_{int(duration*0.3)}s-{int(duration*0.3+15)}s"),
        (max(0, duration * 0.7), min(duration, duration * 0.7 + 15), 
         f"late_{int(duration*0.7)}s-{int(duration*0.7+15)}s"),
    ]
    
    for start, end, label in segments_to_verify[:num_segments]:
        extract_verification_segments(
            audio_path, output_dir,
            start_sec=start, end_sec=end,
            segment_label=label
        )
    
    # Print verification instructions
    print(f"\n{'='*60}")
    print(f"HOW TO VERIFY")
    print(f"{'='*60}")
    print(f"""
1. Listen to the FULL_mix.wav files first to hear the original
2. Then listen to each band's .wav file:
   - Bass.wav          → Can you hear bass? 
   - Kick_Low_Perc.wav → Can you hear kick drum?
   - Guitar_Piano.wav  → Can you hear guitar/piano?
   - Snare_Claps.wav   → Can you hear snare/claps?
   - Flute_Violin.wav  → Can you hear flute/violin?
   - Hi-Hat_Cymbals.wav → Can you hear hi-hats/cymbals?

3. Compare with the spectrogram images to see the energy visually

4. Compare what YOU hear with what the JSON says is "active"

Key: If the algorithm says "Guitar/Piano: 99% active" but when you 
listen to Guitar_Piano.wav you hear nothing in a section, the 
threshold may need adjustment.
""")


def main():
    parser = argparse.ArgumentParser(
        description="Verify instrument diarization by extracting listenable audio per band"
    )
    parser.add_argument(
        "--audio", "-a", type=str, required=True,
        help="Path to the instrument audio file"
    )
    parser.add_argument(
        "--json", "-j", type=str, default=None,
        help="Path to diarization JSON (for auto-verification)"
    )
    parser.add_argument(
        "--start", "-s", type=float, default=0,
        help="Start time in seconds (for manual segment)"
    )
    parser.add_argument(
        "--end", "-e", type=float, default=15,
        help="End time in seconds (for manual segment)"
    )
    parser.add_argument(
        "--output-dir", "-o", type=str, default="verification_output",
        help="Output directory"
    )
    
    args = parser.parse_args()
    
    if args.json:
        # Auto-verify mode: extract multiple segments
        verify_from_json(args.json, args.audio, args.output_dir)
    else:
        # Manual mode: extract specific time range
        label = f"verify_{int(args.start)}s-{int(args.end)}s"
        extract_verification_segments(
            args.audio, args.output_dir,
            start_sec=args.start, end_sec=args.end,
            segment_label=label
        )


if __name__ == "__main__":
    main()
