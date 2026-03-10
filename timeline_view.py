#!/usr/bin/env python3
"""
ASCII Timeline Generator for Instrument Diarization
=====================================================
Generates a clear text-based timeline showing when each instrument band
is active (█) or silent (░) — like speaker diarization but for instruments.

Also generates a clean PNG version of the same timeline.
"""

import os
import json
import glob
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
import warnings
warnings.filterwarnings('ignore')


BAND_COLORS = {
    "Bass":           "#FF6B6B",
    "Kick/Low Perc":  "#FFA07A",
    "Guitar/Piano":   "#4ECDC4",
    "Snare/Claps":    "#45B7D1",
    "Flute/Violin":   "#96CEB4",
    "Hi-Hat/Cymbals":  "#DDA0DD",
}


def generate_ascii_timeline(json_path, resolution_sec=2.0):
    """
    Generate ASCII art timeline from diarization JSON.
    
    █ = instrument active in this time slot
    ░ = instrument silent
    """
    with open(json_path) as f:
        data = json.load(f)
    
    duration = data["duration_seconds"]
    bands = data["approach_1_frequency_band_activity"]
    
    # Number of columns for the timeline
    n_cols = int(duration / resolution_sec) + 1
    
    # Build header with time markers
    song_name = os.path.basename(data["audio_file"]).replace("_instruments.wav", "").replace("_", " ")
    if len(song_name) > 80:
        song_name = song_name[:77] + "..."
    
    # Time header
    label_width = 18
    header_times = []
    for i in range(0, n_cols, max(1, int(30 / resolution_sec))):  # markers every 30s
        t = i * resolution_sec
        mins = int(t // 60)
        secs = int(t % 60)
        header_times.append((i, f"{mins}:{secs:02d}"))
    
    # Build time ruler
    ruler = [' '] * n_cols
    for pos, label in header_times:
        for ci, ch in enumerate(label):
            if pos + ci < n_cols:
                ruler[pos + ci] = ch
    
    time_ruler = ''.join(ruler)
    
    # Build per-band timelines
    lines = []
    lines.append("")
    lines.append(f"  🎵 {song_name}")
    lines.append(f"  Duration: {int(duration//60)}:{int(duration%60):02d} "
                 f"({duration:.0f}s) | Resolution: {resolution_sec}s per block")
    lines.append("")
    lines.append(f"  {'':>{label_width}}  {time_ruler}")
    lines.append(f"  {'':>{label_width}}  {'│' + '─' * (n_cols - 1)}")
    
    band_timelines = {}
    
    for band_name, band_data in bands.items():
        segments = band_data["segments"]
        active_pct = band_data["active_percentage"]
        
        # Build activity array
        activity = np.zeros(n_cols, dtype=bool)
        
        for seg in segments:
            start_idx = int(seg["start"] / resolution_sec)
            end_idx = int(seg["end"] / resolution_sec) + 1
            start_idx = max(0, min(n_cols, start_idx))
            end_idx = max(0, min(n_cols, end_idx))
            activity[start_idx:end_idx] = True
        
        # Build ASCII bar
        bar = ''
        for active in activity:
            bar += '█' if active else '░'
        
        label = f"{band_name:>{label_width}}"
        pct_str = f" ({active_pct:4.1f}%)"
        
        lines.append(f"  {label}  {bar}{pct_str}")
        band_timelines[band_name] = activity
    
    lines.append(f"  {'':>{label_width}}  {'│' + '─' * (n_cols - 1)}")
    lines.append(f"  {'':>{label_width}}  {time_ruler}")
    lines.append("")
    
    # Legend
    lines.append(f"  Legend: █ = active (energy above threshold)  ░ = silent")
    lines.append("")
    
    # Key moments summary
    lines.append(f"  Key Observations:")
    for band_name, band_data in bands.items():
        segments = band_data["segments"]
        if not segments:
            lines.append(f"    {band_name}: NOT DETECTED in this audio")
        elif len(segments) <= 3:
            seg_strs = [f"{s['start']:.0f}s-{s['end']:.0f}s" for s in segments]
            lines.append(f"    {band_name}: Active in {', '.join(seg_strs)}")
        else:
            # Show first entry, longest segment, and total count
            longest = max(segments, key=lambda s: s["duration"])
            lines.append(f"    {band_name}: {len(segments)} segments, "
                        f"longest: {longest['start']:.0f}s-{longest['end']:.0f}s "
                        f"({longest['duration']:.0f}s)")
    
    lines.append("")
    
    result = '\n'.join(lines)
    
    return result, band_timelines, duration, song_name


def generate_timeline_image(band_timelines, duration, song_name, output_path, resolution_sec=2.0):
    """Generate a clean PNG timeline image."""
    n_cols = int(duration / resolution_sec) + 1
    bands = list(band_timelines.keys())
    n_bands = len(bands)
    
    fig, ax = plt.subplots(figsize=(max(16, n_cols * 0.12), max(4, n_bands * 0.8 + 2)))
    fig.patch.set_facecolor('#1a1a2e')
    ax.set_facecolor('#16213e')
    
    # Draw each band as colored blocks
    for idx, band_name in enumerate(bands):
        activity = band_timelines[band_name]
        color = BAND_COLORS.get(band_name, '#4ECDC4')
        
        y_pos = n_bands - 1 - idx  # Top to bottom
        
        for col in range(len(activity)):
            if activity[col]:
                ax.barh(y_pos, resolution_sec, left=col * resolution_sec,
                       height=0.75, color=color, alpha=0.85, edgecolor='none')
            else:
                ax.barh(y_pos, resolution_sec, left=col * resolution_sec,
                       height=0.75, color='#1a1a2e', alpha=0.5, edgecolor='none')
    
    # Labels
    ax.set_yticks(range(n_bands))
    ax.set_yticklabels(list(reversed(bands)), fontsize=10, color='white', fontweight='bold')
    ax.set_xlim(0, duration)
    ax.set_xlabel('Time (seconds)', fontsize=12, color='white')
    
    # Time markers every 30s
    for t in range(0, int(duration) + 1, 30):
        ax.axvline(x=t, color='white', alpha=0.15, linewidth=0.5)
        mins = t // 60
        secs = t % 60
        ax.text(t, -0.7, f"{mins}:{secs:02d}", ha='center', fontsize=8, color='white', alpha=0.7)
    
    ax.set_title(f"🎵 {song_name}\nInstrument Activity Timeline", 
                fontsize=14, color='white', fontweight='bold', pad=15)
    ax.tick_params(colors='white')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['bottom'].set_color('#333')
    ax.spines['left'].set_color('#333')
    
    # Legend bar
    legend_y = -1.5
    ax.text(0, legend_y, '█ Active    ░ Silent', fontsize=9, color='#aaa',
           transform=ax.get_yaxis_transform())
    
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close()


def process_all_jsons(input_dir, resolution_sec=2.0):
    """Process all diarization JSONs and print ASCII timelines."""
    json_files = sorted(glob.glob(os.path.join(input_dir, "*_diarization.json")))
    
    if not json_files:
        print(f"No diarization JSON files found in {input_dir}")
        return
    
    print(f"\n{'#' * 70}")
    print(f"#  INSTRUMENT ACTIVITY TIMELINES — {len(json_files)} songs")
    print(f"{'#' * 70}")
    
    all_text = []
    
    for json_path in json_files:
        ascii_text, band_timelines, duration, song_name = generate_ascii_timeline(
            json_path, resolution_sec
        )
        
        # Print to console
        print(ascii_text)
        all_text.append(ascii_text)
        
        # Also save as PNG
        png_path = json_path.replace("_diarization.json", "_timeline.png")
        generate_timeline_image(band_timelines, duration, song_name, png_path, resolution_sec)
        print(f"  📊 Timeline image: {os.path.basename(png_path)}")
        print(f"{'─' * 70}")
    
    # Save all ASCII timelines to a single text file
    txt_path = os.path.join(input_dir, "ALL_TIMELINES.txt")
    with open(txt_path, 'w') as f:
        f.write("INSTRUMENT ACTIVITY TIMELINES\n")
        f.write("=" * 70 + "\n")
        f.write(f"Resolution: {resolution_sec}s per block\n")
        f.write(f"█ = active (energy above threshold)  ░ = silent\n\n")
        for text in all_text:
            f.write(text)
            f.write("\n" + "─" * 70 + "\n")
    
    print(f"\n✅ All timelines saved to: {txt_path}")


def main():
    parser = argparse.ArgumentParser(description="Generate ASCII timeline for instrument diarization")
    parser.add_argument("--input", "-i", type=str, required=True,
                        help="Diarization JSON file or directory containing JSONs")
    parser.add_argument("--resolution", "-r", type=float, default=2.0,
                        help="Time resolution in seconds per block (default: 2.0)")
    args = parser.parse_args()
    
    if os.path.isfile(args.input):
        ascii_text, band_timelines, duration, song_name = generate_ascii_timeline(
            args.input, args.resolution
        )
        print(ascii_text)
        
        png_path = args.input.replace("_diarization.json", "_timeline.png")
        generate_timeline_image(band_timelines, duration, song_name, png_path, args.resolution)
        print(f"  📊 Timeline image: {png_path}")
    elif os.path.isdir(args.input):
        process_all_jsons(args.input, args.resolution)
    else:
        print(f"Error: {args.input} not found")


if __name__ == "__main__":
    main()
