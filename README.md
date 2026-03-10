# Instrument Source Separation & Analysis Pipeline

A GPU-accelerated pipeline for extracting instrument audio from music and analyzing it using LLMs. Built with **Ray Data** for scalable processing.

## What This Project Does

```
┌──────────────┐     ┌──────────────────────┐     ┌───────────────────────┐
│  Input Music │────▶│ Stage 1: Separation  │────▶│ Stage 2: LLM Analysis │
│  (.wav/.mp3) │     │ BS-Roformer model    │     │ Qwen2.5-Omni-30B     │
└──────────────┘     │ (extract vocals,     │     │ (instrument detection,│
                     │  subtract from mix   │     │  tempo, key, mood,    │
                     │  → instruments)      │     │  structure, etc.)     │
                     └──────────────────────┘     └───────────────────────┘
                              │                              │
                              ▼                              ▼
                     instrument_audio.wav          analysis_results.jsonl
```

### Stage 1 – Instrument Separation (BS-Roformer)
- Uses the **BS-Roformer** vocal separation model from [Music-Source-Separation-Training](https://github.com/ZFTurbo/Music-Source-Separation-Training)
- **Strategy**: Extract vocals first, then subtract vocals from the original mix → clean instrumental track
- Outputs stereo `.wav` files at 44.1 kHz

### Stage 2 – Audio Analysis (Qwen2.5-Omni)
- Feeds separated instrument audio to **Qwen2.5-Omni-Instruct** (7B or 30B)
- Returns structured JSON with: BPM, key, instruments detected, rhythm, melody, mood, structure, production quality, emotional analysis
- Configurable max audio duration and sample rate

### Bonus: Instrument Diarization
- Frequency-band energy detection to identify WHEN each instrument plays
- Onset detection + chromagram for pitch activity tracking
- ASCII + PNG timeline visualization
- Optional **Demucs** stem separation for more granular results

---

## Project Structure

```
Instrument-source-Separation/
├── main.py                      # Main pipeline entry point (Ray Data orchestration)
├── predictors/
│   ├── __init__.py
│   ├── instrument_separator.py  # Stage 1: BS-Roformer vocal extraction + subtraction
│   └── audio_analyzer.py        # Stage 2: Qwen2.5-Omni audio analysis
├── instrument_diarization.py    # Standalone: frequency-band instrument diarization
├── timeline_view.py             # ASCII/PNG timeline visualization for diarization
├── verify_diarization.py        # Verification tool: listen to frequency bands
├── input_file.jsonl             # Input manifest (list of audio files to process)
├── test_sep_local.py            # Test: local separation without Ray
├── test_e2e_analysis.py         # Test: end-to-end Qwen analysis
├── test_7b_load.py              # Test: verify Qwen model loads correctly
├── .gitignore                   # Git ignore rules
└── README.md                    # This file
```

### What Each File Does

| File | Purpose |
|------|---------|
| `main.py` | **Main entry point**. Reads a JSONL manifest, runs Stage 1 (separation) and/or Stage 2 (analysis) using Ray Data with GPU workers. Supports checkpointing — re-run safely without reprocessing. |
| `predictors/instrument_separator.py` | Loads BS-Roformer model, extracts vocals, subtracts from mix to isolate instruments. Handles chunked inference with windowing for long audio. |
| `predictors/audio_analyzer.py` | Loads Qwen2.5-Omni model, sends instrument audio with a structured prompt, parses JSON response with music analysis. |
| `instrument_diarization.py` | Standalone tool — no ML model needed. Uses FFT + bandpass filters to detect when Bass, Guitar/Piano, Flute/Violin, Hi-Hat, etc. are active. Outputs JSON + PNG timelines. |
| `timeline_view.py` | Reads diarization JSON output and renders ASCII art timelines (█/░ blocks) + clean PNG visualizations. |
| `verify_diarization.py` | Extracts filtered audio segments per frequency band so you can listen and verify diarization accuracy. |
| `test_sep_local.py` | Quick test — runs separation on a single file without Ray. |
| `test_e2e_analysis.py` | Quick test — loads Qwen and runs analysis on a short audio clip. |
| `test_7b_load.py` | Quick test — verifies Qwen2.5-Omni model loads (with 4-bit quantization). |

---

## Dependencies

### External Project Dependency
This project **depends on** the `Music-Source-Separation-Training` repo for:
- Model architecture code (`utils/settings.py`, `utils/model_utils.py`, `utils/audio_utils.py`)
- Config YAML files (`configs/viperx/model_bs_roformer_ep_317_sdr_12.9755.yaml`)
- Model weights (`weights/model_bs_roformer_ep_317_sdr_12.9755.ckpt` — ~640 MB)

**Expected directory layout on the new machine:**
```
<workspace>/
├── Instrument-source-Separation/       # THIS repo
└── Music-Source-Separation-Training-main/  # Sibling directory
    ├── configs/viperx/*.yaml
    ├── weights/model_bs_roformer_ep_317_sdr_12.9755.ckpt
    └── utils/  (settings.py, model_utils.py, audio_utils.py)
```

The code resolves `Music-Source-Separation-Training-main` as a **sibling directory** (see `instrument_separator.py` lines 14-20 and `main.py` lines 12-13).

### Python Packages

```
# Core
torch
ray[data]
numpy
scipy
pandas
librosa
soundfile

# For audio analysis (Stage 2)
transformers
qwen-omni-utils          # Qwen2.5-Omni preprocessing utilities
accelerate
bitsandbytes              # For quantized loading (optional)

# For diarization visualization
matplotlib

# For Demucs-based diarization (optional)
demucs
```

---

## Setup on New GPU Cluster (2x A100)

### Step 1: Clone this repo
```bash
cd /path/to/workspace
git clone <your-repo-url> Instrument-source-Separation
```

### Step 2: Clone the MSS dependency (sibling directory)
```bash
git clone https://github.com/ZFTurbo/Music-Source-Separation-Training.git Music-Source-Separation-Training-main
```

### Step 3: Download the BS-Roformer weights
```bash
cd Music-Source-Separation-Training-main
mkdir -p weights
# Download from the original source or copy from your old machine:
# The file needed: model_bs_roformer_ep_317_sdr_12.9755.ckpt (~640 MB)
# Check the MSS repo README for download links, or:
# scp old-machine:/path/to/weights/model_bs_roformer_ep_317_sdr_12.9755.ckpt weights/
```

### Step 4: Install dependencies
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install ray[data] librosa soundfile scipy numpy pandas matplotlib
pip install transformers accelerate bitsandbytes
pip install qwen-omni-utils
```

### Step 5: Prepare your input manifest
Create `input_file.jsonl` with one JSON per line:
```jsonl
{"audio_filepath": "/path/to/song1.wav"}
{"audio_filepath": "/path/to/song2.wav"}
{"audio_filepath": "/path/to/song3.mp3"}
```

---

## Usage

### Full Pipeline (Separation + Analysis)
```bash
python main.py \
  --manifest-path input_file.jsonl \
  --run-separation \
  --run-analysis \
  --analysis-model "Qwen/Qwen2.5-Omni-30B-Instruct" \
  --num-separation-gpus 1 \
  --num-analysis-gpus 2 \
  --analysis-gpus-per-worker 2.0 \
  --output-audio-dir dataset/instrument_results \
  --output-jsonl instrument_analysis_output.jsonl
```

### Separation Only (Stage 1)
```bash
python main.py \
  --manifest-path input_file.jsonl \
  --run-separation \
  --output-audio-dir dataset/instrument_results
```

### Analysis Only (Stage 2 — assumes instrument audio already exists)
```bash
python main.py \
  --manifest-path input_file.jsonl \
  --run-analysis \
  --analysis-model "Qwen/Qwen2.5-Omni-30B-Instruct" \
  --num-analysis-gpus 2 \
  --analysis-gpus-per-worker 2.0 \
  --output-audio-dir dataset/instrument_results \
  --output-jsonl instrument_analysis_output.jsonl
```

### Instrument Diarization (standalone, no GPU needed)
```bash
# Single file
python instrument_diarization.py \
  --audio-path dataset/instrument_results/song_instruments.wav \
  --output-dir diarization_output

# With Demucs separation first
python instrument_diarization.py \
  --audio-path /path/to/original_song.wav \
  --use-demucs \
  --output-dir demucs_diarization_output
```

### Timeline Visualization
```bash
python timeline_view.py --input-dir diarization_output
```

---

## Key CLI Arguments for `main.py`

| Argument | Default | Description |
|----------|---------|-------------|
| `--manifest-path` | (required) | Input JSONL file with `audio_filepath` per line |
| `--run-separation` | `False` | Enable Stage 1 (instrument extraction) |
| `--run-analysis` | `False` | Enable Stage 2 (Qwen analysis) |
| `--model-type` | `bs_roformer` | Separation model architecture |
| `--config-path` | `configs/viperx/model_bs_roformer_ep_317_sdr_12.9755.yaml` | Model config (relative to MSS project) |
| `--weights-path` | `weights/model_bs_roformer_ep_317_sdr_12.9755.ckpt` | Model weights (relative to MSS project) |
| `--analysis-model` | `Qwen/Qwen2.5-Omni-7B` | HuggingFace model for analysis |
| `--num-separation-gpus` | `1` | Number of GPU workers for separation |
| `--num-analysis-gpus` | `1` | Number of GPU workers for analysis |
| `--analysis-gpus-per-worker` | `1.0` | GPUs per analysis worker (use `2.0` for 30B model) |
| `--batch-size` | `16` | Songs per outer batch |
| `--max-audio-duration` | `30` | Max seconds of audio sent to Qwen |
| `--clean-output-dir` | `False` | Wipe output dirs before running |

---

## Notes for 30B Model on 2x A100

- The **Qwen2.5-Omni-30B-Instruct** model needs ~60GB VRAM → fits across 2x A100 (80GB each) with `device_map="auto"`
- Set `--analysis-gpus-per-worker 2.0` and `--num-analysis-gpus 1` (one worker using both GPUs)
- You may need to update `audio_analyzer.py` to change the default `model_name` or pass `--analysis-model Qwen/Qwen2.5-Omni-30B-Instruct`
- BS-Roformer separation only needs ~2-3 GB VRAM, so it can share a GPU or use a separate one

## Checkpointing

The pipeline supports **checkpoint/resume**. If it crashes mid-run:
- It reads the existing `output_jsonl` file
- Skips any audio files already processed
- Continues from where it left off

Just re-run the same command.
