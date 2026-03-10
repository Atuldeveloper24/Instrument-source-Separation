import os
import sys
import ray
import json
import argparse
import glob
import shutil

# Add project roots to sys.path
# IMPORTANT: Our project root must come FIRST so our 'predictors' package
# is found before the MSS project's 'predictors' package.
project_root = os.path.dirname(os.path.abspath(__file__))
mss_root = os.path.join(os.path.dirname(project_root), "Music-Source-Separation-Training-main")

if mss_root not in sys.path:
    sys.path.insert(0, mss_root)
# Our project root must be at index 0 (after MSS is added)
if project_root not in sys.path:
    sys.path.insert(0, project_root)
elif sys.path.index(project_root) > 0:
    sys.path.remove(project_root)
    sys.path.insert(0, project_root)

from predictors.instrument_separator import InstrumentSeparationPredictor
from predictors.audio_analyzer import AudioAnalyzerPredictor


def main(args):
    """
    Instrument Source Separation Pipeline
    ======================================
    Stage 1: Extract instruments from music (subtract vocals from mix)
    Stage 2: Analyze instrument audio using Qwen2.5-Omni-Instruct
    
    Uses Ray Data for scalable, GPU-accelerated processing.
    """
    
    # Initialize Ray
    try:
        ray.init(ignore_reinit_error=True, address="auto")
    except Exception:
        ray.init(
            ignore_reinit_error=True,
            _system_config={
                "object_spilling_config": json.dumps(
                    {
                        "type": "filesystem",
                        "params": {
                            "directory_path": os.path.join(os.getcwd(), "ray_spill")
                        },
                    }
                )
            },
        )

    # Clean up output directories if requested
    if args.clean_output_dir:
        for d in [args.output_audio_dir, args.output_report_dir]:
            if os.path.exists(d):
                print(f"Cleaning existing directory: {d}...")
                shutil.rmtree(d)
        if os.path.exists(args.output_jsonl):
            print(f"Cleaning existing output file: {args.output_jsonl}...")
            os.remove(args.output_jsonl)
    
    os.makedirs(args.output_audio_dir, exist_ok=True)

    # Checkpoint: Load existing progress
    processed_files = set()
    if os.path.exists(args.output_jsonl):
        print(f"Checkpoint: Loading existing progress from {args.output_jsonl}...")
        try:
            with open(args.output_jsonl, "r", encoding="utf-8") as f:
                for line in f:
                    try:
                        data = json.loads(line)
                        if "audio_file" in data:
                            processed_files.add(os.path.realpath(data["audio_file"]))
                    except Exception:
                        continue
        except Exception as e:
            print(f"Error loading checkpoint: {e}. Starting fresh.")
        print(f"Already processed {len(processed_files)} unique audio files.")

    # Read the manifest
    print(f"Loading manifest from: {args.manifest_path}...")
    with open(args.manifest_path, "r", encoding="utf-8") as f:
        full_manifest = [json.loads(line) for line in f if line.strip()]

    # Filter out already-processed files
    manifest_to_process = [
        row
        for row in full_manifest
        if os.path.realpath(row["audio_filepath"]) not in processed_files
    ]

    if not manifest_to_process:
        print("All files in manifest have already been processed. Nothing to do!")
        return

    print(f"Total files in manifest: {len(full_manifest)}")
    print(f"Remaining files to process: {len(manifest_to_process)}")

    # Resolve paths for model weights and config (relative to MSS project)
    config_path = args.config_path
    weights_path = args.weights_path
    
    if not os.path.isabs(config_path):
        config_path = os.path.join(mss_root, config_path)
    if not os.path.isabs(weights_path):
        weights_path = os.path.join(mss_root, weights_path)
    
    print(f"\n{'='*60}")
    print(f"INSTRUMENT SOURCE SEPARATION PIPELINE")
    print(f"{'='*60}")
    print(f"  Model type    : {args.model_type}")
    print(f"  Config        : {config_path}")
    print(f"  Weights       : {weights_path}")
    print(f"  Output dir    : {args.output_audio_dir}")
    print(f"  Output JSONL  : {args.output_jsonl}")
    print(f"  Run separation: {args.run_separation}")
    print(f"  Run analysis  : {args.run_analysis}")
    if args.run_analysis:
        print(f"  Analysis model: {args.analysis_model}")
    print(f"{'='*60}\n")

    # Batch the remaining files
    loop_batch_size = args.batch_size
    for i in range(0, len(manifest_to_process), loop_batch_size):
        batch_items = manifest_to_process[i : i + loop_batch_size]
        batch_idx = (i // loop_batch_size) + 1
        total_batches = (len(manifest_to_process) + loop_batch_size - 1) // loop_batch_size

        print(f"\n--- Processing Batch {batch_idx}/{total_batches} ({len(batch_items)} songs) ---")

        # Load batch into Ray
        ds = ray.data.from_items(batch_items)

        # Preprocess paths
        def preprocess_manifest(row):
            if "audio_filepath" in row:
                row["audio_filepath"] = os.path.realpath(row["audio_filepath"])
            return row

        ds = ds.map(preprocess_manifest)
        results_ds = ds
        abs_output_audio_dir = os.path.abspath(args.output_audio_dir)

        # Pre-check for existing instrument audio if Stage 1 is skipped
        if not args.run_separation:
            def add_existing_paths(row):
                if "instrument_audio_path" not in row:
                    base_name = os.path.splitext(os.path.basename(row["audio_filepath"]))[0]
                    potential_path = os.path.join(abs_output_audio_dir, f"{base_name}_instruments.wav")
                    if os.path.exists(potential_path):
                        row["instrument_audio_path"] = potential_path
                return row
            results_ds = results_ds.map(add_existing_paths)

        # Stage 1: Instrument Separation
        if args.run_separation:
            print(f"[{batch_idx}] Stage 1: Extracting instruments...")
            results_ds = results_ds.map_batches(
                InstrumentSeparationPredictor,
                num_gpus=args.gpus_per_worker,
                memory=args.separation_memory,
                concurrency=args.num_separation_gpus,
                batch_size=len(batch_items),
                batch_format="pandas",
                fn_constructor_kwargs={
                    "model_type": args.model_type,
                    "config_path": config_path,
                    "weights_path": weights_path,
                    "batch_size_override": args.separation_batch_size,
                    "output_sample_rate": args.output_sample_rate,
                },
                fn_kwargs={"output_audio_dir": abs_output_audio_dir},
            ).materialize()

        # Stage 2: Audio Analysis with Qwen2.5-Omni
        if args.run_analysis:
            print(f"[{batch_idx}] Stage 2: Analyzing instruments with {args.analysis_model}...")
            results_ds = results_ds.map_batches(
                AudioAnalyzerPredictor,
                num_gpus=args.analysis_gpus_per_worker,
                memory=args.analysis_memory,
                concurrency=args.num_analysis_gpus,
                batch_size=max(1, args.analysis_batch_size),
                batch_format="pandas",
                fn_constructor_kwargs={
                    "model_name": args.analysis_model,
                    "max_new_tokens": args.max_new_tokens,
                    "analysis_sample_rate": args.analysis_sample_rate,
                    "max_audio_duration": args.max_audio_duration,
                },
            ).materialize()

        # Save current batch results
        batch_report_dir = f"{args.output_report_dir}_batch_{batch_idx}"
        print(f"[{batch_idx}] Saving results to: {args.output_jsonl}")
        results_ds.repartition(1).write_json(batch_report_dir)

        # Consolidate batch into main JSONL
        partitioned_files = glob.glob(os.path.join(batch_report_dir, "*.json"))
        with open(args.output_jsonl, "a", encoding="utf-8") as outfile:
            for fname in sorted(partitioned_files):
                with open(fname, "r", encoding="utf-8") as infile:
                    for line in infile:
                        if line.strip():
                            data = json.loads(line)

                            def get_safe_path(p):
                                if (
                                    not p
                                    or not isinstance(p, str)
                                    or p.startswith("Error")
                                    or p.startswith("Invalid")
                                ):
                                    return p
                                return os.path.realpath(p)

                            record = {
                                "audio_file": get_safe_path(data.get("audio_filepath")),
                                "instrument_audio": get_safe_path(data.get("instrument_audio_path")),
                                "instrument_analysis": data.get("instrument_analysis"),
                            }
                            outfile.write(
                                json.dumps(record, ensure_ascii=False) + "\n"
                            )

        # Cleanup batch temp dir
        if os.path.exists(batch_report_dir):
            shutil.rmtree(batch_report_dir)

    print(f"\n{'='*60}")
    print(f"All processing complete!")
    print(f"Final JSONL Result: {os.path.abspath(args.output_jsonl)}")
    print(f"Instrument audio dir: {os.path.abspath(args.output_audio_dir)}")
    print(f"{'='*60}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Instrument Source Separation & Analysis Pipeline using Ray Data"
    )

    # Input/Output
    parser.add_argument("--manifest-path", type=str, required=True,
                        help="Path to input JSONL manifest (each line: {\"audio_filepath\": \"...\"})")
    parser.add_argument("--output-report-dir", type=str, default="instrument_reports")
    parser.add_argument("--output-jsonl", type=str, default="instrument_analysis_output.jsonl")
    parser.add_argument("--output-audio-dir", type=str, default="dataset/instrument_results")

    # Separation model settings (reuses Music-Source-Separation-Training-main models)
    parser.add_argument("--model-type", type=str, default="bs_roformer",
                        help="Model architecture type")
    parser.add_argument("--config-path", type=str,
                        default="configs/viperx/model_bs_roformer_ep_317_sdr_12.9755.yaml",
                        help="Path to model config YAML (relative to MSS project)")
    parser.add_argument("--weights-path", type=str,
                        default="weights/model_bs_roformer_ep_317_sdr_12.9755.ckpt",
                        help="Path to model weights (relative to MSS project)")
    parser.add_argument("--output-sample-rate", type=int, default=44100,
                        help="Sample rate for output instrument audio (keep 44100 for quality)")

    # Pipeline stages
    parser.add_argument("--run-separation", action="store_true", default=False,
                        help="Run instrument separation stage")
    parser.add_argument("--run-analysis", action="store_true", default=False,
                        help="Run instrument analysis with Qwen2.5-Omni")

    # Separation GPU/Resource settings
    parser.add_argument("--num-separation-gpus", type=int, default=1)
    parser.add_argument("--gpus-per-worker", type=float, default=1.0)
    parser.add_argument("--separation-memory", type=int, default=8 * 1024 * 1024 * 1024)
    parser.add_argument("--separation-batch-size", type=int, default=None,
                        help="Internal model batch size for chunk processing")
    parser.add_argument("--batch-size", type=int, default=16,
                        help="Outer loop batch size (number of songs per batch)")

    # Analysis model settings
    parser.add_argument("--analysis-model", type=str, default="Qwen/Qwen2.5-Omni-7B",
                        help="HuggingFace model for instrument analysis")
    parser.add_argument("--num-analysis-gpus", type=int, default=1)
    parser.add_argument("--analysis-gpus-per-worker", type=float, default=1.0)
    parser.add_argument("--analysis-memory", type=int, default=20 * 1024 * 1024 * 1024)
    parser.add_argument("--analysis-batch-size", type=int, default=1,
                        help="Batch size for audio analysis (keep low due to memory)")
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--analysis-sample-rate", type=int, default=16000)
    parser.add_argument("--max-audio-duration", type=int, default=30,
                        help="Max audio duration in seconds for analysis")

    # Misc
    parser.add_argument("--clean-output-dir", action="store_true")

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(args)
