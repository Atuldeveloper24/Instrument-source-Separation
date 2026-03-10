import os
import sys
import torch
import json

# Add paths
project_root = "/home/lab2/atharva/music_sep/Instrument-source-Separation"
mss_root = "/home/lab2/atharva/music_sep/Music-Source-Separation-Training-main"
sys.path.insert(0, mss_root)
sys.path.insert(0, project_root)

from predictors.instrument_separator import InstrumentSeparationPredictor

def test():
    config_path = os.path.join(mss_root, "configs/viperx/model_bs_roformer_ep_317_sdr_12.9755.yaml")
    weights_path = os.path.join(mss_root, "weights/model_bs_roformer_ep_317_sdr_12.9755.ckpt")
    
    # Use the first song from input_file.jsonl
    with open("input_file.jsonl", "r") as f:
        first_song = json.loads(f.readline())["audio_filepath"]
    
    print(f"Testing local separation for: {first_song}")
    
    predictor = InstrumentSeparationPredictor(
        model_type="bs_roformer",
        config_path=config_path,
        weights_path=weights_path,
        batch_size_override=1
    )
    
    import pandas as pd
    batch = pd.DataFrame([{"audio_filepath": first_song}])
    
    try:
        results = predictor.__call__(batch, output_audio_dir="test_output")
        print("Success!")
        print(results)
    except Exception as e:
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test()
