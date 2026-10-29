"""Generate one instrumental with ACE-Step 1.5.

Runs under ACE-Step's own Python (its venv), never ReelForge's, with the ACE-Step
checkout as the working directory. Imports nothing from reelforge.

    <ACE-Step>/.venv/bin/python acestep_runner.py '{"caption": "...", "bpm": 110,
                                                     "duration": 34, "out_dir": "/tmp/x"}'

Prints the generated file's path as the last line of stdout.
"""

import json
import os
import platform
import sys

root = os.getcwd()
sys.path.insert(0, root)

from acestep.handler import AceStepHandler  # noqa: E402
from acestep.inference import GenerationConfig, GenerationParams, generate_music  # noqa: E402
from acestep.llm_inference import LLMHandler  # noqa: E402

args = json.loads(sys.argv[1])
apple = sys.platform == "darwin" and platform.machine() == "arm64"

dit = AceStepHandler()
msg, ok = dit.initialize_service(project_root=root, config_path="acestep-v15-turbo",
                                 device="auto", offload_to_cpu=False)
if not ok:
    sys.exit(f"ACE-Step model failed to load: {msg}")

llm = LLMHandler()
msg, ok = llm.initialize(checkpoint_dir=os.path.join(root, "checkpoints"),
                         lm_model_path="acestep-5Hz-lm-1.7B", backend="mlx" if apple else "pt",
                         device="auto", offload_to_cpu=False, dtype=None)
if not ok:
    sys.exit(f"ACE-Step language model failed to load: {msg}")

params = GenerationParams(
    task_type="text2music", thinking=True, caption=args["caption"], lyrics="[Instrumental]",
    instrumental=True, bpm=args["bpm"], duration=args["duration"],
    inference_steps=8, guidance_scale=1.0, shift=3.0, seed=-1,  # turbo settings per ACE-Step docs
)
result = generate_music(dit, llm, params=params,
                        config=GenerationConfig(batch_size=1, audio_format="wav"),
                        save_dir=args["out_dir"])
if not result.success or not result.audios:
    sys.exit(f"ACE-Step generation failed: {result.status_message}")
print(result.audios[0]["path"])
