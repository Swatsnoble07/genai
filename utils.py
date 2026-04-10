import torch
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
import os
import shutil

def load_generator():
    model_id = "runwayml/stable-diffusion-v1-5"
    
    # Get HuggingFace cache directory
    hf_cache_dir = os.path.expanduser("~/.cache/huggingface/hub")
    corrupted_model_dir = os.path.join(hf_cache_dir, "models--runwayml--stable-diffusion-v1-5")
    
    # Clean corrupted cache if it exists
    if os.path.exists(corrupted_model_dir):
        print(f"Removing corrupted cache at {corrupted_model_dir}...")
        try:
            shutil.rmtree(corrupted_model_dir)
            print("Cache cleaned successfully")
        except Exception as e:
            print(f"Warning: Could not remove cache: {e}")
    
    # Download fresh copy
    try:
        print(f"Downloading {model_id}...")
        pipe = StableDiffusionPipeline.from_pretrained(
            model_id,
            torch_dtype=torch.float16,
            resume_download=False,  # Don't resume, start fresh
            force_download=False    # Use cache if available after cleaning
        )
        print("Model loaded successfully!")
    except Exception as e:
        print(f"Failed to load model: {e}")
        raise

    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    pipe = pipe.to("cuda")
    pipe.enable_attention_slicing()

    return pipe

def generate_image(pipe, prompt):
    negative_prompt = "blurry, low quality, distorted"

    image = pipe(
        prompt,
        negative_prompt=negative_prompt,
        num_inference_steps=30,
        guidance_scale=7.5,
        height=512,
        width=512
    ).images[0]

    path = "generated.png"
    image.save(path)

    return path