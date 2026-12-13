import os
import json
import math
import random
import argparse
import torch
from PIL import Image
from tqdm import tqdm
from diffusers import DiffusionPipeline, LCMScheduler


def parse_args():
    parser = argparse.ArgumentParser(description="Generate N64 Low-Poly Environment Dataset for DDPM")
    parser.add_argument("--total_images", type=int, default=10000, help="Target number of images")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size (4 is optimal for 8GB RTX 4060)")
    parser.add_argument("--gen_size", type=int, default=384, help="Generation resolution (384 forces chunky N64 geometry)")
    parser.add_argument("--ddpm_size", type=int, default=128, help="Downsampled pixel-space DDPM resolution")
    parser.add_argument("--steps", type=int, default=6, help="LCM inference steps")
    parser.add_argument("--guidance", type=float, default=1.8, help="CFG scale (1.5-2.0 for LCM)")
    parser.add_argument("--output_dir", type=str, default="./n64_env_dataset", help="Output dataset folder")
    return parser.parse_args()


# Concise N64 style anchor so prompt under 77 token limit.
N64_STYLE = (
    "Nintendo 64 screenshot, N64 low-poly 3D game, flat-shaded polygons, "
    "vertex shading, low-res textures, Ocarina of Time style, 1997 console game"
)

SCENES = [
    ("castle_courtyard", "castle courtyard with blocky stone walls, triangular spires, green grass"),
    ("snowy_village", "snowy mountain village with chunky wooden cabins, triangular pine trees"),
    ("medieval_street", "medieval town street with boxy timber houses, flat gray cobblestone road"),
    ("harbor_dock", "harbor dock with blocky wooden pier, angular boat, flat deep blue water"),
    ("forest_clearing", "forest clearing with low-poly oak trees, dirt path, mossy stone ruins"),
    ("desert_oasis", "desert canyon oasis with sandstone arches, palm trees, turquoise pool"),
    ("hillside_windmill", "green hillside village with wooden windmill, dirt trail, stone fence"),
    ("stone_bridge", "arched stone bridge over a blue river between blocky brick cottages"),
]

LIGHTING = [
    ("daylight_blue", "bright royal blue skybox, blocky white clouds, midday sunlight"),
    ("navy_night", "midnight navy starry skybox, warm orange windows, crisp shadows"),
    ("golden_sunset", "golden-orange sunset skybox, flat shadows, glowing yellow lanterns"),
    ("teal_night", "dark teal night skybox, warm amber street lamps"),
    ("overcast_winter", "cool pale blue winter skybox, crisp daylight, clean snow"),
]

NEGATIVE_PROMPT = (
    "widescreen, black bars, letterbox, border, frame, purple tint, magenta, violet, "
    "digital painting, smooth, high-res, photorealistic, raytracing, soft shadows, "
    "bokeh, modern graphics, anime, UI, HUD, text, watermark"
)


def build_sample_spec(rng: random.Random):
    scene_label, scene_text = rng.choice(SCENES)
    light_label, light_text = rng.choice(LIGHTING)
    prompt = f"{N64_STYLE}, {scene_text}, {light_text}"
    seed = rng.randint(0, 2**32 - 1)
    return {
        "scene": scene_label,
        "lighting": light_label,
        "prompt": prompt,
        "seed": seed,
    }


def main():
    args = parse_args()
    assert torch.cuda.is_available(), "CUDA GPU not detected!"

    dir_384 = os.path.join(args.output_dir, f"images_{args.gen_size}")
    dir_128 = os.path.join(args.output_dir, f"images_{args.ddpm_size}")
    meta_path = os.path.join(args.output_dir, "metadata.jsonl")

    os.makedirs(dir_384, exist_ok=True)
    os.makedirs(dir_128, exist_ok=True)

    existing = sorted([f for f in os.listdir(dir_384) if f.endswith(".png")])
    start_idx = len(existing)
    if start_idx >= args.total_images:
        print(f"Dataset already complete ({start_idx}/{args.total_images} images).")
        return

    print(f"Active GPU: {torch.cuda.get_device_name(0)}")
    print(f"Resuming from {start_idx} -> {args.total_images} images...")

    pipe = DiffusionPipeline.from_pretrained(
        "Lykon/dreamshaper-8",
        torch_dtype=torch.float16,
        safety_checker=None,
    ).to("cuda")

    pipe.load_lora_weights("latent-consistency/lcm-lora-sdv1-5")
    pipe.fuse_lora()
    pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)
    pipe.vae.enable_slicing()
    pipe.set_progress_bar_config(disable=True)

    # token length verification

    sample_prompt = f"{N64_STYLE}, {max(SCENES, key=lambda x: len(x[1]))[1]}, {max(LIGHTING, key=lambda x: len(x[1]))[1]}"
    max_tokens = len(pipe.tokenizer(sample_prompt).input_ids)
    assert max_tokens <= 77, f"Prompt too long ({max_tokens} tokens)!"
    print(f"Verified max CLIP prompt length: {max_tokens}/77 tokens.")

    rng = random.Random(42 + start_idx)
    remaining = args.total_images - start_idx
    num_batches = math.ceil(remaining / args.batch_size)
    img_idx = start_idx

    with torch.inference_mode(), open(meta_path, "a", encoding="utf-8") as meta_file:
        for _ in tqdm(range(num_batches), desc="Generating N64 Dataset", unit="batch"):
            curr_batch = min(args.batch_size, args.total_images - img_idx)
            specs = [build_sample_spec(rng) for _ in range(curr_batch)]
            prompts = [s["prompt"] for s in specs]
            generators = [torch.Generator(device="cuda").manual_seed(s["seed"]) for s in specs]

            images = pipe(
                prompt=prompts,
                negative_prompt=[NEGATIVE_PROMPT] * curr_batch,
                width=args.gen_size,
                height=args.gen_size,
                num_inference_steps=args.steps,
                guidance_scale=args.guidance,
                generator=generators,
            ).images

            for img, spec in zip(images, specs):
                filename = f"img_{img_idx:06d}.png"
                img.save(os.path.join(dir_384, filename))
                img_small = img.resize((args.ddpm_size, args.ddpm_size), resample=Image.Resampling.NEAREST)
                img_small.save(os.path.join(dir_128, filename))

                meta_file.write(json.dumps({
                    "file_name": filename,
                    "scene": spec["scene"],
                    "lighting": spec["lighting"],
                    "seed": spec["seed"],
                    "prompt": spec["prompt"],
                }) + "\n")
                img_idx += 1

            meta_file.flush()

    print(f"\nDone! Saved {img_idx} images to '{args.output_dir}'.")


if __name__ == "__main__":
    main()