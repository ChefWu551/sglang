#!/usr/bin/env python3
"""Send a local reference image and edit prompt to SGLang Ming-Image."""

import argparse
import base64
import os
from io import BytesIO
from pathlib import Path
from time import perf_counter

from openai import OpenAI
from PIL import Image

DEFAULT_MODEL = "inclusionAI/Ming-Image-0.2-Design"

# Edit this multiline prompt for your image-to-image case.
PROMPT = """以输入图片为基础进行编辑，保留原图的主体、人物身份、姿态、镜头视角和主要构图。
只按照编辑要求调整指定内容；没有明确要求修改的区域尽量保持原样，不要额外添加人物、物体、文字或装饰。
保持主体边缘自然，光照方向、透视关系、色彩和阴影协调一致，避免主体变形、重复、错位或出现不自然的拼接痕迹。
编辑要求：在这里写清楚你希望修改的内容。"""


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, type=Path, help="Local input image")
    parser.add_argument(
        "--prompt", default=PROMPT, help="Override the PROMPT constant in this file"
    )
    parser.add_argument(
        "--base-url",
        default=os.getenv("SGLANG_BASE_URL", "http://127.0.0.1:30000/v1"),
    )
    parser.add_argument("--model", default=os.getenv("SGLANG_MODEL", DEFAULT_MODEL))
    parser.add_argument("--output", type=Path, default=Path("ming_i2i.jpg"))
    parser.add_argument("--output-format", choices=("png", "jpeg"), default="jpeg")
    parser.add_argument(
        "--jpeg-quality",
        type=int,
        default=85,
        help="JPEG quality from 1 to 95; higher means larger files",
    )
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--guidance-scale", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    if not args.image.is_file():
        raise FileNotFoundError(f"Input image not found: {args.image}")
    if args.output_format == "jpeg" and not 1 <= args.jpeg_quality <= 95:
        raise ValueError("--jpeg-quality must be between 1 and 95")

    client = OpenAI(api_key="EMPTY", base_url=args.base_url)
    started = perf_counter()
    with args.image.open("rb") as image_file:
        response = client.images.edit(
            model=args.model,
            image=image_file,
            prompt=args.prompt,
            size=f"{args.width}x{args.height}",
            response_format="b64_json",
            output_format=args.output_format,
            extra_body={
                "num_inference_steps": args.steps,
                "guidance_scale": args.guidance_scale,
                "seed": args.seed,
            },
        )
    elapsed = perf_counter() - started

    image_b64 = response.data[0].b64_json
    if not image_b64:
        raise RuntimeError("The server response did not contain b64_json image data")

    output = args.output
    expected_suffix = ".png" if args.output_format == "png" else ".jpg"
    if output.suffix.lower() not in (
        {".png"} if args.output_format == "png" else {".jpg", ".jpeg"}
    ):
        output = output.with_suffix(expected_suffix)
    output.parent.mkdir(parents=True, exist_ok=True)
    image_data = base64.b64decode(image_b64)
    with Image.open(BytesIO(image_data)) as image:
        if args.output_format == "jpeg":
            rgba = image.convert("RGBA")
            background = Image.new("RGB", rgba.size, "white")
            background.paste(rgba, mask=rgba.getchannel("A"))
            background.save(
                output,
                format="JPEG",
                quality=args.jpeg_quality,
                optimize=True,
                progressive=True,
            )
        else:
            image.save(output, format="PNG", optimize=True)
    print(f"Saved image: {output.resolve()}")
    print(f"File size: {output.stat().st_size / (1024 * 1024):.2f} MiB")
    print(f"Request time: {elapsed:.2f}s")


if __name__ == "__main__":
    main()
