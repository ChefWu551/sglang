#!/usr/bin/env python3
"""Send a text-to-image request to a running SGLang Ming-Image server."""

import argparse
import base64
import os
from io import BytesIO
from pathlib import Path
from time import perf_counter

from openai import OpenAI
from PIL import Image

DEFAULT_MODEL = "inclusionAI/Ming-Image-0.2-Design"

# Edit this multiline prompt for your text-to-image case.
PROMPT = """生成一张中文科技主题竖版海报，主题为“AI智启未来”。
整体采用现代、简洁、专业的企业科技视觉风格，主色调为深蓝、亮蓝与白色，画面层次清楚，留白充足。
画面中心呈现具有未来感的人工智能视觉意象，例如由细腻光线连接的数据网络、抽象芯片结构和柔和的粒子光效；避免画面过度拥挤。
顶部突出显示中文标题“AI智启未来”，文字完整、清晰、端正，不增字、不漏字、不出现乱码；标题下方留出一行简短副标题区域。
底部设置简洁的信息区块，使用少量清晰的中文短句和整齐的网格排版。背景干净，细节精致，整体适合作为正式企业宣传海报。"""


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prompt", default=PROMPT, help="Override the PROMPT constant in this file"
    )
    parser.add_argument(
        "--base-url",
        default=os.getenv("SGLANG_BASE_URL", "http://127.0.0.1:30000/v1"),
    )
    parser.add_argument("--model", default=os.getenv("SGLANG_MODEL", DEFAULT_MODEL))
    parser.add_argument("--output", type=Path, default=Path("ming_t2i.jpg"))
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
    if args.output_format == "jpeg" and not 1 <= args.jpeg_quality <= 95:
        raise ValueError("--jpeg-quality must be between 1 and 95")
    client = OpenAI(api_key="EMPTY", base_url=args.base_url)

    started = perf_counter()
    response = client.images.generate(
        model=args.model,
        prompt=args.prompt,
        size=f"{args.width}x{args.height}",
        n=1,
        response_format="b64_json",
        output_format=args.output_format,
        extra_body={
            "width": args.width,
            "height": args.height,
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
