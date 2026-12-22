# SPDX-License-Identifier: Apache-2.0
"""Exercise native self-correction with the official U1.6 showcase prompts.

Example (run against a server containing the self-correction changes):
python examples/usage/sensenova_u1_self_correction.py --case compare-10
"""

import argparse
import base64
import importlib.metadata
import json
import subprocess
import time
import urllib.request
from pathlib import Path

from openai import OpenAI


def revision(root):
    result = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
    )
    return result.stdout.strip() if result.returncode == 0 else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:30181/v1")
    parser.add_argument("--model", default="sensenova-u1.6-vqa")
    parser.add_argument(
        "--official-repo", type=Path, default=Path("/workspace/SenseNova-U1")
    )
    parser.add_argument("--case", action="append", dest="cases")
    parser.add_argument("--task", choices=("generate", "edit", "all"), default="all")
    parser.add_argument("--size", default="1024x1024")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--enable-cache-dit",
        action="store_true",
        help="Accelerate each image's diffusion and verify the server mounted Cache-DiT.",
    )
    parser.add_argument(
        "--require-npu-fia",
        action="store_true",
        help="Require the server to prepare NPU FIA buffers for every generated image.",
    )
    parser.add_argument(
        "--max-correction-rounds", type=int, choices=(0, 1, 2), default=2
    )
    parser.add_argument(
        "--baseline",
        action="store_true",
        help="Also save the same interleave path's first draft",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/workspace/outputs/sensenova-self-correction-official"),
    )
    args = parser.parse_args()
    run = args.output_dir / time.strftime("%Y%m%dT%H%M%S")
    run.mkdir(parents=True, exist_ok=False)
    source = args.official_repo / "examples/interleave/data/prompt&critique.jsonl"
    samples = {}
    for line in source.read_text().splitlines():
        if line.strip():
            sample = json.loads(line)
            if "id" in sample:
                samples[sample["id"]] = sample
    cases = args.cases or ["compare-10"]
    missing = set(cases) - samples.keys()
    if missing:
        parser.error(f"Unknown official case IDs: {sorted(missing)}")
    manifest = {
        "arguments": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "official_repository_revision": revision(args.official_repo),
        "sglang_revision": revision(Path(__file__).resolve().parents[2]),
        "dependencies": {
            name: importlib.metadata.version(name)
            for name in ("openai", "torch", "transformers")
        },
        "note": "Official prompts; requested resolution/seed/steps are this test's settings, not a claim of exact showcase reproduction.",
    }
    (run / "manifest.json").write_text(json.dumps(manifest, indent=2))
    client = OpenAI(
        base_url=args.base_url, api_key="EMPTY", timeout=1800, max_retries=0
    )
    results = []

    def generate(sample, task, rounds, label):
        start = time.perf_counter()
        result = {
            "case": sample["id"],
            "task": task,
            "label": label,
            "validation_scope": "api_and_image_limit_only",
            "quality_assessed": False,
        }
        try:
            kwargs = dict(
                model=args.model,
                size=args.size,
                response_format="b64_json",
                output_format="png",
                extra_body={
                    "self_correction": True,
                    "max_correction_rounds": rounds,
                    "num_inference_steps": args.steps,
                    "guidance_scale": 4.0,
                    "seed": args.seed,
                    "enable_cache_dit": args.enable_cache_dit,
                },
            )
            if task == "generate":
                response = client.images.generate(prompt=sample["prompt"], **kwargs)
            else:
                reference = run / f"{sample['id']}-official-before.webp"
                if not reference.exists():
                    with urllib.request.urlopen(
                        sample["before_image"], timeout=60
                    ) as download:
                        reference.write_bytes(download.read())
                prompt = (
                    "Check this image against the original design requirements below. "
                    "Correct text errors and preserve the layout and unspecified visual attributes.\n\n"
                    + sample["prompt"]
                )
                with reference.open("rb") as image:
                    response = client.images.edit(image=image, prompt=prompt, **kwargs)
            payload = response.model_dump()
            info = (payload.get("metadata") or {}).get("self_correction")
            if info is None:
                raise RuntimeError(
                    "Server returned no self_correction metadata; verify that the updated code is running"
                )
            count = info["generated_images"]
            if not 1 <= count <= rounds + 1 <= 3:
                raise RuntimeError(f"Invalid generated image count: {count}")
            if args.enable_cache_dit and info.get("cache_dit_images") != count:
                raise RuntimeError(
                    "Cache-DiT was not enabled for every generated image: "
                    f"{info.get('cache_dit_images')}/{count}"
                )
            if args.require_npu_fia and info.get("npu_fia_images") != count:
                raise RuntimeError(
                    "NPU FIA was not prepared for every generated image: "
                    f"{info.get('npu_fia_images')}/{count}"
                )
            if len(response.data) != 1:
                raise RuntimeError("Expected exactly one final returned image")
            output = run / f"{sample['id']}-{label}.png"
            output.write_bytes(base64.b64decode(response.data[0].b64_json))
            for item in payload["data"]:
                item.pop("b64_json", None)
            result.update(passed=True, output=str(output), response=payload)
        except Exception as exc:
            result.update(passed=False, error=str(exc))
        result["seconds"] = round(time.perf_counter() - start, 3)
        results.append(result)
        (run / "results.json").write_text(
            json.dumps(results, ensure_ascii=False, indent=2)
        )
        print(json.dumps(result, ensure_ascii=False), flush=True)

    for case in cases:
        sample = samples[case]
        (run / f"{case}-official-source.json").write_text(
            json.dumps(sample, ensure_ascii=False, indent=2)
        )
        if args.task in ("generate", "all"):
            if args.baseline:
                generate(sample, "generate", 0, "first-draft")
            generate(
                sample, "generate", args.max_correction_rounds, "corrected-generation"
            )
        if args.task in ("edit", "all"):
            generate(sample, "edit", args.max_correction_rounds, "corrected-edit")
    failed = sum(not result["passed"] for result in results)
    print(
        f"API CHECKS: {len(results) - failed} passed, {failed} failed; "
        f"image quality has NOT been assessed; artifacts: {run}"
    )
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
