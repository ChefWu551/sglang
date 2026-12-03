# SPDX-License-Identifier: Apache-2.0
"""Self-correction bounds and dispatch; GPU execution is tested separately."""

import importlib.util
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

spec = importlib.util.spec_from_file_location(
    "vqa_test_helpers", Path(__file__).with_name("test_sensenova_u1_vqa.py")
)
helpers = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helpers)
correction_image_limit = helpers.correction_contract.correction_image_limit


class CorrectionBoundsTests(unittest.TestCase):
    def test_total_images_include_the_initial_draft(self):
        for rounds, expected in [(0, 1), (1, 2), (2, 3)]:
            with self.subTest(rounds=rounds):
                self.assertEqual(correction_image_limit(True, rounds), expected)

    def test_reject_invalid_or_excessive_rounds(self):
        for value in (-1, 3, 10, True, 1.0, "2", None):
            with self.subTest(value=value), self.assertRaises(ValueError):
                correction_image_limit(True, value)

    def test_enable_flag_is_a_real_boolean(self):
        for value in ("false", "true", 0, 1, None):
            with self.subTest(value=value), self.assertRaises(ValueError):
                correction_image_limit(value, 1)


class CorrectionStageTests(unittest.TestCase):
    def setUp(self):
        helpers.StageTests.setUp(self)
        self.batch.prompt = "A poster with the exact title VISION TEST"
        self.batch.num_outputs_per_prompt = 1
        self.batch.guidance_scale = 4.0
        self.batch.num_inference_steps = 50
        self.stage._cache_dit_requested = Mock(return_value=False)
        self.options = self.module.SenseNovaU1GenerationOptions(
            self_correction=True, max_correction_rounds=2
        )
        # Tensor normalization already has separate coverage in the native
        # generation tests; retain image identities here to verify selection.
        self.module._denorm_sensenova_output = lambda value: value
        self.images = [[Mock(name=f"image-{i}")] for i in range(3)]
        self.model.interleave_gen = Mock(
            return_value=(
                "<image>Fix the title.<image>Fix a digit.<image>",
                self.images,
                {
                    "finish_reason": "image_limit",
                    "text_tokens": 40,
                    "prompt_tokens": 25,
                },
            )
        )

    def generate(self, images=None):
        return self.stage._forward_self_correction(
            self.batch, self.options, [] if images is None else images, (1024, 1024)
        )

    def test_limit_and_last_image_selection(self):
        output = self.generate()
        kwargs = self.model.interleave_gen.call_args.kwargs
        self.assertEqual(kwargs["max_images"], 3)
        self.assertEqual(kwargs["seed"], 51)
        self.assertEqual(kwargs["system_message"], "official-generation-system")
        self.assertEqual(output.output, [self.images[-1][0].contiguous.return_value])
        self.images[0][0].contiguous.assert_not_called()
        info = output.metadata["self_correction"]
        self.assertEqual(info["generated_images"], 3)
        self.assertEqual(info["correction_rounds_used"], 2)
        self.assertEqual(info["finish_reason"], "image_limit")

    def test_edit_references_are_forwarded_without_extra_generated_slots(self):
        references = [object(), object()]
        self.generate(references)
        kwargs = self.model.interleave_gen.call_args.kwargs
        self.assertIs(kwargs["images"], references)
        self.assertEqual(kwargs["max_images"], 3)

    def test_default_and_zero_rounds(self):
        for rounds in (0, 1):
            with self.subTest(rounds=rounds):
                self.options = self.module.SenseNovaU1GenerationOptions(
                    self_correction=True, max_correction_rounds=rounds
                )
                self.model.interleave_gen.return_value = (
                    "<image>",
                    self.images[:1],
                    {"finish_reason": "stop", "text_tokens": 0, "prompt_tokens": 25},
                )
                self.generate()
                self.assertEqual(
                    self.model.interleave_gen.call_args.kwargs["max_images"], rounds + 1
                )

    def test_model_may_stop_before_the_limit(self):
        self.model.interleave_gen.return_value = (
            "<image>",
            self.images[:1],
            {"finish_reason": "stop", "text_tokens": 0, "prompt_tokens": 25},
        )
        info = self.generate().metadata["self_correction"]
        self.assertEqual(info["generated_images"], 1)
        self.assertEqual(info["correction_rounds_used"], 0)
        self.assertEqual(info["finish_reason"], "stop")

    def test_no_image_is_an_error(self):
        self.model.interleave_gen.return_value = ("No image", [], {})
        with self.assertRaisesRegex(RuntimeError, "no image"):
            self.generate()

    def test_excessive_output_is_an_error(self):
        self.model.interleave_gen.return_value = ("", self.images * 2, {})
        with self.assertRaisesRegex(RuntimeError, "image limit"):
            self.generate()

    def test_explicit_cache_request_is_not_silently_disabled(self):
        self.stage._cache_dit_requested.return_value = True
        with self.assertRaisesRegex(ValueError, "Cache-DiT"):
            self.generate()
        self.model.interleave_gen.assert_not_called()
        self.stage._unmount_cache_dit.assert_not_called()

    def test_negative_prompt_is_not_silently_ignored(self):
        self.batch.negative_prompt = "blur"
        with self.assertRaisesRegex(ValueError, "negative_prompt"):
            self.generate()
        self.model.interleave_gen.assert_not_called()

    def test_sp_is_rejected(self):
        self.group.world_size = 2
        with self.assertRaisesRegex(ValueError, "sp_degree"):
            self.generate()
        self.model.interleave_gen.assert_not_called()

    def test_batched_prompts_are_rejected(self):
        self.batch.prompt = ["one", "two"]
        with self.assertRaisesRegex(ValueError, "one prompt"):
            self.generate()
        self.model.interleave_gen.assert_not_called()


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires runtime dependencies")
class CorrectionLoopTests(unittest.TestCase):
    def test_native_loop_stops_without_reviewing_the_last_image(self):
        import torch

        from sglang.multimodal_gen.runtime.models.sensenova_u1.neo_unify import (
            modeling_neo_chat as native,
        )

        for limit in (1, 2, 3):
            with self.subTest(limit=limit):
                cache = SimpleNamespace(get_seq_length=lambda: 1)
                outputs = SimpleNamespace(
                    logits=torch.tensor([[[0.0, 1.0, 0.0, 0.0]]]), past_key_values=cache
                )
                language_model = Mock(return_value=outputs)
                language_model.model = SimpleNamespace(current_index=0)
                language_model.get_input_embeddings.return_value = lambda ids: (
                    torch.zeros(1, ids.shape[-1], 4)
                )
                model = SimpleNamespace(
                    device=torch.device("cpu"),
                    config=SimpleNamespace(),
                    patch_size=16,
                    downsample_ratio=0.5,
                    template="unused",
                    system_message="",
                    language_model=language_model,
                    noise_scale=1.0,
                    noise_scale_mode="fixed",
                    noise_scale_max_value=3.0,
                    _build_it2i_inputs=lambda *a: (
                        torch.zeros(1, 1, 4),
                        torch.zeros(3, 1, dtype=torch.long),
                        None,
                    ),
                    _build_t2i_query=lambda *a, **kw: "prompt",
                    _build_t2i_image_indexes=lambda *a, **kw: torch.zeros(
                        3, 1, dtype=torch.long
                    ),
                    extract_feature=Mock(return_value=torch.zeros(1, 4)),
                )
                tokenizer = SimpleNamespace(
                    convert_tokens_to_ids=lambda token: {
                        "<img>": 1,
                        "<IMG_CONTEXT>": 2,
                        "<end>": 3,
                        "</img>": 0,
                    }[token]
                )
                template = SimpleNamespace(
                    roles=["user", "assistant"],
                    sep="<end>",
                    system_message="",
                    append_message=Mock(),
                    get_prompt=lambda: "prompt",
                )
                with (
                    patch.object(native, "_sp_world_size", return_value=1),
                    patch.object(native, "get_conv_template", return_value=template),
                    patch.object(native, "prepare_flash_kv_cache"),
                    patch.object(native, "clear_flash_kv_cache"),
                ):
                    # A zero-step flow avoids neural computation but exercises
                    # the native loop with a model that always requests <img>.
                    _, images, info = native.NEOChatModel.interleave_gen(
                        model,
                        tokenizer,
                        "poster",
                        image_size=(32, 32),
                        num_steps=0,
                        enable_timestep_shift=False,
                        max_images=limit,
                        return_generation_info=True,
                    )
                self.assertEqual(len(images), limit)
                self.assertEqual(info["finish_reason"], "image_limit")
                self.assertEqual(model.extract_feature.call_count, limit - 1)


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires runtime dependencies")
class CorrectionRequestTests(unittest.TestCase):
    def setUp(self):
        from starlette.datastructures import FormData

        from sglang.multimodal_gen.configs.sample.sensenova_u1 import (
            SenseNovaU1SamplingParams,
        )
        from sglang.multimodal_gen.runtime.entrypoints.openai import image_api

        self.params_cls = SenseNovaU1SamplingParams
        self.api = image_api
        self.form = FormData

    def test_generation_json_controls(self):
        from sglang.multimodal_gen.runtime.entrypoints.openai.protocol import (
            ImageGenerationsRequest,
        )

        request = ImageGenerationsRequest(
            prompt="poster", self_correction=True, max_correction_rounds=2
        )
        kwargs = self.api._image_request_model_kwargs(request, self.params_cls)
        params = self.params_cls(**kwargs)
        self.assertTrue(params.self_correction)
        self.assertEqual(params.max_correction_rounds, 2)

    def test_multipart_controls(self):
        for enabled in ("true", "True"):
            kwargs = self.api._image_edit_model_kwargs(
                self.form(
                    [
                        ("self_correction", enabled),
                        ("max_correction_rounds", "2"),
                    ]
                ),
                self.params_cls,
            )
            self.assertEqual(
                kwargs, {"self_correction": True, "max_correction_rounds": 2}
            )

    def test_multipart_nested_extra_body(self):
        kwargs = self.api._image_edit_model_kwargs(
            self.form(
                [
                    (
                        "extra_body",
                        json.dumps(
                            {"self_correction": True, "max_correction_rounds": 1}
                        ),
                    ),
                ]
            ),
            self.params_cls,
        )
        self.assertEqual(kwargs, {"self_correction": True, "max_correction_rounds": 1})

    def test_multipart_cache_override_reaches_sampling_params(self):
        for fields in (
            [("enable_cache_dit", "false")],
            [("extra_body", json.dumps({"enable_cache_dit": False}))],
            [
                ("enable_cache_dit", "false"),
                ("extra_body", json.dumps({"enable_cache_dit": True})),
            ],
        ):
            kwargs = self.api._image_edit_model_kwargs(
                self.form(fields), self.params_cls
            )
            self.assertIs(kwargs["enable_cache_dit"], False)
            params = self.params_cls(self_correction=True, **kwargs)
            self.assertIs(params.enable_cache_dit, False)

    def test_multipart_cache_parameters(self):
        parameters = {"Fn_compute_blocks": 1}
        kwargs = self.api._image_edit_model_kwargs(
            self.form([("cache_dit_params", json.dumps(parameters))]), self.params_cls
        )
        self.assertEqual(kwargs["cache_dit_params"], parameters)

    def test_malformed_nested_parameters_are_rejected(self):
        from fastapi import HTTPException

        for value in ("not JSON", "[]", "null"):
            with self.subTest(value=value), self.assertRaises(HTTPException):
                self.api._image_edit_model_kwargs(
                    self.form([("extra_body", value)]), self.params_cls
                )

    def test_invalid_cache_parameter_types_are_rejected(self):
        from fastapi import HTTPException

        for name, value in (("enable_cache_dit", "1"), ("cache_dit_params", "[]")):
            with self.subTest(name=name), self.assertRaises(HTTPException):
                self.api._image_edit_model_kwargs(
                    self.form([(name, value)]), self.params_cls
                )

    def test_other_models_string_options_are_preserved(self):
        from sglang.multimodal_gen.configs.sample.ideogram import (
            Ideogram4SamplingParams,
        )

        kwargs = self.api._image_edit_model_kwargs(
            self.form([("preset", "V4_QUALITY_48")]), Ideogram4SamplingParams
        )
        self.assertEqual(kwargs, {"preset": "V4_QUALITY_48"})

    def test_duplicate_multipart_control(self):
        from fastapi import HTTPException

        with self.assertRaises(HTTPException):
            self.api._image_edit_model_kwargs(
                self.form(
                    [
                        ("max_correction_rounds", "1"),
                        ("max_correction_rounds", "2"),
                    ]
                ),
                self.params_cls,
            )

    def test_invalid_combinations(self):
        for kwargs in (
            {"max_correction_rounds": 3},
            {"negative_prompt": "blur"},
            {"enable_cache_dit": True},
            {"cfg_norm": "cfg_zero_star"},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.params_cls(self_correction=True, **kwargs)

    def test_dynamic_batching_excludes_correction_requests(self):
        from sglang.multimodal_gen.configs.pipeline_configs.sensenova_u1 import (
            SenseNovaU1PipelineConfig,
        )

        config = SenseNovaU1PipelineConfig()
        for enabled in (False, True):
            batch = SimpleNamespace(
                sampling_params=self.params_cls(self_correction=enabled)
            )
            self.assertEqual(
                config.supports_dynamic_batching_for_request(batch), not enabled
            )


if __name__ == "__main__":
    unittest.main()
