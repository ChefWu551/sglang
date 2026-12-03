# SPDX-License-Identifier: Apache-2.0
"""CPU-only request tests; runnable without installing the model dependencies.

python3 python/sglang/multimodal_gen/test/unit/test_sensenova_u1_vqa.py
"""

import asyncio
import importlib.util
import json
import sys
import types
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

PACKAGE = Path(__file__).resolve().parents[2]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {name: module}):
        spec.loader.exec_module(module)
    return module


contract = load_module(
    "sensenova_vqa_contract", PACKAGE / "configs/sensenova_u1_vqa.py"
)
correction_contract = load_module(
    "sensenova_correction_contract", PACKAGE / "configs/sensenova_u1_correction.py"
)


def request_payload(**kwargs):
    return {
        "model": "SenseNova",
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64,AAAA"},
                    },
                    {"type": "text", "text": "Read this poster."},
                ],
            }
        ],
        **kwargs,
    }


class ContractTests(unittest.TestCase):
    def test_official_greedy_defaults(self):
        result = contract.lower_vqa_request(request_payload())
        self.assertEqual(
            result["generation_config"], {"max_new_tokens": 1024, "do_sample": False}
        )
        self.assertEqual(result["question"], "<image>\nRead this poster.")
        self.assertIsNone(result["system_message"])

    def test_openai_limit_precedence(self):
        config = contract.lower_vqa_request(
            request_payload(max_tokens=12, max_completion_tokens=25)
        )["generation_config"]
        self.assertEqual(config["max_new_tokens"], 25)
        self.assertEqual(
            contract.lower_vqa_request(request_payload(max_tokens=12))[
                "generation_config"
            ]["max_new_tokens"],
            12,
        )

    def test_sampling_conversion(self):
        config = contract.lower_vqa_request(
            request_payload(
                temperature=0.4, top_p=0.8, top_k=-1, repetition_penalty=1.1
            )
        )["generation_config"]
        self.assertEqual(
            config,
            {
                "max_new_tokens": 1024,
                "do_sample": True,
                "temperature": 0.4,
                "top_p": 0.8,
                "top_k": 0,
                "repetition_penalty": 1.1,
            },
        )
        greedy = contract.lower_vqa_request(request_payload(temperature=0, top_p=0.8))[
            "generation_config"
        ]
        self.assertEqual(greedy, {"max_new_tokens": 1024, "do_sample": False})

    def test_sampling_with_only_top_p_uses_official_temperature(self):
        config = contract.lower_vqa_request(request_payload(top_p=0.8))[
            "generation_config"
        ]
        self.assertTrue(config["do_sample"])
        self.assertEqual(config["temperature"], 0.7)

    def test_history_keeps_image_order_and_system(self):
        payload = request_payload()
        first = payload["messages"][0]
        payload["messages"] = [
            {"role": "system", "content": "Be precise."},
            first,
            {"role": "assistant", "content": "It is a poster."},
            {"role": "user", "content": "What is the title?"},
        ]
        result = contract.lower_vqa_request(payload)
        self.assertEqual(result["system_message"], "Be precise.")
        self.assertEqual(
            result["history"], [("<image>\nRead this poster.", "It is a poster.")]
        )
        self.assertEqual(result["question"], "What is the title?")
        self.assertEqual(len(result["images"]), 1)

    def test_multiple_images_preserve_positions(self):
        payload = request_payload()
        payload["messages"][0]["content"].append(
            {"type": "image_url", "image_url": {"url": "https://example.com/two.png"}}
        )
        result = contract.lower_vqa_request(payload)
        self.assertTrue(result["question"].endswith("\n<image>"))
        self.assertEqual(result["images"][-1], "https://example.com/two.png")

    def test_stop_and_seed(self):
        result = contract.lower_vqa_request(request_payload(stop="END", seed=42))
        self.assertEqual(result["generation_config"]["stop_strings"], ["END"])
        self.assertEqual(result["seed"], 42)

    def test_unsupported_options_fail_instead_of_being_ignored(self):
        for options in (
            {"stream": True},
            {"n": 2},
            {"tools": []},
            {"frequency_penalty": 1},
            {"response_format": {"type": "json_object"}},
            {"unknown": True},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                contract.lower_vqa_request(request_payload(**options))

    def test_invalid_numeric_values(self):
        for options in (
            {"max_tokens": 0},
            {"max_completion_tokens": -1},
            {"temperature": -1},
            {"temperature": float("nan")},
            {"top_p": 0},
            {"top_p": 1.1},
            {"top_k": 0},
            {"top_k": -2},
            {"repetition_penalty": 0},
            {"seed": -1},
            {"max_tokens": True},
            {"stop": [""]},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                contract.lower_vqa_request(request_payload(**options))

    def test_reject_detail_that_has_no_native_equivalent(self):
        payload = request_payload()
        payload["messages"][0]["content"][0]["image_url"]["detail"] = "low"
        with self.assertRaisesRegex(ValueError, "detail=auto"):
            contract.lower_vqa_request(payload)

    def test_reject_unsupported_messages(self):
        for messages in (
            [],
            [{"role": "user", "content": "no image"}],
            [{"role": "assistant", "content": "answer first"}],
            request_payload()["messages"]
            + [{"role": "assistant", "content": "answer"}],
            [{"role": "user", "content": "<IMG_CONTEXT>"}],
        ):
            with self.subTest(messages=messages), self.assertRaises(ValueError):
                contract.lower_vqa_request(request_payload(messages=messages))


class HTTPError(Exception):
    def __init__(self, status_code, detail):
        self.status_code = status_code
        self.detail = detail


def module_stub(**attrs):
    module = types.ModuleType("stub")
    module.__dict__.update(attrs)
    return module


class EndpointTests(unittest.TestCase):
    def setUp(self):
        self.config_type = type("SenseNovaU1PipelineConfig", (), {})
        self.server = types.SimpleNamespace(
            pipeline_config=self.config_type(),
            sp_degree=1,
            model_path="SenseNova",
            served_model_name="poster",
        )
        self.forward = AsyncMock(
            return_value=types.SimpleNamespace(
                error=None,
                chat_output={"text": "Title", "finish_reason": "stop"},
                usage={"prompt_tokens": 20, "completion_tokens": 2, "total_tokens": 22},
            )
        )
        self.sampling = types.SimpleNamespace()

        def build(*args, **kwargs):
            self.sampling.__dict__.update(kwargs)
            return self.sampling

        self.build = Mock(side_effect=build)
        self.prepare = Mock(
            side_effect=lambda *a, **kw: types.SimpleNamespace(
                extra={contract.VQA_EXTRA_KEY: a[1].vqa_request}
            )
        )
        router = types.SimpleNamespace(post=lambda *a, **kw: lambda fn: fn)
        prefix = "sglang.multimodal_gen."
        stubs = {
            "fastapi": module_stub(
                APIRouter=lambda **kw: router, HTTPException=HTTPError, Request=object
            ),
            prefix + "configs.pipeline_configs.sensenova_u1": module_stub(
                SenseNovaU1PipelineConfig=self.config_type
            ),
            prefix + "configs.sample.sampling_params": module_stub(
                generate_request_id=lambda: "request-1"
            ),
            prefix + "configs.sensenova_u1_vqa": contract,
            prefix + "configs.sensenova_u1_correction": correction_contract,
            prefix + "runtime.entrypoints.openai.utils": module_stub(
                build_sampling_params=self.build,
                resolve_sampling_params_cls=lambda server: (
                    types.SimpleNamespace(
                        lower_chat_request=lambda payload, args: (
                            contract.lower_vqa_sampling_kwargs(payload, args.sp_degree)
                        )
                    )
                    if isinstance(server.pipeline_config, self.config_type)
                    else object
                ),
            ),
            prefix + "runtime.entrypoints.utils": module_stub(
                prepare_request=self.prepare
            ),
            prefix + "runtime.scheduler_client": module_stub(
                async_scheduler_client=types.SimpleNamespace(forward=self.forward)
            ),
            "sglang.srt.entrypoints.openai.protocol": module_stub(
                ChatCompletionRequest=object, ChatCompletionResponse=object
            ),
            "sglang.srt.observability.trace": module_stub(
                extract_trace_headers=lambda headers: {}
            ),
        }
        with patch.dict(sys.modules, stubs):
            self.api = load_module(
                "sensenova_chat_api", PACKAGE / "runtime/entrypoints/openai/chat_api.py"
            )

    def call(self, payload):
        raw = types.SimpleNamespace(
            app=types.SimpleNamespace(
                state=types.SimpleNamespace(server_args=self.server)
            ),
            headers={},
            # The shared schema mutates FastAPI's cached JSON before dispatch.
            json=AsyncMock(return_value={**payload, "tool_choice": "none"}),
            body=AsyncMock(return_value=json.dumps(payload).encode()),
        )
        return asyncio.run(self.api.chat_completions(object(), raw))

    def test_request_dispatch_and_openai_response(self):
        response = self.call(request_payload(model="poster", temperature=0))
        self.assertEqual(response["object"], "chat.completion")
        self.assertEqual(response["model"], "poster")
        self.assertEqual(
            response["choices"][0]["message"], {"role": "assistant", "content": "Title"}
        )
        self.assertEqual(response["usage"]["total_tokens"], 22)
        self.assertFalse(self.build.call_args.kwargs["save_output"])
        batch = self.forward.call_args.args[0]
        self.assertEqual(
            batch.extra[contract.VQA_EXTRA_KEY]["generation_config"]["do_sample"], False
        )

    def test_explicit_tool_choice_is_not_silently_ignored(self):
        with self.assertRaises(HTTPError) as error:
            self.call(request_payload(tool_choice="required"))
        self.assertEqual(error.exception.status_code, 400)
        self.forward.assert_not_called()

    def test_reject_sp_before_dispatch(self):
        self.server.sp_degree = 2
        with self.assertRaises(HTTPError) as error:
            self.call(request_payload())
        self.assertEqual(error.exception.status_code, 400)
        self.forward.assert_not_called()

    def test_reject_wrong_model(self):
        with self.assertRaises(HTTPError) as error:
            self.call(request_payload(model="another-model"))
        self.assertEqual(error.exception.status_code, 404)
        self.forward.assert_not_called()

    def test_reject_other_pipelines(self):
        self.server.pipeline_config = object()
        with self.assertRaises(HTTPError) as error:
            self.call(request_payload())
        self.assertEqual(error.exception.status_code, 400)
        self.forward.assert_not_called()

    def test_worker_failure(self):
        self.forward.return_value.error = "inference failed"
        with self.assertRaises(HTTPError) as error:
            self.call(request_payload())
        self.assertEqual(error.exception.status_code, 500)

    def test_missing_worker_text_is_an_error(self):
        self.forward.return_value.chat_output = None
        with self.assertRaises(HTTPError):
            self.call(request_payload())


class StageTests(unittest.TestCase):
    def setUp(self):
        prefix = "sglang.multimodal_gen."
        self.group = types.SimpleNamespace(world_size=1)
        self.random = types.SimpleNamespace(
            fork_rng=Mock(side_effect=lambda **kw: nullcontext()),
            default_generator=types.SimpleNamespace(manual_seed=Mock()),
        )
        fake_torch = module_stub(
            inference_mode=lambda: lambda fn: fn,
            cat=lambda values: tuple(values),
            random=self.random,
        )
        constants = dict(
            DEFAULT_CFG_INTERVAL=(0.0, 1.0),
            DEFAULT_CFG_NORM="none",
            DEFAULT_ENABLE_TIMESTEP_SHIFT=True,
            DEFAULT_T_EPS=0.02,
            DEFAULT_THINK_MODE=False,
            DEFAULT_TIMESTEP_SHIFT=3.0,
            MIN_INPUT_MAX_PIXELS=262144,
            RESOLUTION_ALIGNMENT=32,
            SENSENOVA_U1_REQUEST_EXTRA_KEY="sensenova_u1",
            SenseNovaGuidanceProfile=object,
            _flatten_rgba_to_rgb=lambda x: x,
            derive_guidance_profile=Mock(),
            has_sensenova_u1_explicit_size=Mock(),
            resolve_sensenova_u1_edit_auto_size=Mock(),
        )
        self.native_load = Mock(
            side_effect=lambda image: (Mock(name="pixels"), Mock(name="grid"))
        )
        self.image_load = Mock(side_effect=lambda image, **kw: image)
        stubs = {
            "torch": fake_torch,
            "PIL": module_stub(Image=object),
            "sglang.multimodal_gen": module_stub(envs=types.SimpleNamespace()),
            prefix + "configs.sensenova_u1": module_stub(**constants),
            prefix + "configs.sensenova_u1_vqa": contract,
            prefix + "configs.sensenova_u1_correction": correction_contract,
            prefix + "runtime.disaggregation.roles": module_stub(RoleType=object),
            prefix + "runtime.distributed": module_stub(
                get_sp_group=lambda: self.group, get_tp_group=Mock()
            ),
            prefix + "runtime.managers.forward_context": module_stub(
                set_forward_context=lambda **kw: nullcontext()
            ),
            prefix + "runtime.models.sensenova_u1.neo_unify.utils": module_stub(
                load_image_native=self.native_load,
                smart_resize=Mock(),
                SYSTEM_MESSAGE_FOR_GEN="official-generation-system",
            ),
            prefix + "runtime.pipelines_core.schedule_batch": module_stub(
                OutputBatch=types.SimpleNamespace, Req=object
            ),
            prefix + "runtime.pipelines_core.stages.base": module_stub(
                PipelineStage=object
            ),
            prefix + "runtime.server_args": module_stub(ServerArgs=object),
            prefix + "runtime.utils.logging_utils": module_stub(
                init_logger=lambda name: Mock()
            ),
            prefix + "runtime.utils.vision": module_stub(load_image=self.image_load),
        }
        with patch.dict(sys.modules, stubs):
            self.module = load_module(
                "sensenova_generation_stage",
                PACKAGE
                / "runtime/pipelines_core/stages/model_specific_stages/sensenova_u1/stages/generation.py",
            )
        self.model = types.SimpleNamespace(
            device=types.SimpleNamespace(type="cpu", index=None),
            dtype="bf16",
            chat=Mock(
                return_value=(
                    "Title",
                    [],
                    {
                        "prompt_tokens": 24,
                        "completion_tokens": 3,
                        "finish_reason": "length",
                    },
                )
            ),
        )
        self.tokenizer = object()
        self.stage = self.module.SenseNovaU1GenerationStage(self.model, self.tokenizer)
        self.stage._unmount_cache_dit = Mock()
        self.batch = types.SimpleNamespace(
            extra={
                contract.VQA_EXTRA_KEY: contract.lower_vqa_request(request_payload())
            },
            seeds=[51],
            metrics=object(),
        )

    def test_native_vqa_dispatch_and_text_transport(self):
        output = self.stage.forward(self.batch, object())
        self.stage._unmount_cache_dit.assert_called_once()
        self.native_load.assert_called_once_with("data:image/png;base64,AAAA")
        kwargs = self.model.chat.call_args.kwargs
        self.assertTrue(kwargs["return_generation_info"])
        self.assertEqual(kwargs["history"], [])
        self.assertIsNone(kwargs["system_message"])
        self.assertEqual(
            output.chat_output, {"text": "Title", "finish_reason": "length"}
        )
        self.assertEqual(
            output.usage,
            {"prompt_tokens": 24, "completion_tokens": 3, "total_tokens": 27},
        )
        self.assertFalse(hasattr(output, "output"))
        self.random.default_generator.manual_seed.assert_called_once_with(51)

    def test_stop_criteria_receive_the_tokenizer(self):
        self.batch.extra[contract.VQA_EXTRA_KEY] = contract.lower_vqa_request(
            request_payload(stop="END", seed=42)
        )
        self.stage.forward(self.batch, object())
        config = self.model.chat.call_args.args[3]
        self.assertIs(config["tokenizer"], self.tokenizer)
        self.random.default_generator.manual_seed.assert_called_once_with(42)
        self.assertNotIn(
            "tokenizer", self.batch.extra[contract.VQA_EXTRA_KEY]["generation_config"]
        )

    def test_sp_guard_precedes_model_work(self):
        self.group.world_size = 2
        with self.assertRaisesRegex(ValueError, "sp_degree=1"):
            self.stage.forward(self.batch, object())
        self.model.chat.assert_not_called()
        self.native_load.assert_not_called()

    def test_rng_context_exits_when_inference_fails(self):
        ctx = unittest.mock.MagicMock()
        self.random.fork_rng.side_effect = None
        self.random.fork_rng.return_value = ctx
        self.model.chat.side_effect = RuntimeError("failed")
        with self.assertRaises(RuntimeError):
            self.stage.forward(self.batch, object())
        ctx.__exit__.assert_called_once()


if __name__ == "__main__":
    unittest.main()
