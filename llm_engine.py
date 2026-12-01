
import os

os.environ["TORCHAO_FORCE_SKIP_LOADING_SO_FILES"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import time
import threading
import torch

from pathlib import Path
from transformers import AutoTokenizer

from executorch.extension.llm.runner._llm_runner import (
    TextLLMRunner,
    GenerationConfig
)


BASE_DIR = Path(__file__).resolve().parent

MODEL_DIR = BASE_DIR / "models" / "llm_quantized_v2"

MAX_CONTEXT_LENGTH = 1024

DEFAULT_MAX_NEW_TOKENS = 96


class LLMEngine:

    def __init__(self):

        self.lock = threading.RLock()

        self.model_loaded = False

        self.tokenizer = None

        self.runner = None

        self.last_generation_time = None

        self.last_stats = None

        self.load_model()

    # ==============================================
    # LOAD QUANTIZED MODEL
    # ==============================================

    def load_model(self):

        model_path = MODEL_DIR / "model.pte"

        tokenizer_path = MODEL_DIR / "tokenizer.json"

        if not model_path.exists():

            raise FileNotFoundError(model_path)

        if not tokenizer_path.exists():

            raise FileNotFoundError(tokenizer_path)

        print("[LLM] Loading quantized Qwen model...")

        start = time.perf_counter()

        self.tokenizer = AutoTokenizer.from_pretrained(
            str(MODEL_DIR),
            local_files_only=True
        )

        self.runner = TextLLMRunner(
            model_path=str(model_path),
            tokenizer_path=str(tokenizer_path)
        )

        self.model_loaded = True

        print("[LLM] Native runner initialized")

        print(
            "[LLM] Initialization time:",
            round(time.perf_counter() - start, 2),
            "seconds"
        )

    # ==============================================
    # TOKEN UTILITIES
    # ==============================================

    def count_tokens(self, text):

        return len(
            self.tokenizer.encode(
                text,
                add_special_tokens=False
            )
        )

    def truncate_text(self, text, max_tokens):

        token_ids = self.tokenizer.encode(
            text,
            add_special_tokens=False
        )

        return self.tokenizer.decode(
            token_ids[:max(0, int(max_tokens))],
            skip_special_tokens=True
        )

    # ==============================================
    # QWEN CHAT PROMPT
    # ==============================================

    def build_prompt(self, system_prompt, user_prompt):

        messages = [
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ]

        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

    # ==============================================
    # GENERATE RESPONSE
    # ==============================================

    def generate(
        self,
        user_prompt,
        system_prompt=None,
        max_new_tokens=DEFAULT_MAX_NEW_TOKENS
    ):

        if system_prompt is None:

            system_prompt = (
                "You are FactoryMind AI, an offline "
                "industrial quality and maintenance assistant. "
                "Be concise and factual. "
                "Do not invent measurements, machine faults, "
                "maintenance procedures or safety thresholds."
            )

        max_new_tokens = max(
            1, min(int(max_new_tokens), 256)
        )

        with self.lock:

            prompt = self.build_prompt(
                system_prompt,
                user_prompt
            )

            prompt_tokens = self.count_tokens(prompt)

            # Reserve additional context space.

            context_budget = (
                MAX_CONTEXT_LENGTH
                - max_new_tokens
                - 8
            )

            if prompt_tokens > context_budget:

                raise ValueError(
                    f"Prompt contains {prompt_tokens} tokens. "
                    f"Maximum allowed: {context_budget}. "
                    "Reduce the supplied context."
                )

            generated_tokens = []

            self.last_stats = None

            def on_token(token):

                generated_tokens.append(token)

            def on_stats(stats):

                self.last_stats = stats.to_json_string()

            sequence_length = min(
                MAX_CONTEXT_LENGTH,
                max(
                    128,
                    prompt_tokens + max_new_tokens + 8
                )
            )

            config = GenerationConfig(
                echo=False,
                max_new_tokens=max_new_tokens,
                seq_len=sequence_length,
                temperature=0.0,
                num_bos=0,
                num_eos=0
            )

            print(
                f"[LLM] Prompt tokens: {prompt_tokens}"
            )

            print(
                f"[LLM] Maximum new tokens: "
                f"{max_new_tokens}"
            )

            # Clear previous generation state.

            self.runner.reset()

            start = time.perf_counter()

            self.runner.generate(
                prompt=prompt,
                config=config,
                token_callback=on_token,
                stats_callback=on_stats
            )

            self.last_generation_time = (
                time.perf_counter() - start
            )

            response = "".join(generated_tokens)

            # Remove generated special tokens and
            # unintended additional chat turns.

            for marker in [
                "<|im_end|>",
                "<|endoftext|>",
                "<|im_start|>"
            ]:

                response = response.split(
                    marker, 1
                )[0]

            response = response.strip()

            if not response:

                raise RuntimeError(
                    "LLM returned an empty response"
                )

            print(
                "\n[LLM] Generation completed in",
                round(self.last_generation_time, 2),
                "seconds"
            )

            return response


# ==================================================
# SHARED LLM ENGINE
# ==================================================

_engine = None

_engine_lock = threading.Lock()


def get_llm_engine():

    global _engine

    with _engine_lock:

        if _engine is None:

            _engine = LLMEngine()

        return _engine


# ==================================================
# STANDALONE TEST
# ==================================================

if __name__ == "__main__":

    torch.set_num_threads(2)

    engine = get_llm_engine()

    answer = engine.generate(
        user_prompt=(
            "What is quality inspection? "
            "Answer in one sentence."
        ),
        max_new_tokens=32
    )

    print("\n" + "=" * 60)

    print("GENERATED RESPONSE:")

    print(answer)

    print("\nGeneration time:")

    print(engine.last_generation_time)

    print("\nSUCCESS: LLM engine working")
