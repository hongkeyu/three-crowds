"""Unit tests for the registry: Arena name mapping + text mention extraction."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from threecrowds.common import REGISTRY_YAML  # noqa: E402
from threecrowds.registry import ModelRegistry, normalize, version_key  # noqa: E402


@pytest.fixture(scope="module")
def reg():
    return ModelRegistry.from_yaml(REGISTRY_YAML)


# ---------------------------------------------------------------- names
def test_normalize():
    assert normalize("GPT-4o (2024-05-13)") == "gpt-4o-2024-05-13"
    assert normalize("Claude 3.7 Sonnet (Thinking 32K, 20250219)") == "claude-3.7-sonnet-thinking-32k-20250219"


def test_display_and_slug_names_collide():
    assert version_key("Claude 3.5 Sonnet (20240620)") == version_key("claude-3-5-sonnet-20240620")
    assert version_key("o1 (2024-12-17)") == version_key("o1-2024-12-17")


@pytest.mark.parametrize("name, org, family", [
    ("gpt-4o-2024-05-13", "openai", "gpt-4o"),
    ("chatgpt-4o-latest", "openai", "gpt-4o"),
    ("gpt-4-0613", "openai", "gpt-4"),
    ("gpt-4-1106-preview", "openai", "gpt-4-turbo"),
    ("Claude 3.5 Sonnet (20240620)", "anthropic", "claude-3.5"),
    ("claude-3-opus-20240229", "anthropic", "claude-3"),
    ("claude-opus-4-1-20250805", "anthropic", "claude-4"),
    ("gemma-2b-it", "google", "gemma-1"),
    ("gemma-2-9b-it", "google", "gemma-2"),
    ("llama-3.1-nemotron-70b-instruct", "nvidia", "nemotron"),   # org decides, not the name
    ("llama-3.1-70b-instruct", "meta", "llama-3.x"),
    ("wizardlm-70b", "microsoft", None),                          # out of scope on purpose
])
def test_family_of_arena(reg, name, org, family):
    assert reg.family_of_arena(name, org) == family


# ---------------------------------------------------------------- text
@pytest.mark.parametrize("text, families", [
    ("We compare GPT-4 and GPT-4o on math.", {"gpt-4", "gpt-4o"}),
    ("GPT-4-Turbo outperforms", {"gpt-4-turbo"}),
    ("results for GPT-4.1 mini", {"gpt-4.1"}),
    ("evaluated with ChatGPT-4o", {"gpt-4o"}),
    ("Claude-3-5-Sonnet and Claude 3 Opus", {"claude-3.5", "claude-3"}),
    ("Claude Sonnet 4.5 achieves", {"claude-4"}),
    ("LLaMA-2-7B fine-tuned", {"llama-2"}),
    ("Llama-3-8B-Instruct and Llama3-70B", {"llama-3"}),
    ("Llama 3.1 70B", {"llama-3.x"}),
    ("LLaMA-v1 and LLaMA-v2", {"llama-1", "llama-2"}),
    ("Qwen2.5-7B-Instruct and Qwen3-8B", {"qwen2.5", "qwen3"}),
    ("DeepSeek-R1 distilled", {"deepseek-r1"}),
    ("GLM-4.5 agentic", {"glm-4.5"}),
    ("the phi coefficient and Phi-3-mini", {"phi-3"}),
    ("OpenAI o1-preview reasons", {"o-series"}),
    ("Gemini 1.5 Pro long context", {"gemini-1.5"}),
    ("Gemma-2-9B", {"gemma-2"}),
    ("Grok-4 and Kimi-K2", {"grok-4", "kimi-k2"}),
    # regressions found by the labelling round (v1 misses)
    ("baselines GPT 3.5 and GPT 4", {"gpt-3.5", "gpt-4"}),
    ("we use GPT 5.4 Mini", {"gpt-5"}),
    ("using ChatGPT-4.0", {"gpt-4"}),
    ("Gemini~2.5 Flash", {"gemini-2.5"}),
    ("DeepSeek-v2.5 and DeepSeek-v3", {"deepseek-v1v2", "deepseek-v3"}),
    ("DeepSeek 3.2 and DeepSeek's R1", {"deepseek-v3", "deepseek-r1"}),
    ("an R1-Distill 8B model", {"deepseek-r1"}),
    ("Claude AI (Sonnet 3.5) and Opus 4.7", {"claude-3.5", "claude-4"}),
    ("Mistral NeMo 12B", {"mistral-open"}),
    ("Qwen-72B-Instruct", set()),
])
def test_family_mentions(reg, text, families):
    assert reg.find_mentions(text).families == families


@pytest.mark.parametrize("text", [
    "a GLM with logit link",                                  # generalized linear model
    "a minimax optimization problem",                         # game theory
    "the llama and alpaca populations of the Andes",           # animals (lowercase)
    "information theory since Claude Shannon",                # person
    "combined with Gemini (Bootle et al., Eurocrypt 2022)",   # crypto protocol
    "the Gemini Observatory telescope",                       # astronomy
    "labs such as DeepMind and OpenAI",                       # company, not a model
])
def test_false_positives_rejected(reg, text):
    assert not reg.find_mentions(text)


def test_brand_only_mention(reg):
    m = reg.find_mentions("We prompt Claude to rate the answers.")
    assert m.brands == {"anthropic"} and m.families == frozenset()


# ---------------------------------------------------------------- cross-check cases
# Edge cases collected while building a second, independent pipeline (O. Wang).
@pytest.mark.parametrize("name, org, family", [
    ("o3-2025-04-16", "openai", "o-series"),
    ("gpt-oss-120b", "openai", "gpt-oss"),                # open-weight line, own family
    ("gemini-2.5-pro", "google", "gemini-2.5"),
    ("gemma-3-27b-it", "google", "gemma-3"),
    ("gemma-2-9b-it-simpo", "princeton", None),           # third-party fine-tune
    ("llama-3-70b-instruct", "meta", "llama-3"),
    ("qwq-32b", "alibaba", "qwq"),
    ("deepseek-r1", "deepseek", "deepseek-r1"),
    ("mixtral-8x22b-instruct-v0.1", "mistral", "mistral-open"),
    ("kimi-k2-0711-preview", "moonshot", "kimi-k2"),
    ("glm-4.5", "zai", "glm-4.5"),
    ("minimax-m1", "minimax", "minimax-m"),
    ("vicuna-33b", None, None),
])
def test_family_of_arena_cross_check(reg, name, org, family):
    assert reg.family_of_arena(name, org) == family


@pytest.mark.parametrize("text, families", [
    ("We compare ChatGPT, GPT-4 and GPT-4o.", {"gpt-4", "gpt-4o"}),
    ("The algorithm runs in O(1) time.", set()),          # big-O, not o1
    ("We study grokking in transformers.", set()),        # not Grok
    ("We fit a GLM with a logit link.", set()),           # generalized linear model
    ("A minimax optimization objective.", set()),         # game theory
    ("We fine-tune MiniMax-M1.", {"minimax-m"}),
    ("We evaluate ChatGLM and GLM-4.5.", {"glm-4.5"}),
    ("Qwen2.5-7B and QwQ-32B are open models.", {"qwen2.5", "qwq"}),
])
def test_family_mentions_cross_check(reg, text, families):
    assert reg.find_mentions(text).families == families


@pytest.mark.parametrize("before, after", [
    ("gemini-4-argon-high", "Gemini 4 Argon (High)"),
    ("claude-opus-5.5-high", "Claude Opus 5.5 (High)"),
    ("claude-fable-5.1-max", "Claude Fable 5.1 (Max)"),
])
def test_arena_rename_2026_10_15(before, after):
    """LMArena switched every model to display names on 2026-10-15; both must map to one version."""
    assert version_key(before) == version_key(after)
