"""Inference orchestration combining the small model, HTTP backends, and deterministic validator."""

from autolog.inference.diagnostic_pipeline import HybridDiagnosticPipeline, PipelineAnalysis
from autolog.inference.generate import generate_text, generate_tokens
from autolog.inference.llm_backends import (
    OllamaBackend,
    OpenAICompatibleBackend,
    TextGenerationBackend,
)

__all__ = [
    "HybridDiagnosticPipeline",
    "OllamaBackend",
    "OpenAICompatibleBackend",
    "PipelineAnalysis",
    "TextGenerationBackend",
    "generate_text",
    "generate_tokens",
]
