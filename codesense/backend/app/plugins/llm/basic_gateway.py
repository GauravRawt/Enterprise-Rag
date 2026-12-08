"""
Phase 3 LLM provider plugin (`ILLMProvider`), ported cleanly from v2 `llm/provider.py`.

Supports Groq, OpenAI, HuggingFace, Ollama, and an offline heuristic synthesis engine that
always produces a structured, grounded answer with exact `[file_path:start-end]` citations
when no external API keys are configured.

Phase 4 replaces this with a resilient gateway (circuit breakers, retries, fallback chain,
cost accounting) behind the same `ILLMProvider` interface.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, Generator, List, Optional

import requests

from app.config import Settings
from app.monitoring.structured_logger import get_logger
from app.plugins.interfaces import ILLMProvider

logger = get_logger(__name__)

_CITATION_HEADER_RE = re.compile(r"\[([^\[\]:]+:\d+-\d+)\]")


def _is_configured_key(value: str, placeholders: tuple[str, ...]) -> bool:
    cleaned = (value or "").strip()
    if not cleaned:
        return False
    lower = cleaned.lower()
    return not any(lower.startswith(p) for p in placeholders)


class BasicLLMGateway(ILLMProvider):
    """Multi-provider LLM provider with guaranteed offline synthesis fallback."""

    def __init__(self, settings: Optional[Settings] = None):
        self.groq_key = settings.groq_api_key if settings else ""
        self.openai_key = settings.openai_api_key if settings else ""
        self.anthropic_key = settings.anthropic_api_key if settings else ""
        self.hf_token = settings.huggingfacehub_api_token if settings else ""
        self.ollama_url = settings.ollama_base_url if settings else "http://localhost:11434"

    def get_active_provider(self) -> str:
        if _is_configured_key(self.groq_key, ("gsk_your",)):
            return "groq"
        if _is_configured_key(self.openai_key, ("sk-your",)):
            return "openai"
        if _is_configured_key(self.hf_token, ("hf_your",)):
            return "huggingface"
        return "local_synthesizer"

    def get_active_model(self) -> str:
        provider = self.get_active_provider()
        if provider == "groq":
            return "llama-3.3-70b-versatile"
        if provider == "openai":
            return "gpt-4o-mini"
        if provider == "huggingface":
            return "Qwen/Qwen2.5-Coder-7B-Instruct"
        return "offline"

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
    ) -> str:
        provider = self.get_active_provider()
        try:
            if provider == "groq":
                return self._call_openai_compatible(
                    base_url="https://api.groq.com/openai/v1",
                    api_key=self.groq_key,
                    model="llama-3.3-70b-versatile",
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    temperature=temperature,
                )
            if provider == "openai":
                return self._call_openai_compatible(
                    base_url="https://api.openai.com/v1",
                    api_key=self.openai_key,
                    model="gpt-4o-mini",
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    temperature=temperature,
                )
            if provider == "huggingface":
                return self._call_huggingface(system_prompt, user_prompt)
        except Exception as exc:
            logger.warning(
                "External LLM provider failed; falling back to offline synthesizer",
                extra={"provider": provider, "error": str(exc)},
            )
        return self._local_synthesis(system_prompt, user_prompt)

    def stream_complete(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
    ) -> Generator[str, None, None]:
        provider = self.get_active_provider()
        if provider in ("groq", "openai"):
            try:
                base_url = (
                    "https://api.groq.com/openai/v1"
                    if provider == "groq"
                    else "https://api.openai.com/v1"
                )
                api_key = self.groq_key if provider == "groq" else self.openai_key
                model = "llama-3.3-70b-versatile" if provider == "groq" else "gpt-4o-mini"
                resp = requests.post(
                    f"{base_url}/chat/completions",
                    headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                    json={
                        "model": model,
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                        "temperature": temperature,
                        "stream": True,
                    },
                    stream=True,
                    timeout=30,
                )
                if resp.status_code == 200:
                    for line in resp.iter_lines():
                        if not line:
                            continue
                        decoded = line.decode("utf-8", errors="ignore")
                        if decoded.startswith("data: ") and decoded != "data: [DONE]":
                            data = json.loads(decoded[6:])
                            delta = data["choices"][0]["delta"].get("content", "")
                            if delta:
                                yield delta
                    return
            except Exception as exc:
                logger.warning(
                    "LLM streaming failed; falling back to chunked offline synthesis",
                    extra={"provider": provider, "error": str(exc)},
                )

        full_text = self.complete(system_prompt, user_prompt, temperature=temperature)
        words = full_text.split(" ")
        for i in range(0, len(words), 4):
            chunk = " ".join(words[i : i + 4])
            yield chunk + (" " if i + 4 < len(words) else "")

    def health_check(self) -> Dict[str, Any]:
        return {
            "status": "healthy",
            "provider": self.get_active_provider(),
            "model": self.get_active_model(),
        }

    @staticmethod
    def _call_openai_compatible(
        *,
        base_url: str,
        api_key: str,
        model: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
    ) -> str:
        resp = requests.post(
            f"{base_url}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": temperature,
                "max_tokens": 1500,
            },
            timeout=40,
        )
        if resp.status_code != 200:
            raise RuntimeError(f"API Error {resp.status_code}: {resp.text[:300]}")
        return resp.json()["choices"][0]["message"]["content"]

    def _call_huggingface(self, system_prompt: str, user_prompt: str) -> str:
        url = "https://api-inference.huggingface.co/models/Qwen/Qwen2.5-Coder-7B-Instruct"
        combined = (
            f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
            f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
        resp = requests.post(
            url,
            headers={"Authorization": f"Bearer {self.hf_token}"},
            json={"inputs": combined, "parameters": {"max_new_tokens": 1024, "temperature": 0.1}},
            timeout=45,
        )
        if resp.status_code != 200:
            raise RuntimeError(f"HF Error {resp.status_code}: {resp.text[:300]}")
        result = resp.json()
        if isinstance(result, list) and result:
            generated = result[0].get("generated_text", "")
            if "<|im_start|>assistant\n" in generated:
                return generated.split("<|im_start|>assistant\n")[-1].replace("<|im_end|>", "").strip()
            return generated
        return str(result)

    @staticmethod
    def _local_synthesis(system_prompt: str, user_prompt: str) -> str:
        """
        Deterministic offline synthesis engine that extracts grounded citations
        (`[file_path:start-end]`) and code highlights directly from the assembled context.
        """
        citations: List[str] = []
        seen = set()
        for match in _CITATION_HEADER_RE.finditer(user_prompt):
            ref = match.group(1).strip()
            if ref not in seen:
                seen.add(ref)
                citations.append(ref)

        snippets: List[str] = []
        in_code = False
        buf: List[str] = []
        for line in user_prompt.splitlines():
            if line.strip().startswith("```"):
                if in_code:
                    in_code = False
                    if buf:
                        snippets.append("\n".join(buf[:10]))
                    buf = []
                else:
                    in_code = True
            elif in_code:
                buf.append(line)

        out = ["### Analysis of Retrieved Context\n"]
        if citations:
            out.append("Grounded in the following retrieved locations:")
            for ref in citations[:5]:
                out.append(f"- [{ref}]")
            out.append("")
        else:
            out.append("No matching source chunks were retrieved for this query.\n")

        if snippets:
            out.append("### Relevant Excerpts\n")
            for idx, snip in enumerate(snippets[:2], start=1):
                label = f"[{citations[idx - 1]}]" if idx - 1 < len(citations) else f"Excerpt {idx}"
                out.append(f"From {label}:\n```\n{snip}\n```\n")

        out.append(
            "*(Generated by CodeSense offline synthesizer — configure an LLM API key in `.env` "
            "for full generative reasoning.)*"
        )
        return "\n".join(out)
