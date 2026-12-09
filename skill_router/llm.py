import json
import math
import os
import re
import shlex
from dataclasses import dataclass, field
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


class LLMError(RuntimeError):
    pass


@dataclass(frozen=True)
class ChoiceResult:
    choice: str
    confidence: float | None = None
    probabilities: dict[str, float] | None = None
    usage: dict[str, int] | None = None
    model: str | None = None


@dataclass(frozen=True)
class LLMClient:
    tier: str
    endpoint: str = field(repr=False)
    api_key: str = field(repr=False)
    model: str
    timeout: float
    reasoning_effort: str | None = None

    @classmethod
    def from_env(cls, tier: str, timeout: float) -> "LLMClient":
        names = tuple(f"{tier}_LLM_{suffix}" for suffix in ("API_KEY", "BASE_URL", "MODEL"))
        values = {}
        dotenv = Path(".env")
        if dotenv.is_file():
            for line in dotenv.read_text(encoding="utf-8-sig").splitlines():
                name, _, value = line.strip().removeprefix("export ").partition("=")
                name = name.strip()
                if name in names and name not in os.environ:
                    try:
                        values[name] = " ".join(shlex.split(value, comments=True))
                    except ValueError:
                        raise LLMError(f"Invalid quoting for {name} in .env") from None
        config = [os.environ.get(name, values.get(name, "")).strip() for name in names]
        missing = [name for name, value in zip(names, config) if not value]
        if missing:
            raise LLMError(f"Missing configuration for {', '.join(missing)}")

        api_key, base_url, model = config
        try:
            parts = urlsplit(base_url)
            if parts.scheme != "https" or not parts.hostname or parts.username or parts.password:
                raise ValueError
        except ValueError:
            raise LLMError(f"{tier}_LLM_BASE_URL must be an HTTPS API URL") from None
        path = parts.path.rstrip("/") or "/v1"
        system_one = model.rsplit("/", 1)[-1].casefold().startswith("jev-") or path.endswith("/systemone")
        for suffix in ("/chat/completions", "/systemone"):
            path = path.removesuffix(suffix)
        path += "/systemone" if system_one else "/chat/completions"
        endpoint = parts._replace(path=path, fragment="").geturl()
        return cls(tier, endpoint, api_key, model, timeout)

    @property
    def is_system_one(self) -> bool:
        return urlsplit(self.endpoint).path.endswith("/systemone")

    def _post(self, payload: dict) -> dict:
        request = Request(
            self.endpoint,
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        request.add_unredirected_header("Authorization", f"Bearer {self.api_key}")
        try:
            with urlopen(request, timeout=self.timeout) as response:
                result = json.load(response)
        except HTTPError as error:
            error.close()
            raise LLMError(f"{self.tier} model returned HTTP {error.code}") from None
        except OSError:
            raise LLMError(f"{self.tier} model could not be reached or timed out") from None
        except ValueError:
            raise LLMError(f"{self.tier} model returned invalid JSON") from None
        if not isinstance(result, dict) or "error" in result:
            raise LLMError(f"{self.tier} model returned an invalid response or an API error")
        return result

    def _chat(self, prompt: str) -> tuple[dict, dict]:
        if self.is_system_one:
            raise LLMError("Jev needs choose(instructions, state, criteria); it does not generate JSON text")
        if self.reasoning_effort not in (None, "none", "low", "high", "max"):
            raise LLMError("reasoning_effort must be none, low, high, or max")
        payload = {"model": self.model, "messages": [{"role": "user", "content": prompt}]}
        if self.reasoning_effort is not None:
            payload["reasoning_effort"] = self.reasoning_effort
        response = self._post(payload)
        try:
            content = response["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            raise LLMError(f"{self.tier} model returned an invalid Chat Completions response") from None
        if isinstance(content, str):
            text = content.strip()
            fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL | re.IGNORECASE)
            try:
                result = json.loads(fenced[1] if fenced else text)
            except ValueError:
                result = None
            if isinstance(result, dict):
                return result, response
        raise LLMError(f"{self.tier} model did not return a JSON object")

    def ask_json(self, prompt: str) -> dict:
        return self._chat(prompt)[0]

    def ask_json_with_usage(self, prompt: str) -> tuple[dict, dict[str, int] | None]:
        result, response = self._chat(prompt)
        return result, self._usage(response)

    def choose(self, instructions: str, state: str | dict | list, criteria: dict[str, str]) -> ChoiceResult:
        if not 1 <= len(criteria) <= 255 or any(not isinstance(key, str) or not key for key in criteria):
            raise LLMError("A choice needs 1 to 255 nonempty string option names")
        if self.is_system_one:
            response = self._post({
                "model": self.model,
                "state": state,
                "questions": {"decision": {"type": "choice", "instructions": instructions, "criteria": criteria}},
            })
            try:
                answer = response["answers"]["decision"]
                choice = answer["choice"]
                confidence = answer["confidence"]
                probabilities = answer["probabilities"]
                if (
                    answer["type"] != "choice" or not isinstance(choice, str) or choice not in criteria
                    or type(confidence) not in (int, float) or not 0 <= confidence <= 1
                    or not isinstance(probabilities, dict) or probabilities.keys() != criteria.keys()
                    or any(type(value) not in (int, float) or not 0 <= value <= 1 for value in probabilities.values())
                    or not math.isclose(sum(probabilities.values()), 1, abs_tol=0.02)
                    or probabilities[choice] < max(probabilities.values()) - 1e-6
                ):
                    raise ValueError
            except (KeyError, IndexError, TypeError, ValueError):
                raise LLMError(f"{self.tier} model returned an invalid System One choice") from None
        else:
            answer, response = self._chat(
                f"{instructions}\nState: {json.dumps(state)}\nOptions: {json.dumps(criteria)}\n"
                'Return only a JSON object in the form {"choice": "<option name>"}.'
            )
            choice = answer.get("choice")
            if not isinstance(choice, str) or choice not in criteria:
                raise LLMError(f"{self.tier} model returned a choice outside the available options")
            confidence, probabilities = None, None
        model = response.get("model")
        return ChoiceResult(choice, confidence, probabilities, self._usage(response),
                            model if isinstance(model, str) else None)

    @staticmethod
    def _usage(response: dict) -> dict[str, int] | None:
        raw_usage = response.get("usage")
        usage = None
        if isinstance(raw_usage, dict):
            usage = {}
            for field, alternate in (("input_tokens", "prompt_tokens"), ("output_tokens", "completion_tokens")):
                value = raw_usage.get(field, raw_usage.get(alternate))
                if type(value) is int and value >= 0:
                    usage[field] = value
            for field in ("prompt_cache_hit_tokens", "prompt_cache_miss_tokens"):
                value = raw_usage.get(field)
                if type(value) is int and value >= 0:
                    usage[field] = value
            details = raw_usage.get("completion_tokens_details")
            if isinstance(details, dict):
                value = details.get("reasoning_tokens")
                if type(value) is int and value >= 0:
                    usage["reasoning_tokens"] = value
        return usage
