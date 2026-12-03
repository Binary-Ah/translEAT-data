"""vLLM 추출 엔진. WP2(교사 추론)·WP3(학습 데이터 라벨링, 학생 평가)·WP5(재채점)가 함께 쓴다.

- JSON 스키마를 강제해 출력한다 (구조화 출력).
- temperature=0, seed=42, Qwen3의 thinking 모드는 끈다.
- 프롬프트 문구는 여기 두지 않는다. label_guide.md가 확정된 뒤 prompts.py에서 만든 메시지를 받는다.
"""
from __future__ import annotations

import json

SEED = 42
ASPECTS = ["taste", "service", "price", "wait", "atmosphere"]

OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "text_star": {"type": "integer", "enum": [1, 2, 3, 4, 5]},
        **{a: {"type": "integer", "enum": [0, 1]} for a in ASPECTS},
    },
    "required": ["text_star", *ASPECTS],
    "additionalProperties": False,
}


# 2026-12-03 Hugging Face에서 확인한 리비전. 바꾸면 DECISIONS.md에도 적는다.
REVISIONS = {
    "Qwen/Qwen3-32B": "9216db5781bf21249d130ec9da846c4624c16137",
    "Qwen/Qwen3-14B": "40c069824f4251a91eefaf281ebe4c544efd3e18",
    "Qwen/Qwen3-8B": "b968826d9c46dd6066d109eabc6255188de91218",
    "Qwen/Qwen3-4B": "1cfa9a7208912126459214e8b04321603b3df60c",
    "Qwen/Qwen3-1.7B": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
    "Qwen/Qwen3-0.6B": "c1899de289a04d12100db370d81485cdf75e47ca",
}


def load_llm(model: str, revision: str | None = None, n_gpus: int = 1,
             max_model_len: int = 4096, gpu_memory_utilization: float = 0.90, **kw):
    """Hub 모델은 고정 리비전으로 올린다. 로컬 경로(병합한 학생 모델)는 리비전 없이 올린다."""
    from vllm import LLM
    from vllm.sampling_params import StructuredOutputsConfig
    revision = revision or REVISIONS.get(model)
    return LLM(model=model, revision=revision, tokenizer_revision=revision,
               tensor_parallel_size=n_gpus, max_model_len=max_model_len,
               gpu_memory_utilization=gpu_memory_utilization, seed=SEED,
               # 한 줄 JSON으로 출력한다: 출력 토큰 수와 지연이 줄고 학습 형식과 맞추기 쉽다
               structured_outputs_config=StructuredOutputsConfig(
                   backend="xgrammar", disable_any_whitespace=True),
               **kw)


def sampling_params(max_tokens: int = 64):
    from vllm import SamplingParams
    from vllm.sampling_params import StructuredOutputsParams
    return SamplingParams(
        temperature=0.0, seed=SEED, max_tokens=max_tokens,
        structured_outputs=StructuredOutputsParams(
            json=OUTPUT_SCHEMA, disable_additional_properties=True),
    )


def parse(text: str) -> dict | None:
    """스키마에 맞는 출력이면 dict, 아니면 None. 실패 건수는 호출한 쪽에서 세어 보고한다."""
    try:
        d = json.loads(text)
    except json.JSONDecodeError:
        return None
    if set(d) != {"text_star", *ASPECTS}:
        return None
    if d["text_star"] not in (1, 2, 3, 4, 5) or any(d[a] not in (0, 1) for a in ASPECTS):
        return None
    return d


def extract(llm, conversations: list[list[dict]], lora_request=None) -> tuple[list[dict | None], list[str]]:
    """conversations: 리뷰마다 [{"role": ..., "content": ...}, ...]. 반환: (파싱 결과, 원시 출력)."""
    outs = llm.chat(conversations, sampling_params=sampling_params(),
                    chat_template_kwargs={"enable_thinking": False},
                    lora_request=lora_request, use_tqdm=False)
    raw = [o.outputs[0].text for o in outs]
    return [parse(t) for t in raw], raw
