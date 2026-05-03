from __future__ import annotations
import json
import re
from openai import OpenAI

API_KEY = ""


def qwen_chat(messages, model_name="qwen3-max"):
    client = OpenAI(
        api_key=API_KEY,
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    )
    try:
        completion = client.chat.completions.create(
            model=model_name,
            messages=messages,
        )
        return {"status": 0, "answer": completion.choices[0].message.content}
    except Exception as e:
        return {"status": -1, "answer": str(e)}


def normalize_text(text: str) -> str:
    text = str(text).replace("\u3000", " ").replace("\xa0", " ").strip()
    text = re.sub(r"\s+", " ", text)
    return text


def strip_code_fence(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^```json\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^```\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def extract_json_from_response(text: str):
    text = strip_code_fence(text)
    try:
        return json.loads(text)
    except Exception:
        pass
    m = re.search(r"(\{.*\})", text, flags=re.S)
    if m:
        try:
            return json.loads(m.group(1))
        except Exception:
            pass
    m = re.search(r"(\[.*\])", text, flags=re.S)
    if m:
        try:
            return json.loads(m.group(1))
        except Exception:
            pass
    raise ValueError(f"模型返回中未找到可解析 JSON: {text[:300]}")
