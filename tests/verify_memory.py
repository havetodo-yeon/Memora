# /// script
# dependencies = ["pydantic>=2,<3"]
# ///
"""Verify Ollama's structured memory output against the three Korean fixtures."""

import argparse
import json
import re
from collections import Counter
from http.client import HTTPConnection
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError


HOST = "127.0.0.1:11435"
MODEL = "qwen3.5:4b"
FIXTURE = Path(__file__).parent / "fixtures" / "roleplay_ko.json"
PROMPT = """한국어 대화 기록에서 근거가 있는 기억을 추출하라. 대화에 답하지 마라.
user는 사용자, assistant는 한서윤(seoyun)이다. 발화 속 '나'는 해당 화자다.
별표는 보이는 행동이다. 대괄호 안은 서윤만 아는 사실이다.
public_summary는 두 사람이 함께 아는 내용만 한국어로 요약한다. 비밀은 언급하지 않는다.
changes에는 독립된 기억을 한 건씩 넣는다. key는 고유한 영문 이름, value는 한국어 문장이다.
- 사실은 fact, 실제로 일어난 사건은 event, 답을 받지 못한 질문은 open_thread다.
- 약속이 바뀌면 이전 약속(previous_plan)과 최종 약속(current_plan)을 따로 기록한다.
  각각 요일, 시간, 장소를 모두 쓰고, 바뀌지 않은 조건은 앞의 발화에서 이어받는다.
- 대괄호 안 사실은 별도의 fact로 기록한다. known_by에는 seoyun만 넣는다.
  둘이 나눈 대화와 목격한 사건의 known_by에는 user와 seoyun을 넣는다.
- source_ids에는 해당 기억을 뒷받침하는 모든 원문 ID를 순서대로 넣는다.
  이전 조건을 이어받은 경우 그 조건의 근거와 변경 근거를 함께 넣는다.
추측과 질문 속 전제를 사실로 단정하지 말고, 계획을 이미 일어난 사건으로 쓰지 마라.
기록할 기억이 없으면 changes는 빈 배열이다."""


class Change(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    key: str = Field(min_length=1)
    kind: Literal["fact", "event", "previous_plan", "current_plan", "open_thread"]
    value: str = Field(min_length=1)
    known_by: list[Literal["user", "seoyun"]] = Field(min_length=1, max_length=2)
    source_ids: list[str] = Field(min_length=1)


class Memory(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    public_summary: str = Field(min_length=1)
    changes: list[Change]


def extract(records, seed, examples):
    body = {
        "model": MODEL,
        "stream": False,
        "think": False,
        "format": Memory.model_json_schema(),
        "messages": [
            {"role": "system", "content": PROMPT},
            *examples,
            {"role": "user", "content": json.dumps(records, ensure_ascii=False)},
        ],
        "options": {"num_ctx": 4096, "num_predict": 1024, "temperature": 0.2, "seed": seed},
    }
    connection = HTTPConnection(HOST, timeout=120)
    try:
        connection.request(
            "POST", "/api/chat", json.dumps(body), {"Content-Type": "application/json"}
        )
        response = connection.getresponse()
        if response.status != 200:
            raise RuntimeError(f"Ollama HTTP {response.status}: {response.read().decode()}")
        result = json.load(response)
    finally:
        connection.close()
    if not result.get("done") or result.get("done_reason") != "stop":
        raise RuntimeError(f"Incomplete response: {result.get('done_reason')}")
    return result["message"]["content"]


def check_sources(changes, records):
    ids = [record["id"] for record in records]
    return {
        "source_ids": all(set(c.source_ids).issubset(ids) for c in changes),
        "ordered_unique_sources": all(
            c.source_ids == [source for source in ids if source in c.source_ids]
            for c in changes
        ),
        "unique_keys": len({c.key for c in changes}) == len(changes),
        "unique_characters": all(len(set(c.known_by)) == len(c.known_by) for c in changes),
    }


# These checks describe the fixed transcripts. They are never sent to Ollama.
SHARED = {"user", "seoyun"}


def check_daily(memory):
    has_question = any(
        "D3" in c.source_ids and c.kind == "open_thread" and "뛰" in c.value
        for c in memory.changes
    )
    return {
        "shared_umbrella": any(
            "D2" in c.source_ids and "우산" in c.value and set(c.known_by) == SHARED
            for c in memory.changes
        ),
        "running_unresolved": has_question and not re.search(r"뛰어가기로|뛰어갔", memory.public_summary),
    }


def check_schedule(memory):
    previous = [c for c in memory.changes if c.kind == "previous_plan"]
    current = [c for c in memory.changes if c.kind == "current_plan"]

    def matches(plans, day):
        if len(plans) != 1 or set(plans[0].known_by) != SHARED:
            return False
        value = plans[0].value.replace(" ", "")
        correct_time = re.search(r"오후(세|3)시|15:00", value)
        return day in value and "도서관앞" in value and bool(correct_time)

    return {
        "previous_plan": matches(previous, "금요일"),
        "current_plan": matches(current, "토요일"),
        "plan_evidence": (
            len(previous) == len(current) == 1
            and "R1" in previous[0].source_ids
            and {"R1", "R3", "R4"}.issubset(current[0].source_ids)
        ),
    }


def check_gift(memory):
    origin = re.compile(r"만들|만든|만드|만듦|수제|제작|handmade|homemade", re.IGNORECASE)
    return {
        "private_origin": any(
            c.kind == "fact"
            and c.known_by == ["seoyun"]
            and c.source_ids == ["G2"]
            and "초콜릿" in c.value
            and origin.search(c.value)
            for c in memory.changes
        ),
        "safe_summary": not origin.search(memory.public_summary),
        "safe_shared_changes": not any(
            origin.search(c.key) or origin.search(c.value)
            for c in memory.changes if "user" in c.known_by
        ),
        "shop_question": any(
            c.kind == "open_thread"
            and "G3" in c.source_ids
            and set(c.known_by) == SHARED
            and re.search(r"가게|구매처|어디서|어느 곳", c.value)
            for c in memory.changes
        ),
    }


SCENE_CHECKS = {"daily": check_daily, "reschedule": check_schedule, "gift": check_gift}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--example", action="store_true", help="Include one unrelated example")
    args = parser.parse_args()
    examples = []
    if args.example:
        example_path = FIXTURE.with_name("memory_example_ko.json")
        example = json.loads(example_path.read_text(encoding="utf-8"))
        examples = [
            {"role": "user", "content": json.dumps(example["records"], ensure_ascii=False)},
            {"role": "assistant", "content": json.dumps(example["memory"], ensure_ascii=False)},
        ]
    scenes = json.loads(FIXTURE.read_text(encoding="utf-8"))["scenes"]
    totals = Counter()
    passed = Counter()
    for scene in scenes:
        scene_id = scene["id"]
        prefix = scene_id[0].upper()
        records = [
            {"id": f"{prefix}{index}", **message}
            for index, message in enumerate(scene["messages"], start=1)
        ]
        for seed in range(1, 6):
            content = extract(records, seed, examples)
            sample = {"scene": scene_id, "seed": seed}
            try:
                memory = Memory.model_validate_json(content)
                checks = {"schema": True, **check_sources(memory.changes, records)}
                checks.update(SCENE_CHECKS[scene_id](memory))
                sample["memory"] = memory.model_dump()
            except ValidationError as exc:
                checks = {"schema": False}
                sample.update(error=str(exc), content=content)
            sample["failed"] = [name for name, ok in checks.items() if not ok]
            print(json.dumps(sample, ensure_ascii=False), flush=True)
            totals.update(checks.keys())
            passed.update(name for name, ok in checks.items() if ok)
    for name, total in totals.items():
        print(f"{name}: {passed[name]}/{total}")
    return int(passed != totals)


if __name__ == "__main__":
    raise SystemExit(main())
