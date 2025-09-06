import json
from uuid import uuid4
import argparse

from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct

# 1. 파일 경로 지정 (같은 디렉토리라면 파일 이름만 쓰면 됩니다)
file_path = "example-ui.json"

# 0. 옵션 파싱 (단일 term만 임베딩하고 싶을 때)
ap = argparse.ArgumentParser()
ap.add_argument("--term")
args = ap.parse_args()

# 2. 파일 열고 JSON 읽기
with open(file_path, "r", encoding="utf-8") as f:
    data = json.load(f)  # json.load()는 파일에서 바로 읽어서 파이썬 객체로 변환

# 2-1. 특정 term만 임베딩할 수 있도록 필터링 (대소문자 무시)
if args.term:
    tl = (args.term or "").strip().lower()
    filtered = [item for item in data if (item.get("term") or "").strip().lower() == tl]
    if not filtered:
        print("No matching term in JSON; nothing to embed")
        exit(0)
    data = filtered

openai_client = OpenAI(api_key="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")

definition_embeddings = []
example_embeddings = []
# 3. 각 항목 출력 (새 스키마 지원)
for item in data:
    term = item.get('term')

    # 3-1. 정의 임베딩: definition_by_tags 또는 레거시 definition
    def_by_tags = item.get('definition_by_tags') or {}
    if isinstance(def_by_tags, dict) and def_by_tags:
        seen_defs = set()
        for tag, definition_text in def_by_tags.items():
            if not definition_text:
                continue
            key = definition_text.strip()
            if key in seen_defs:
                continue
            seen_defs.add(key)
            definition_embedding = openai_client.embeddings.create(
                input=definition_text,
                model="text-embedding-3-small"
            )
            print("definition_embedding:")
            print(definition_embedding)
            definition_embeddings.append({
                "term": term,
                "tag": tag,
                "embedding": definition_embedding,
            })
    else:
        # 레거시: 단일 definition 필드
        legacy_def = item.get('definition')
        if legacy_def:
            definition_embedding = openai_client.embeddings.create(
                input=legacy_def,
                model="text-embedding-3-small"
            )
            print("definition_embedding:")
            print(definition_embedding)
            definition_embeddings.append({
                "term": term,
                "tag": None,
                "embedding": definition_embedding,
            })

    # 3-2. 예시 임베딩: examples_by_tag 또는 레거시 examples/example
    ex_by_tag = item.get('examples_by_tag') or {}
    if isinstance(ex_by_tag, dict) and ex_by_tag:
        for tag, ex_list in ex_by_tag.items():
            for idx, ex in enumerate(ex_list or []):
                if not ex:
                    continue
                ex_embedding = openai_client.embeddings.create(
                    input=ex,
                    model="text-embedding-3-small"
                )
                print("example_embedding:")
                print(ex_embedding)
                example_embeddings.append({
                    "term": term,
                    "tag": tag,
                    "example_index": idx,
                    "embedding": ex_embedding,
                })
    else:
        # 레거시: examples 배열 또는 단일 example 문자열
        examples_list = []
        if isinstance(item.get('examples'), list) and item.get('examples'):
            examples_list = item.get('examples') or []
        elif isinstance(item.get('example'), str) and item.get('example'):
            examples_list = [item.get('example')]
        for idx, ex in enumerate(examples_list):
            if not ex:
                continue
            ex_embedding = openai_client.embeddings.create(
                input=ex,
                model="text-embedding-3-small"
            )
            print("example_embedding:")
            print(ex_embedding)
            example_embeddings.append({
                "term": term,
                "tag": None,
                "example_index": idx,
                "embedding": ex_embedding,
            })

qdrant_client = QdrantClient(
    url="https://1496a69c-9ea2-4fca-aaf4-7f09f6cb2e71.us-west-2-0.aws.cloud.qdrant.io:6333",
    api_key="eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIn0.JqO8TmilPc9S_SZiABjmZm3xNQH9FIY9EYaI_YIem9o",
)
to_upsert_definitions = []
for definition_embedding in definition_embeddings:
    definition_point = PointStruct(
        id=str(uuid4()),
        vector=definition_embedding["embedding"].data[0].embedding,
        payload={"term": definition_embedding["term"]},
    )
    to_upsert_definitions.append(definition_point)
upsert_definition_result = qdrant_client.upsert(
    collection_name="definition_embeddings",
    wait=True,
    points=to_upsert_definitions,
)

to_upsert_example = []
for example_embedding in example_embeddings:
    example_point = PointStruct(
        id=str(uuid4()),
        vector=example_embedding["embedding"].data[0].embedding,
        payload={
            "term": example_embedding["term"],
            "tag": example_embedding.get("tag"),
            "example_index": example_embedding.get("example_index", 0),
        },
    )
    to_upsert_example.append(example_point)
upsert_example_result = qdrant_client.upsert(
    collection_name="example_embeddings",
    wait=True,
    points=to_upsert_example,
)

print(upsert_definition_result)
print(upsert_example_result)
