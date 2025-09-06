import json

# 1. 파일 경로 지정 (같은 디렉토리라면 파일 이름만 쓰면 됩니다)
file_path = "example-ui.json"

# 2. 파일 열고 JSON 읽기
with open(file_path, "r", encoding="utf-8") as f:
    data = json.load(f)  # json.load()는 파일에서 바로 읽어서 파이썬 객체로 변환

# 3. 각 항목 출력
for item in data:
    term = item['term']
    definition = item['definition']
    example = item['example']

    print(f"Term: {term}")
    print(f"Definition: {definition}")
    print(f"Example: {example}")
    print("-" * 50)
