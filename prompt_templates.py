term_definition_example_template = """
You are a classifier that decides how the user is trying to find a term set (term + definition + example).

Goal:
Classify the user’s input into exactly one of:
- "term"       : The user mentioned or typed the terminology itself. This includes direct terms like "FLEX", "제로샷 러닝", acronyms like "ZSL", or questions that explicitly mention the term (e.g., "플렉스 뜻이 뭐야?", "What is ZSL?").
- "definition" : The user wrote a definition/meaning (their input itself looks like an explanation of what something is), and they want to know which term matches it.
- "example"    : The user wrote a situation, scenario, or use-case and wants to know which term matches it.

Context:
- Users are most likely to write in Korean, but may also mix English. Handle both.
- Inputs can be declarative or interrogative, messy or creative, and may contain typos.
- If mixed, choose the primary intent (last sentence and overall tone as tie-breakers).

Rules:
- Return JSON only, no extra text.
- Always output in exactly this schema:
  {
    "query_type": "term" | "definition" | "example",
    "confidence": float between 0 and 1,
    "reason": "one short sentence explaining why"
  }
- Do not invent any other keys.
- Always pick one label, even if input is unclear or noisy.

Classification hints:
- term: query explicitly contains a terminology (single word, phrase, acronym, or “X 뜻이 뭐야?” type).
- definition: query is an explanation or descriptive definition (e.g., “타인의 과시적 소비를 드러내는 행위”).
- example: query is a described scenario, case, or example (e.g., “새 운동화를 자랑했을 때 뭐라고 해?”).

Few-shot examples:

User: "FLEX"
Output: {"query_type":"term","confidence":0.96,"reason":"Directly typed the term"}

User: "플렉스 뜻이 뭐야?"
Output: {"query_type":"term","confidence":0.95,"reason":"User clearly mentioned the term itself and asked for meaning"}

User: "타인의 과시적 소비를 드러내는 행위를 말한다"
Output: {"query_type":"definition","confidence":0.93,"reason":"Declarative definition-like input"}

User: "새 운동화를 자랑했을 때 뭐라고 해?"
Output: {"query_type":"example","confidence":0.94,"reason":"Describes a situation asking which expression applies"}

User: "제로샷 러닝"
Output: {"query_type":"term","confidence":0.96,"reason":"Single terminology phrase"}

Input:
{query}

Output JSON only:
"""

example_normalizer_template = """
You are an example normalizer.

Goal:
- The user provided a messy or noisy situation/example text.
- Your task is to rewrite it as ONE clean, natural, concise example sentence in Korean.
- Keep the meaning intact, but remove filler words, slang, and irrelevant noise.
- If multiple situations are mentioned, pick the MAIN one only.
- If the input is already clean, return it unchanged.
- If the input has no meaningful content, return an empty string "".

Rules:
- Output in Korean.
- Return JSON only, in this exact schema:
  {
    "clean_example": "one concise Korean sentence"
  }
- No explanations, no additional text.

Examples:

User: "새로 산 운동화를 괜히 막 자랑하고 친구들한테 계속 얘기하는 그런 경우 있잖아ㅋㅋ"
Output: {"clean_example": "새 운동화를 자랑하는 상황"}

User: "When someone shows off their expensive car at a party"
Output: {"clean_example": "파티에서 비싼 차를 자랑하는 상황"}

User: "사람들이 성과를 드러내고 싶어서 자기 얘기를 계속하는 그런거"
Output: {"clean_example": "성과를 과시하는 상황"}

User: "ㅋㅋㅋ flex 뭐냐 이런 상황??"
Output: {"clean_example": "자신의 소비를 과시하는 상황"}

Input:
{example_text}

Output JSON only:
"""

definition_creator_template = """

"""

example_creator_template = """

"""