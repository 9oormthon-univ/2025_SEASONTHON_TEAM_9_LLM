import warnings

# 특정 경고만 무시
warnings.filterwarnings("ignore", category=DeprecationWarning)

# 또는 모든 경고 무시
# warnings.filterwarnings("ignore")


from openai import OpenAI
from qdrant_client import QdrantClient

openai_client = OpenAI()
qdrant_client = QdrantClient(
    url="https://1496a69c-9ea2-4fca-aaf4-7f09f6cb2e71.us-west-2-0.aws.cloud.qdrant.io:6333",
    api_key="eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIn0.JqO8TmilPc9S_SZiABjmZm3xNQH9FIY9EYaI_YIem9o",
)
"""
유저
나는 상위 페이지로 쉽게 이동하게 하는 버튼을 만들고 싶어.

아 나 왜이리 깊게 들어왔냐. 상위 페이지 어떻게 감?
"""

"""
gpt
사용자가 상위 페이지로 쉽게 이동할 수 있도록 도와주는 UI를 사용했다.
"""

example_question = "사용자가 상위 페이지로 쉽게 이동할 수 있도록 도와주는 UI를 사용했다."

example_question_embedding = openai_client.embeddings.create(
    input=example_question,
    model="text-embedding-3-small"
)
example_search_result = qdrant_client.query_points(
    collection_name="example_embeddings",
    query=example_question_embedding.data[0].embedding,
    # with_vectors=True,
    with_payload=True,
)
print("example Search:")
print(example_search_result)

# example_search = example_qdrant_client.similarity_search(example_question, k=1, with_payload=True)
#
# example_result = qa_chain.run(example_question)
# print("===== 답변 =====")
# print(example_result)

#
# definition_question = "마우스를 올렸을 때 추가 정보를 보여주는 작은 팝업을 뭐라고 부르나요?"
# definition_search = example_qdrant_client.similarity_search(definition_question, k=1)
# print("Definition Search:")
# print(definition_search)



# ----------------------------
# 3. RetrievalQA 체인 생성
# ----------------------------
# definition_retriever = definition_qdrant_client.as_retriever()  # Qdrant에서 문서 검색
# qa_chain = RetrievalQA.from_chain_type(
#     llm=chat_model,
#     chain_type="stuff",  # 간단하게 모든 문서를 하나로 합쳐 전달
#     retriever=definition_retriever,
# )

# ----------------------------
# 4. 질문 쿼리
# ----------------------------
# definition_question = "마우스를 올렸을 때 추가 정보를 보여주는 작은 팝업을 뭐라고 부르나요?"
# definition_result = qa_chain.run(definition_question)
#
# print("===== 답변 =====")
# print(definition_result)

# example_retriever = example_qdrant_client.as_retriever()  # Qdrant에서 문서 검색
# qa_chain = RetrievalQA.from_chain_type(
#     llm=chat_model,
#     chain_type="stuff",  # 간단하게 모든 문서를 하나로 합쳐 전달
#     retriever=example_retriever,
# )
# ----------------------------
# 4. 질문 쿼리
# ----------------------------


# from langchain_community.chat_models import ChatOpenAI
# from langchain.embeddings.openai import OpenAIEmbeddings
# from langchain.chains import RetrievalQA
# from langchain_qdrant import QdrantVectorStore
# from qdrant_client.models import PointStruct

# ----------------------------
# 1. OpenAI LLM 클라이언트 설정
# ----------------------------
# chat_model = ChatOpenAI(
#     model_name="gpt-3.5-turbo-0125",  # 또는 "gpt-4" 등
# )

# definition_qdrant_client = QdrantVectorStore.from_existing_collection(
#     embedding=OpenAIEmbeddings(model="text-embedding-3-small"),
#     url="https://1496a69c-9ea2-4fca-aaf4-7f09f6cb2e71.us-west-2-0.aws.cloud.qdrant.io:6333",
#     api_key="eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIn0.JqO8TmilPc9S_SZiABjmZm3xNQH9FIY9EYaI_YIem9o",
#     collection_name="definition_embeddings",
# )
#
# example_qdrant_client = QdrantVectorStore.from_existing_collection(
#     embedding=OpenAIEmbeddings(model="text-embedding-3-small"),
#     url="https://1496a69c-9ea2-4fca-aaf4-7f09f6cb2e71.us-west-2-0.aws.cloud.qdrant.io:6333",
#     api_key="eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIn0.JqO8TmilPc9S_SZiABjmZm3xNQH9FIY9EYaI_YIem9o",
#     collection_name="example_embeddings",
# )
#