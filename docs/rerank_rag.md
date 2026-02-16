# RAG with Reranking

**Description:**
Retrieve many documents, rerank them (using a model or heuristic), then generate using the best.

**Use Case:**
Improved answer quality by using the most relevant documents.

**Code Example:**
```python
from langchain.chains import RetrievalQA
from langchain.llms import OpenAI
from langchain.vectorstores import FAISS
from langchain.embeddings import OpenAIEmbeddings
from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import LLMRerank

docs = ["Quantum computing is a type of computation..."]
vectorstore = FAISS.from_texts(docs, OpenAIEmbeddings())
retriever = vectorstore.as_retriever()
llm = OpenAI()
reranker = LLMRerank(llm=llm)
compression_retriever = ContextualCompressionRetriever(
    base_compressor=reranker, base_retriever=retriever
)
rag_chain = RetrievalQA.from_chain_type(llm=llm, retriever=compression_retriever)
query = "What is quantum computing?"
result = rag_chain.run(query)
print(result)
```
