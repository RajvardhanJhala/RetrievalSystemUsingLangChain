# Updated imports for LangChain v0.2
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

#1.Load a document about AI
print("Loading document...")
loader = WebBaseLoader("https://python.langchain.com/v0.2/docs/introduction/")
documents = loader.load()

#2.Split the document into chunks
print("Splitting text...")
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = text_splitter.split_documents(documents)    

#3.Set up the local Hugging Face embedding model
print("Downloading/Loading embedding model (this may take a minute the first time)...")
embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

#4. Create a vector store
print("Creating vector store...")
vector_store = Chroma.from_documents(documents=chunks, embedding=embedding_model)

#5. Create a retriever
retriever = vector_store.as_retriever(search_kwargs={"k": 3})

#6. Define a function to search for relevant information
def search_documents(query, top_k=3):
    """Search for documents relevant to a query"""
    docs = retriever.invoke(query)
    return docs[:top_k]

#7. Test with a few queries
test_queries = [
    "What is LangChain?",
    "How do retrievers work?",
    "Why is document splitting important?"
]

print("\n--- Running Queries ---")
for query in test_queries:
    print(f"\nQuery: {query}")
    results = search_documents(query)
    for i, doc in enumerate(results):
        clean_text = " ".join(doc.page_content.split())
        print(f"Result {i+1}: {clean_text[:200]}...")