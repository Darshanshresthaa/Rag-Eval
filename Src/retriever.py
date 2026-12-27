import os
import re
from pathlib import Path
import glob

from dotenv import load_dotenv
from langchain_mistralai import ChatMistralAI
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings



load_dotenv()

# Always find data/ and chroma-db/ inside the project folder,
# no matter which folder you run the script from.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = str(PROJECT_ROOT / "data")
DB_DIR = str(PROJECT_ROOT / "chroma-db")
EMBEDDING_MODEL ="sentence-transformers/all-mpnet-base-v2"




def load_transcripts(data_dir):
    docs = []

    for path in glob.glob(f"{data_dir}/*.vtt"):
        lines = []

        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()

            #   remove header and timestamp
                if not line or line == "WEBVTT" or "-->" in line:
                    continue

                lines.append(line)

        text = " ".join(lines)

        
        match = re.search(r"Session[ _]*(\d+)", path)
        session = match.group(1) if match else "unknown"

        docs.append(
            Document(
                page_content=text,
                metadata={
                    "session": session,
                    "source": path
                }
            )
        )

    return docs



def load_store():

    embeddings = HuggingFaceEmbeddings(
        model = EMBEDDING_MODEL
    )

    if os.path.exists(DB_DIR):
        return Chroma(
            persist_directory=DB_DIR,
            embedding_function=embeddings,
        )

    docs = load_transcripts(DATA_DIR)

    chunks = RecursiveCharacterTextSplitter(
        chunk_size= 900,
        chunk_overlap = 250,
    ).split_documents(docs)


    return Chroma.from_documents(chunks,embeddings,persist_directory=DB_DIR)


def build_retriever(query):
    store = load_store() 
    return store.similarity_search_with_relevance_scores(
            query,
            k=5
        )



if __name__ == "__main__":

    results = build_retriever(
        "What is reference based eval"
    )

    for doc, score in results:
        print("Score:", score)
        print("Session:", doc.metadata["session"])
        print("Source:", doc.metadata["source"])
        print("Text:", doc.page_content)
        print("-" * 80)