import sys
from pathlib import Path

# Project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))



from sentence_transformers import CrossEncoder

from Src.retriever import load_store

from langsmith import traceable



from dotenv import load_dotenv

load_dotenv()




CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class Reranking:
    def __init__(self,fetch=10,top_k=5):
        self.fetch = fetch
        self.top_k = top_k
        self.cross_encoder = CrossEncoder(CROSS_ENCODER_MODEL)
        self.store = load_store()


    @traceable(run_type="retriever",
    name="CrossEncoder_Reranker"
    )
    def invoke(self, query):

        candidates = self.store.similarity_search(query, k=self.fetch)

        pairs = []
        for candidate in candidates:
            pairs.append((query, candidate.page_content))


        scores = self.cross_encoder.predict(pairs)

        reranked_candidates = sorted(
            zip(candidates, scores), key=lambda x: x[1], reverse=True
        )

        top_k_candidates =[]

        for candidate, score in reranked_candidates[: self.top_k]:
            top_k_candidates.append(candidate.page_content)


        return top_k_candidates
    