
"""
Mesauring realibility of ai powered application such as 
-sucess rate
-failure rate
-retry rate 


fouther
-point of failure each component like retrieval generator emb api ... etc """


import sys
from pathlib import Path
import json
import os
import math
import time


PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from testing_model.test1 import LocalOllamaDeepEvalModel
from Src.rag_pipline import RAGPipeline

from dotenv import load_dotenv

load_dotenv()



QUESTIONS = [
    "What is the difference between reference-based and reference-free evals?",
    "Explain what faithfulness measures in a RAG pipeline.",
    "How does the G-Eval metric assign a score?",
    "What is MMLU and why is contamination a problem?",
]

REPEAT = 5
MAX_RETRIES = 3

BACKOFF_SEC = 30


class Reliablility:

    def __init__(self):
        self.calls = 0
        self.sucess = 0
        self.failure = 0
        self.retries =0



def call_with_retries(pipline,reliablilty):

        reliablilty.calls+=1

        for attempt in range(MAX_RETRIES+1):
            try:
                result = pipline()

                reliablilty.sucess+=1

                return result


            except Exception as ex:

                if attempt < MAX_RETRIES:
                    reliablilty.retries+=1

                    time.sleep(
                        BACKOFF_SEC*(2**attempt)  #if api fail do not do back of linear line 30-30-30  better do exponenntial  30-60-120... like this 
                    )

                else:
                    reliablilty.failure+=1

                    print(
                        f"FAILED AFTER {MAX_RETRIES} \n\nretries{ex}"
                    )

                    return None




def run_eval_benchmark(pipline):

        ReliablilityY = Reliablility()

        print("Measuring Reliablility ....")


        for question in QUESTIONS:

            for _ in range(REPEAT):

                call_with_retries(lambda:pipline.invoke(question),
                                  reliablilty=ReliablilityY)


        return ReliablilityY



def report(reliability):

    if reliability.calls == 0:
        success_rate = 0
    else:
        success_rate = reliability.sucess / reliability.calls

    print(f"Total calls: {reliability.calls}")
    print(f"Successful calls: {reliability.sucess}")
    print(f"Failed calls: {reliability.failure}")
    print(f"Retries: {reliability.retries}")
    print(f"Success rate: {success_rate:.2%}")

    if success_rate >= 0.99:
        print("Reliability: Excellent")

    elif success_rate >= 0.95:
        print("Reliability: Good")

    elif success_rate >= 0.90:
        print("Reliability: Acceptable")

    else:
        print("Reliability: Poor")

def main():
    pipline = RAGPipeline()

    reliability = run_eval_benchmark(
        pipline=pipline
    )

    report(reliability)


if __name__ == "__main__":
    main()
