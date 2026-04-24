# import vertexai
# from vertexai.generative_models import GenerativeModel
# from config import PROJECT_ID, REGION, GENERATIVE_MODEL

# vertexai.init(project=PROJECT_ID, location=REGION)

# def generate_answer(query: str, context_chunks: list[str]) -> str:
#     model = GenerativeModel(GENERATIVE_MODEL)
#     context = "\n\n---\n\n".join(context_chunks)
#     prompt = f"""You are a financial analyst assistant. Answer the user's question 
# using only the context provided from SEC filings below. If the answer is not 
# in the context, say "I don't have enough information to answer that."

# Context:
# {context}

# Question: {query}

# Answer:"""
#     response = model.generate_content(prompt)
#     return response.text

## NOTE: trying out using gemini API instead

import os
import google.generativeai as genai
from config import GENERATIVE_MODEL

genai.configure(api_key=os.environ["GEMINI_API_KEY"])

def generate_answer(query: str, context_chunks: list[str]) -> str:
    model = genai.GenerativeModel("gemini-2.5-flash")
    context = "\n\n---\n\n".join(context_chunks)
    prompt = f"""You are a financial analyst assistant. Answer the user's question 
using only the context provided from SEC filings below. If the answer is not 
in the context, say "I don't have enough information to answer that."

Context:
{context}

Question: {query}

Answer:"""
    response = model.generate_content(prompt)
    return response.text