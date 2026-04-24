import vertexai
from vertexai.generative_models import GenerativeModel

vertexai.init(project="rag-pipeline-demo-494301", location="us-central1")

# Try these one at a time
for model_name in [
    "gemini-2.0-flash",
    "gemini-2.0-flash-lite",
    "gemini-1.5-flash",
    "gemini-1.5-flash-001",
    "gemini-1.5-pro",
]:
    try:
        model = GenerativeModel(model_name)
        response = model.generate_content("Say hello")
        print(f"✓ {model_name} works")
        break
    except Exception as e:
        print(f"✗ {model_name}: {e}")