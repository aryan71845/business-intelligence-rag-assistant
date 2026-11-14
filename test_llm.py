import requests

url = "http://localhost:11434/api/generate"

data = {
    "model": "llama3.2:3b",
    "prompt": "Explain what RAG is in simple terms.",
    "stream": False
}

response = requests.post(url, json=data)

result = response.json()

print(result["response"])