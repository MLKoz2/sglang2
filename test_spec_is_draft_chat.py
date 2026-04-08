import urllib.request
import json
import subprocess
import time
import sys

print("Starting server...")
server = subprocess.Popen([
    "python3", "-m", "sglang.launch_server",
    "--model", "Jack0/Qwen2.5-0.5B-Instruct",
    "--speculative-algorithm", "EAGLE",
    "--speculative-draft-model-path", "Jack0/Qwen2.5-0.5B-Instruct", 
    "--speculative-num-steps", "3",
    "--port", "33333",
    "--disable-cuda-graph",
], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)

time.sleep(60) # wait for server to start

try:
    req = urllib.request.Request(
        "http://localhost:33333/v1/chat/completions",
        data=json.dumps({
            "model": "Jack0/Qwen2.5-0.5B-Instruct",
            "messages": [{"role": "user", "content": "The capital of France is"}],
            "temperature": 0,
            "max_tokens": 16,
            "stream": True,
        }).encode('utf-8'),
        headers={'Content-Type': 'application/json'},
        method='POST'
    )
    with urllib.request.urlopen(req) as response:
        prev_txt = 0
        prev_id = 0
        text_so_far = ""
        for chunk in response:
            chunk = chunk.decode("utf-8")
            if chunk and chunk.startswith("data:"):
                if chunk == "data: [DONE]\n" or chunk == "data: [DONE]":
                    break
                data = json.loads(chunk[5:].strip("\n"))
                delta = data["choices"][0]["delta"]
                new_text = delta.get("content", "")
                text_so_far += new_text
                
                sglext = data.get("sglext", {}) or {}
                spec_is_draft = sglext.get("spec_is_draft", [])
                
                if new_text or spec_is_draft:
                    new_drafts = spec_is_draft[prev_id:]
                    print(f"Draft: {new_drafts}, Text: {new_text!r}")
                    prev_id = len(spec_is_draft)
except Exception as e:
    print(f"Error: {e}")
    server.terminate()
    print("Server output:")
    print(server.communicate()[0].decode('utf-8'))
finally:
    server.terminate()
