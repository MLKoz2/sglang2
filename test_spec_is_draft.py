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
        "http://localhost:33333/generate",
        data=json.dumps({
            "text": "The capital of France is",
            "sampling_params": {
                "temperature": 0,
                "max_new_tokens": 16,
            },
            "stream": True,
        }).encode('utf-8'),
        headers={'Content-Type': 'application/json'},
        method='POST'
    )
    with urllib.request.urlopen(req) as response:
        prev_txt = 0
        prev_id = 0
        for chunk in response:
            chunk = chunk.decode("utf-8")
            if chunk and chunk.startswith("data:"):
                if chunk == "data: [DONE]\n" or chunk == "data: [DONE]":
                    break
                data = json.loads(chunk[5:].strip("\n"))
                output = data["text"]
                meta = data.get("meta_info", {})
                spec_is_draft = meta.get("spec_is_draft", [])
                output_ids = data["output_ids"]
                
                new_text = output[prev_txt:]
                new_ids = output_ids[prev_id:]
                new_drafts = spec_is_draft[prev_id:]
                
                print(f"Tokens: {new_ids}, Draft: {new_drafts}, Text: {new_text!r}")
                prev_txt = len(output)
                prev_id = len(output_ids)
except Exception as e:
    print(f"Error: {e}")
    server.terminate()
    print("Server output:")
    print(server.communicate()[0].decode('utf-8'))
finally:
    server.terminate()
