import argparse
import sys
import json
import urllib.request
import urllib.error

def main():
    parser = argparse.ArgumentParser(description="Local AI OS — Interactive CLI Client")
    parser.add_argument("--port", type=int, default=8082, help="Port of the running Local AI OS server")
    parser.add_argument("--session", type=str, default="cli_session", help="Session ID for memory context")
    parser.add_argument("--temperature", type=float, default=0.7, help="Text generation temperature")
    parser.add_argument("--top_p", type=float, default=0.9, help="Top-P nucleus sampling threshold")
    parser.add_argument("--top_k", type=int, default=40, help="Top-K sampling cutoff")
    parser.add_argument("--min_p", type=float, default=None, help="Min-P sampling threshold")
    parser.add_argument("--frequency_penalty", type=float, default=0.0, help="Frequency penalty coefficient")
    parser.add_argument("--presence_penalty", type=float, default=0.0, help="Presence penalty coefficient")
    args = parser.parse_args()

    url = f"http://localhost:{args.port}/api/chat"
    
    print("\033[94m========================================================\033[0m")
    print("\033[92m🤖 LOCAL AI OPERATING SYSTEM CLI CLIENT READY\033[0m")
    print(f"Connecting to server: \033[93m{url}\033[0m")
    print("Type \033[91m'exit'\033[0m or \033[91m'quit'\033[0m to close the session.")
    print("\033[94m========================================================\033[0m\n")

    while True:
        try:
            query = input("\033[1mYou ➜ \033[0m").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break

        if not query:
            continue

        if query.lower() in ("exit", "quit"):
            print("Goodbye!")
            break

        payload = {
            "query": query,
            "session_id": args.session,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "top_k": args.top_k,
            "min_p": args.min_p,
            "frequency_penalty": args.frequency_penalty,
            "presence_penalty": args.presence_penalty
        }
        
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST"
        )

        try:
            with urllib.request.urlopen(req) as res:
                data = json.loads(res.read().decode("utf-8"))
                
                # Print reasoning steps if present
                if "timeline" in data:
                    print("\n\033[90m🧠 [Reasoning Timeline]:\033[0m")
                    for step in data["timeline"]:
                        step_type = step.get("type", "step")
                        title = step.get("title", "")
                        details = step.get("details", "")
                        print(f"  • \033[95m{title}\033[0m ({step_type}): {details}")
                    print()
                
                # Print response
                response_text = data.get("response", "")
                print(f"\033[92mAssistant ➜\033[0m {response_text}\n")
                
        except urllib.error.URLError as e:
            print(f"\033[91mError connecting to server:\033[0m {e}")
            print(f"Make sure the server is running on port {args.port} using: \033[93mpython -m assistant.server\033[0m\n")
            break
        except Exception as e:
            print(f"\033[91mAn unexpected error occurred:\033[0m {e}\n")

if __name__ == "__main__":
    main()
