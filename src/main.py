import sys
import os
import uuid
from langchain_core.messages import HumanMessage

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.graph import build_graph

def main():
    print("Initializing ROSBOT (ROS 2 local RAG assistant)...")
    app = build_graph()
    
    # Generate a session ID
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}
    
    print(f"Agent ready. Session ID: {thread_id}")
    print("Type 'exit' to quit. Type 'new' to start a new session.")
    
    while True:
        try:
            user_input = input("\nUser: ")
            if user_input.lower() in ["exit", "quit", "q"]:
                print("Goodbye!")
                break
            
            if user_input.lower() == "new":
                thread_id = str(uuid.uuid4())
                config = {"configurable": {"thread_id": thread_id}}
                print(f"New session started: {thread_id}")
                continue
                
            if not user_input.strip():
                continue
                
            print("Thinking...", end="", flush=True)
            print("\n") # Newline for streaming output to start cleanly
            
            # Run the graph
            # The StreamingStdOutCallbackHandler in nodes.py will print the answer HERE
            inputs = {"messages": [HumanMessage(content=user_input)]}
            result = app.invoke(inputs, config=config)
            
            # Clear "Thinking..." line (Visual cleanup)
            # print("\r" + " " * 20 + "\r", end="") 
            
            # Only print the Sources at the end
            if "documents" in result and result["documents"]:
                print("\n\nSources:")
                for doc in result["documents"][:3]: 
                    meta = doc.metadata
                    source = meta.get("path") or meta.get("url") or meta.get("title")
                    print(f"- [{meta.get('corpus')}] {source}")
                    
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"\nError: {e}")

if __name__ == "__main__":
    main()
