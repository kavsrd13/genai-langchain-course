import asyncio
import os
import json
import traceback
import sys
from dotenv import load_dotenv
from openai import OpenAI
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

# Ensure stdout uses UTF-8 encoding to prevent UnicodeEncodeError on Windows
if sys.platform.startswith("win"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        import io
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

# Load environment variables from the local .env first, falling back to the parent directory's .env file
load_dotenv()
load_dotenv(dotenv_path="../.env")

# Configure the base URL for Azure OpenAI
endpoint = os.getenv("AZURE_OPENAI_ENDPOINT", "")
base_url = os.getenv("AZURE_OPENAI_BASE_URL")

if not base_url and endpoint:
    endpoint = endpoint.rstrip("/")
    # Accept either the resource root or an endpoint that already ends in /openai/v1
    if not endpoint.endswith("/openai/v1"):
        endpoint += "/openai/v1"
    base_url = f"{endpoint}/"

client = OpenAI(
    api_key=os.environ.get("AZURE_OPENAI_API_KEY"),
    base_url=base_url,
)

model_deployment = os.environ.get("AZURE_OPENAI_DEPLOYMENT")
mcp_server_url = os.environ.get("MCP_SERVER_URL", "http://localhost:8011/mcp")

async def main():
    print(f"Using model deployment: {model_deployment}")
    print(f"Connecting to local MCP server: {mcp_server_url}")
    
    # 1. Connect to the local MCP server via streamable HTTP
    async with streamable_http_client(mcp_server_url) as (read_stream, write_stream, _):
        async with ClientSession(read_stream, write_stream) as session:
            # Initialize the session
            await session.initialize()
            
            # 2. Get the tools defined in the MCP server
            mcp_tools_response = await session.list_tools()

            # 3. Get/Render the MCP Prompt
            messages = []
            print("\n--- Showcasing & Using MCP Prompts ---")
            try:
                prompts_response = await session.list_prompts()
                print(f"Available Prompts: {[p.name for p in prompts_response.prompts]}")
                if prompts_response.prompts:
                    prompt = prompts_response.prompts[0]
                    prompt_name = prompt.name
                    # Only pass arguments the prompt actually declares
                    declared_args = {a.name for a in (prompt.arguments or [])}
                    prompt_args = {"topic": "MCP"} if "topic" in declared_args else None
                    print(f"Fetching prompt '{prompt_name}' with arguments={prompt_args}...")
                    prompt_result = await session.get_prompt(prompt_name, arguments=prompt_args)
                    print(f"Rendered Prompt messages:")
                    for msg in prompt_result.messages:
                        text_val = msg.content.text if hasattr(msg.content, "text") else str(msg.content)
                        print(f"  [{msg.role}]: {text_val}")
                        messages.append({
                            "role": msg.role,
                            "content": text_val
                        })
            except Exception as e:
                print(f"Failed to fetch prompts: {e}")
            
            # Fallback if prompt fetching fails or no prompts exist
            if not messages:
                print("Using fallback message.")
                messages = [
                    {
                        "role": "user", 
                        "content": "Suggest a short course for learning MCP. Use the course server."
                    }
                ]
            print("--------------------------------------\n")
            
            # 4. Convert MCP tools to OpenAI tool format
            openai_tools = []
            for tool in mcp_tools_response.tools:
                openai_tools.append({
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.inputSchema
                    }
                })

            print("Sending request to OpenAI...")
            
            # 4. First call to OpenAI (Standard Chat Completions)
            response = client.chat.completions.create(
                model=model_deployment,
                messages=messages,
                tools=openai_tools,
                tool_choice="auto"
            )

            response_message = response.choices[0].message
            tool_calls = response_message.tool_calls

            # 5. If the model wants to call a tool, we handle it locally
            if tool_calls:
                assistant_tool_call_message = {
                    "role": "assistant",
                    "content": response_message.content or "",
                    "tool_calls": [
                        {
                            "id": tool_call.id,
                            "type": "function",
                            "function": {
                                "name": tool_call.function.name,
                                "arguments": tool_call.function.arguments,
                            },
                        }
                        for tool_call in tool_calls
                    ],
                }
                messages.append(assistant_tool_call_message)
                
                for tool_call in tool_calls:
                    function_name = tool_call.function.name
                    function_args = json.loads(tool_call.function.arguments)
                    
                    print(f"Executing MCP Tool locally: {function_name}({function_args})")
                    
                    # Call the tool through our MCP session
                    try:
                        result = await session.call_tool(function_name, function_args)
                        tool_text_parts = [c.text for c in result.content if hasattr(c, "text")]
                        tool_output = "\n".join(tool_text_parts) if tool_text_parts else str(result.content)
                        
                        # Add the tool result to the conversation
                        messages.append({
                            "tool_call_id": tool_call.id,
                            "role": "tool",
                            "name": function_name,
                            "content": tool_output,
                        })
                    except Exception as e:
                        print(f"Error calling tool: {e}")
                        messages.append({
                            "tool_call_id": tool_call.id,
                            "role": "tool",
                            "name": function_name,
                            "content": f"Error: {str(e)}",
                        })

                # 6. Send the tool results back to the model for the final answer
                final_response = client.chat.completions.create(
                    model=model_deployment,
                    messages=messages,
                )
                print("\nFinal Assistant Response:")
                print(final_response.choices[0].message.content)
            else:
                print("\nAssistant Response (No tools were called):")
                print(response_message.content)

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
    except Exception as e:
        print(f"Failed to run agent: {e}")
        traceback.print_exc()

