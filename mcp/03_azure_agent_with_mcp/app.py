import asyncio
import os
import sys
import json
import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv
from openai import OpenAI
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

# Ensure stdout uses UTF-8 encoding to prevent encoding issues on Windows
if sys.platform.startswith("win"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        import io
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

# Load environment variables
load_dotenv()
load_dotenv(dotenv_path="../.env")

# Set up page configurations
st.set_page_config(
    page_title="MCP Agent",
    page_icon="💼",
    layout="wide",
    initial_sidebar_state="expanded"
)

STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
os.makedirs(STATIC_DIR, exist_ok=True)


# Custom Premium Styling
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }
    
    .main-title {
        background: linear-gradient(135deg, #2563eb, #3b82f6, #06b6d4);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.5rem;
        font-weight: 800;
        margin-bottom: 25px;
    }
    
    .status-pill {
        display: inline-flex;
        align-items: center;
        padding: 4px 12px;
        border-radius: 9999px;
        font-size: 0.85rem;
        font-weight: 600;
    }
    
    .status-connected {
        background-color: #ecfdf5;
        color: #047857;
    }
    
    .status-disconnected {
        background-color: #fef2f2;
        color: #b91c1c;
    }
    
    .sidebar-header {
        font-size: 1.1rem;
        font-weight: 700;
        margin-top: 15px;
        margin-bottom: 10px;
        color: #1e293b;
        border-bottom: 2px solid #f1f5f9;
        padding-bottom: 5px;
    }
    
    .tool-card {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 12px;
        margin-bottom: 10px;
    }
    
    .tool-name {
        font-weight: 700;
        color: #2563eb;
        font-size: 0.95rem;
        margin-bottom: 4px;
    }
    
    .tool-desc {
        font-size: 0.8rem;
        color: #475569;
    }
    
    .log-box {
        background-color: #0f172a;
        color: #e2e8f0;
        font-family: monospace;
        padding: 12px;
        border-radius: 8px;
        margin: 10px 0;
        font-size: 0.85rem;
        border-left: 4px solid #3b82f6;
    }
</style>
""", unsafe_allow_html=True)

# Configure credentials
endpoint = os.getenv("AZURE_OPENAI_ENDPOINT", "")
base_url = os.getenv("AZURE_OPENAI_BASE_URL")
if not base_url and endpoint:
    if not endpoint.endswith("/"):
        endpoint += "/"
    base_url = f"{endpoint}openai/v1/"

api_key = os.getenv("AZURE_OPENAI_API_KEY")
model_deployment = os.getenv("AZURE_OPENAI_DEPLOYMENT")
mcp_server_url = os.getenv("MCP_SERVER_URL", "http://localhost:8009/mcp")

# Sidebar - Settings and Server Inspection
st.sidebar.markdown("<div class='sidebar-header'>📡 MCP Server Details</div>", unsafe_allow_html=True)
st.sidebar.text_input("Server Endpoint", value=mcp_server_url, key="server_url_input", disabled=True)

# Check Server Status
@st.cache_data(ttl=5)
def inspect_mcp_server(url):
    async def _inspect():
        try:
            async with streamable_http_client(url) as (read_stream, write_stream, _):
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    tools_resp = await session.list_tools()
                    prompts_resp = await session.list_prompts()
                    return {
                        "connected": True,
                        "tools": [{"name": t.name, "description": t.description} for t in tools_resp.tools],
                        "prompts": [{"name": p.name, "description": p.description} for p in prompts_resp.prompts]
                    }
        except Exception as e:
            return {"connected": False, "error": str(e), "tools": [], "prompts": []}
    return asyncio.run(_inspect())

server_status = inspect_mcp_server(mcp_server_url)

if server_status["connected"]:
    st.sidebar.markdown('<span class="status-pill status-connected">● Connected</span>', unsafe_allow_html=True)
    
    st.sidebar.markdown("<div class='sidebar-header'>🛠️ Exposed Tools</div>", unsafe_allow_html=True)
    for tool in server_status["tools"]:
        st.sidebar.markdown(f"""
        <div class="tool-card">
            <div class="tool-name">{tool['name']}</div>
            <div class="tool-desc">{tool['description']}</div>
        </div>
        """, unsafe_allow_html=True)
        
    st.sidebar.markdown("<div class='sidebar-header'>💡 Reusable Prompts</div>", unsafe_allow_html=True)
    for prompt in server_status["prompts"]:
        st.sidebar.markdown(f"""
        <div class="tool-card">
            <div class="tool-name">{prompt['name']}</div>
            <div class="tool-desc">{prompt.get('description', 'No description available')}</div>
        </div>
        """, unsafe_allow_html=True)
else:
    st.sidebar.markdown('<span class="status-pill status-disconnected">● Offline</span>', unsafe_allow_html=True)
    st.sidebar.error(f"Could not connect: {server_status.get('error')}")

# Fetch customer profiles from MCP Server
async def fetch_customer_profiles(url):
    try:
        async with streamable_http_client(url) as (read_stream, write_stream, _):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                resp = await session.read_resource("customer://profiles")
                data = json.loads(resp.contents[0].text)
                return data
    except Exception:
        return [{"username": "krishna", "name": "Krishna"}]

@st.cache_data(ttl=5)
def get_customer_profiles_list(url):
    try:
        return asyncio.run(fetch_customer_profiles(url))
    except Exception:
        return [{"username": "krishna", "name": "Krishna"}]

# Customer Login Selector in Sidebar
if server_status["connected"]:
    st.sidebar.markdown("<div class='sidebar-header'>👤 Logged-in Customer</div>", unsafe_allow_html=True)
    profiles_list = get_customer_profiles_list(mcp_server_url)
    profile_options = {p["name"]: p["username"] for p in profiles_list}
    selected_name = st.sidebar.selectbox("Select Customer Profile", options=list(profile_options.keys()))
    selected_username = profile_options.get(selected_name, "krishna")
else:
    selected_username = "krishna"

# Main Interface
st.markdown("<h1 class='main-title'>MCP agent</h1>", unsafe_allow_html=True)

# Helper to check if string looks like HTML
def is_html(text):
    if not text:
        return False
    stripped = text.strip()
    return (
        stripped.startswith("<!DOCTYPE html>") or 
        stripped.startswith("<html") or 
        "</html>" in stripped or 
        ("<style>" in stripped and ("<div" in stripped or "<body" in stripped))
    )

# Helper to extract ```html ... ``` blocks from markdown text
def extract_and_strip_html_blocks(text):
    if not text:
        return text, []
    import re
    html_block_pattern = re.compile(r'```html\s*(.*?)\s*```', re.DOTALL | re.IGNORECASE)
    html_blocks = []
    
    def replace_match(match):
        html_blocks.append(match.group(1))
        return ""
        
    cleaned_text = html_block_pattern.sub(replace_match, text)
    cleaned_text = re.sub(r'\n{3,}', '\n\n', cleaned_text).strip()
    return cleaned_text, html_blocks

# Chat History state
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display Messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant" and is_html(msg["content"]):
            components.html(msg["content"], height=320, scrolling=True)
        else:
            st.markdown(msg["content"])
        
        # If there's an associated ticket download, render it
        if "ticket_id" in msg and "ticket_content" in msg:
            st.download_button(
                label=f"📥 Download Ticket {msg['ticket_id']}",
                data=msg["ticket_content"],
                file_name=f"ticket_{msg['ticket_id']}.txt",
                mime="text/plain",
                key=f"dl_{msg['ticket_id']}_{msg['role']}"
            )
        
        # If there's an associated widget, render it
        if "widget_html" in msg:
            components.html(msg["widget_html"], height=300, scrolling=False)

# Async execution runner
async def execute_agent_flow(user_prompt, username):
    logs = []
    widget_html = None
    structured_data = None
    ticket_id_found = None
    
    # 1. Connect to MCP
    logs.append(f"Connecting to MCP Server at: {mcp_server_url}")
    try:
        async with streamable_http_client(mcp_server_url) as (read_stream, write_stream, _):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                
                # Fetch available tools
                mcp_tools = await session.list_tools()
                openai_tools = []
                mcp_tools_map = {}
                for tool in mcp_tools.tools:
                    mcp_tools_map[tool.name] = tool
                    openai_tools.append({
                        "type": "function",
                        "function": {
                            "name": tool.name,
                            "description": tool.description,
                            "parameters": tool.inputSchema
                        }
                    })
                
                # Fetch customer profile resource to inject context (to answer customer complaints)
                logs.append(f"Setting active customer context for '{username}'...")
                try:
                    await session.call_tool("set_active_customer", {"username": username})
                    profile_resp = await session.read_resource("customer://profile")
                    profile_text = profile_resp.contents[0].text
                except Exception as pe:
                    logs.append(f"Failed to set active customer or read customer profile resource: {pe}")
                    profile_text = f"Customer profile info for username '{username}' unavailable."

                
                # 2. Call OpenAI
                client = OpenAI(api_key=api_key, base_url=base_url)
                conv_messages = [
                    {
                        "role": "system",
                        "content": (
                            "You are a helpful customer support agent named 'MCP agent'. "
                            "You are helping the current customer based on their profile data:\n"
                            f"{profile_text}\n\n"
                            "GUIDELINES:\n"
                            "1. Address the customer by name matching the Name field in their profile details.\n"
                            "2. If they complain or want to file a support ticket, you MUST call 'create_support_ticket' "
                            "with their customer info (Name, Email, City from the profile details) and their complaint. "
                            "When the ticket is created, you MUST print the ticket number (e.g. TCK-1001) and provide a markdown download "
                            "link to the ticket text file. The download link URL MUST be exactly: http://localhost:8501/app/static/TCK-XXXX.txt "
                            "where TCK-XXXX is the created ticket ID. Example link text: '[Download Ticket Text File](http://localhost:8501/app/static/TCK-1002.txt)'.\n"
                            "3. If they inquire about local weather, or if you suspect weather conditions might be affecting "
                            "their service tier in their city (from the profile details), you MUST use 'show_weather_widget' to check.\n"
                            "4. When a widget tool is executed, keep your final text response extremely brief (one short sentence, "
                            "e.g., 'Here is the live weather dashboard') and do NOT write out raw HTML or markdown code blocks "
                            "representing the HTML code."
                        )
                    },
                    {"role": "user", "content": user_prompt}
                ]
                
                logs.append("Sending prompt to Azure OpenAI...")
                response = client.chat.completions.create(
                    model=model_deployment,
                    messages=conv_messages,
                    tools=openai_tools,
                    tool_choice="auto"
                )
                
                response_msg = response.choices[0].message
                tool_calls = response_msg.tool_calls
                
                # 3. Handle Tool Calls
                if tool_calls:
                    assistant_msg = {
                        "role": "assistant",
                        "content": response_msg.content or "",
                        "tool_calls": [
                            {
                                "id": tc.id,
                                "type": "function",
                                "function": {
                                    "name": tc.function.name,
                                    "arguments": tc.function.arguments,
                                }
                            } for tc in tool_calls
                        ]
                    }
                    conv_messages.append(assistant_msg)
                    
                    for tc in tool_calls:
                        func_name = tc.function.name
                        func_args = json.loads(tc.function.arguments)
                        
                        logs.append(f"Executing tool '{func_name}' locally with args: {func_args}")
                        
                        # Call tool on server
                        tool_result = await session.call_tool(func_name, func_args)
                        
                        # Handle ticket extraction if it's the create_support_ticket tool
                        if func_name == "create_support_ticket":
                            text_parts = [c.text for c in tool_result.content if hasattr(c, "text")]
                            tool_text = "\n".join(text_parts) if text_parts else str(tool_result.content)
                            import re
                            match = re.search(r'TCK-\d+', tool_text)
                            if match:
                                ticket_id_found = match.group(0)
                                logs.append(f"Found ticket ID {ticket_id_found} from tool result.")
                                try:
                                    tickets_file = "tickets.txt"
                                    if os.path.exists(tickets_file):
                                        with open(tickets_file, "r", encoding="utf-8") as tf:
                                            tickets_data = tf.read()
                                        
                                        # Extract the ticket block
                                        blocks = tickets_data.split("========================================")
                                        ticket_entry_str = None
                                        for block in blocks:
                                            if f"Ticket Number: {ticket_id_found}" in block:
                                                ticket_entry_str = f"========================================{block}========================================"
                                                break
                                        
                                        if ticket_entry_str:
                                            os.makedirs(STATIC_DIR, exist_ok=True)
                                            static_file_path = os.path.join(STATIC_DIR, f"{ticket_id_found}.txt")
                                            with open(static_file_path, "w", encoding="utf-8") as sf:
                                                sf.write(ticket_entry_str.strip())
                                            logs.append(f"Successfully copied ticket {ticket_id_found} to {static_file_path}")
                                        else:
                                            logs.append(f"Ticket block for {ticket_id_found} not found in tickets.txt")
                                except Exception as te:
                                    logs.append(f"Error copying ticket details: {te}")
                        
                        # Check for structuredContent (MCP Apps feature)
                        if hasattr(tool_result, "structuredContent") and tool_result.structuredContent:
                            structured_data = tool_result.structuredContent
                            
                        # Also check if tool has UI metadata
                        tool_meta = getattr(mcp_tools_map.get(func_name), "meta", {})
                        resource_uri = None
                        if tool_meta and "ui" in tool_meta and "resourceUri" in tool_meta["ui"]:
                            resource_uri = tool_meta["ui"]["resourceUri"]
                        
                        # Fetch the HTML widget resource from the server if both exist
                        if resource_uri and structured_data:
                            logs.append(f"Fetching app resource: {resource_uri}")
                            try:
                                resource_resp = await session.read_resource(resource_uri)
                                raw_html = resource_resp.contents[0].text
                                
                                # Inject structuredContent as a mocked window global
                                widget_html = f"""
                                <script>
                                    window.MOCKED_TOOL_RESULT = {json.dumps(structured_data)};
                                </script>
                                {raw_html}
                                """
                                logs.append("Successfully loaded MCP App widget.")
                            except Exception as re:
                                logs.append(f"Failed to read widget resource: {re}")
                        
                        # Prepare tool result text content for OpenAI
                        text_parts = [c.text for c in tool_result.content if hasattr(c, "text")]
                        tool_text = "\n".join(text_parts) if text_parts else str(tool_result.content)
                        
                        conv_messages.append({
                            "tool_call_id": tc.id,
                            "role": "tool",
                            "name": func_name,
                            "content": tool_text
                        })
                    
                    # Submit tool outcomes to OpenAI
                    logs.append("Sending tool results back to Azure OpenAI...")
                    final_response = client.chat.completions.create(
                        model=model_deployment,
                        messages=conv_messages
                    )
                    content = final_response.choices[0].message.content
                else:
                    content = response_msg.content
                
                content = content or ""
                content, html_blocks = extract_and_strip_html_blocks(content)
                if html_blocks and not widget_html:
                    widget_html = html_blocks[0]
                    
                return content, logs, widget_html, ticket_id_found
                
    except Exception as e:
        logs.append(f"Error during execution: {e}")
        return f"An error occurred: {str(e)}", logs, None, None

# Get Chat Input
if prompt := st.chat_input("Ask support, file a complaint, or check the weather..."):
    # Render user input
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
        
    # Run Agent Flow
    with st.chat_message("assistant"):
        status_placeholder = st.empty()
        with status_placeholder.container():
            st.info("Thinking and invoking MCP backend...")
            log_container = st.empty()
            
        # Execute asynchronously
        content, logs, widget_html, ticket_id = asyncio.run(execute_agent_flow(prompt, selected_username))
        
        # Clear status & Render logs
        status_placeholder.empty()
        with st.expander("🛠️ Execution Logs", expanded=False):
            st.markdown(f"<div class='log-box'>{'<br>'.join(logs)}</div>", unsafe_allow_html=True)
            
        # Display main response
        if is_html(content):
            components.html(content, height=320, scrolling=True)
        else:
            st.markdown(content)
        
        # Save assistant message
        msg_payload = {"role": "assistant", "content": content}
        
        # Save ticket download if generated
        if ticket_id:
            msg_payload["ticket_id"] = ticket_id
            try:
                static_file_path = os.path.join(STATIC_DIR, f"{ticket_id}.txt")
                if os.path.exists(static_file_path):
                    with open(static_file_path, "r", encoding="utf-8") as sf:
                        msg_payload["ticket_content"] = sf.read()
            except Exception:
                pass
                
        # Display and save widget HTML if retrieved
        if widget_html:
            components.html(widget_html, height=300, scrolling=False)
            msg_payload["widget_html"] = widget_html
            
        st.session_state.messages.append(msg_payload)

