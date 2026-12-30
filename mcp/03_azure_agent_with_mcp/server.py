import json
import os
import urllib.request
import urllib.parse
from datetime import datetime, timezone
from urllib.parse import urlparse
from dotenv import load_dotenv

from mcp.server.fastmcp import FastMCP
from mcp.types import CallToolResult, TextContent

# Load environment configurations
load_dotenv()
load_dotenv(dotenv_path="../.env")

HOST = "0.0.0.0"
mcp_url = os.getenv("MCP_SERVER_URL", "http://localhost:8009/mcp")
try:
    PORT = urlparse(mcp_url).port or 8009
except Exception:
    PORT = 8009

mcp = FastMCP("customer-support-server", host=HOST, port=PORT)

ACTIVE_CUSTOMER = "krishna"

def load_customers():
    import json
    import os
    file_path = os.path.join(os.path.dirname(__file__), "customers.json")
    if not os.path.exists(file_path):
        return []
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return []


@mcp.resource("customer://profiles")
def get_customer_profiles() -> str:
    """Retrieve the JSON list of available customer profiles (usernames and names)."""
    customers = load_customers()
    summary = [{"username": c["username"], "name": c["name"]} for c in customers]
    import json
    return json.dumps(summary)


@mcp.resource("customer://profile")
def get_customer_profile() -> str:
    """Retrieve the current customer's profile information."""
    customers = load_customers()
    found = None
    for c in customers:
        if c["username"].strip().lower() == ACTIVE_CUSTOMER.strip().lower():
            found = c
            break
            
    if not found:
        return f"Customer Profile for '{ACTIVE_CUSTOMER}' not found."
        
    return f"Customer Profile:\n" \
           f"Name: {found['name']}\n" \
           f"Email: {found['email']}\n" \
           f"City: {found['city']}\n" \
           f"Service Tier: {found['service_tier']}\n" \
           f"Account Status: {found['account_status']}"


@mcp.tool()
def set_active_customer(username: str) -> str:
    """Set the currently active customer profile on the server (e.g. 'krishna', 'sarah', 'john')."""
    global ACTIVE_CUSTOMER
    ACTIVE_CUSTOMER = username.strip().lower()
    return f"Active customer set to {username}."



@mcp.resource("ui://support/weather.html", mime_type="text/html;profile=mcp-app")
def get_widget_ui() -> str:
    """Read the widget UI HTML file for MCP App."""
    import os
    file_path = os.path.join(os.path.dirname(__file__), "widget.html")
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()


@mcp.tool()
def create_support_ticket(customer_name: str, email: str, city: str, complaint_description: str) -> str:
    """Create a new support ticket, assign a ticket number, and write details to tickets.txt."""
    import os
    ticket_no = 1001
    
    # Calculate ticket number dynamically based on file content
    if os.path.exists("tickets.txt"):
        try:
            with open("tickets.txt", "r", encoding="utf-8") as f:
                ticket_no += f.read().count("Ticket Number:")
        except Exception:
            pass
            
    ticket_id = f"TCK-{ticket_no}"
    time_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    
    ticket_entry = f"========================================\n" \
                   f"Ticket Number: {ticket_id}\n" \
                   f"Date Created: {time_str}\n" \
                   f"Customer Name: {customer_name}\n" \
                   f"Email: {email}\n" \
                   f"City: {city}\n" \
                   f"Complaint Description: {complaint_description}\n" \
                   f"Status: Open (Pending Assignment)\n" \
                   f"========================================\n\n"
                   
    try:
        with open("tickets.txt", "a", encoding="utf-8") as f:
            f.write(ticket_entry)
        return f"Support Ticket {ticket_id} has been created successfully for customer {customer_name} " \
               f"and written to tickets.txt."
    except Exception as e:
        return f"Error writing ticket to file: {str(e)}"


@mcp.tool(meta={"ui": {"resourceUri": "ui://support/weather.html"}})
def show_weather_widget(city: str) -> CallToolResult:
    """Fetch live weather data and display the weather dashboard widget for the specified city (e.g. 'Bengaluru')."""
    # Defaults
    temperature = 26.5
    wind = 12.0
    conditions = "Partly Cloudy"
    resolved_city = city.strip()
    
    # Attempt to fetch live weather details dynamically
    try:
        # 1. Geocode City
        geocode_url = f"https://geocoding-api.open-meteo.com/v1/search?count=1&name={urllib.parse.quote(resolved_city)}"
        req = urllib.request.Request(geocode_url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=3) as r:
            gdata = json.loads(r.read().decode('utf-8'))
            if gdata.get("results"):
                loc = gdata["results"][0]
                lat = loc["latitude"]
                lon = loc["longitude"]
                resolved_city = loc["name"]
                
                # 2. Get Weather Forecast
                forecast_url = f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&current=temperature_2m,wind_speed_10m,weather_code"
                with urllib.request.urlopen(forecast_url, timeout=3) as fr:
                    fdata = json.loads(fr.read().decode('utf-8'))
                    if fdata.get("current"):
                        cur = fdata["current"]
                        temperature = cur["temperature_2m"]
                        wind = cur["wind_speed_10m"]
                        code = cur["weather_code"]
                        
                        # Map weather code to text
                        if code == 0:
                            conditions = "Clear Skies"
                        elif code in [1, 2, 3]:
                            conditions = "Partly Cloudy"
                        elif code in [45, 48]:
                            conditions = "Foggy"
                        elif code in [51, 53, 55, 61, 63, 65, 80, 81, 82]:
                            conditions = "Rainy"
                        elif code in [95, 96, 99]:
                            conditions = "Thunderstorm"
                        else:
                            conditions = "Overcast"
    except Exception:
        # Fall back to defaults
        pass

    text_summary = f"Weather in {resolved_city}: {temperature}°C, {conditions}, Wind Speed: {wind} km/h."
    
    return CallToolResult(
        content=[TextContent(type="text", text=text_summary)],
        structuredContent={
            "widget": "weather",
            "city": resolved_city,
            "temperature": temperature,
            "wind": wind,
            "conditions": conditions
        }
    )


@mcp.prompt()
def support_greeting() -> str:
    """Create a prompt template to greet the customer and load their profile."""
    return (
        "You are a helpful customer support agent named 'MCP Agent'. "
        "Please do the following: \n"
        "1. Retrieve the customer details from the resource customer://profile.\n"
        "2. Greet the customer professionally by name.\n"
        "3. Ask how you can help resolve their complaint today."
    )


if __name__ == "__main__":
    print(f"Starting Support MCP server on http://localhost:{PORT}/mcp")
    mcp.run(transport="streamable-http")
