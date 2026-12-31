"""Local MCP server for the multi-agent quickstart."""

from fastmcp import FastMCP


mcp = FastMCP("Temperature conversion")


@mcp.tool
def celsius_to_fahrenheit(celsius: float) -> float:
    """Convert a temperature from Celsius to Fahrenheit."""
    return celsius * 9 / 5 + 32


if __name__ == "__main__":
    mcp.run(transport="http", host="127.0.0.1", port=8000, path="/mcp")
