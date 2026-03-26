import sys
from mcp.server import FastMCP

mcp = FastMCP("bootcamp-tools")

print("=" * 50)
print("MCP Tools Server")
print("=" * 50)

# Tool 1: Calculator
@mcp.tool()
def calculate(a: float, b: float, operation: str) -> str:
    """Perform basic arithmetic. Supports add, subtract, multiply, divide."""
    ops = {
        "add": a + b,
        "subtract": a - b,
        "multiply": a * b,
        "divide": a / b if b != 0 else float("inf"),
    }
    result = ops.get(operation, f"Unknown operation: {operation}")
    return str(result)

print("  Registered tool: calculate (add, subtract, multiply, divide)")

# Tool 2: Unit converter
CONVERSIONS = {
    ("km", "miles"): 0.621371,
    ("miles", "km"): 1.60934,
    ("kg", "lbs"): 2.20462,
    ("lbs", "kg"): 0.453592,
}

@mcp.tool()
def convert_units(value: float, from_unit: str, to_unit: str) -> str:
    """Convert between common units (km/miles, kg/lbs)."""
    key = (from_unit.lower(), to_unit.lower())
    factor = CONVERSIONS.get(key)
    if factor is None:
        return f"Cannot convert from {from_unit} to {to_unit}"
    result = value * factor
    return f"{value} {from_unit} = {result:.4f} {to_unit}"

print("  Registered tool: convert_units (km/miles, kg/lbs)")
print()
print(f"Server ready with {len(mcp._tool_manager._tools)} tools.")
print("Waiting for MCP client connection...")
print("=" * 50)
sys.stdout.flush()

if __name__ == "__main__":
    mcp.run()