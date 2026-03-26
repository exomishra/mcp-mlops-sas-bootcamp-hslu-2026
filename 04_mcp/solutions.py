"""
Solutions for Block 2: MCP — Building an MCP Server
=====================================================

Reference implementations for all TASKs in
04_mcp/01_mcp_server.ipynb.

DO NOT look at these until you've tried implementing them yourself!
Use these to check your work or get unstuck.
"""


# ---------------------------------------------------------------------------
# TASK 1: Calculator implementation (cell id: mjbthl11hlb)
# ---------------------------------------------------------------------------

def calculate(a: float, b: float, operation: str) -> float:
    """Perform a basic arithmetic operation.

    Parameters
    ----------
    a : float
        First operand.
    b : float
        Second operand.
    operation : str
        One of "add", "subtract", "multiply", "divide".

    Returns
    -------
    float
        The result of the operation.
    """
    if operation == "add":
        return a + b
    elif operation == "subtract":
        return a - b
    elif operation == "multiply":
        return a * b
    elif operation == "divide":
        if b == 0:
            raise ValueError("Cannot divide by zero")
        return a / b
    else:
        raise ValueError(f"Unknown operation: {operation}")


# ---------------------------------------------------------------------------
# TASK 2: Tool registration with FastMCP (cell id: 915nvls3a1)
# ---------------------------------------------------------------------------
# The calculate tool is already registered in that cell. The implementation
# inside the decorator should be:
#
# @mcp_server.tool()
# def calculate(a: float, b: float, operation: str) -> str:
#     """Perform basic arithmetic. Supports add, subtract, multiply, divide."""
#     ops = {
#         "add": a + b,
#         "subtract": a - b,
#         "multiply": a * b,
#         "divide": a / b if b != 0 else float("inf"),
#     }
#     result = ops.get(operation)
#     if result is None:
#         return f"Unknown operation: {operation}"
#     return str(result)


# ---------------------------------------------------------------------------
# TASK 3: Unit converter (cell id: kzaqqasgjek)
# ---------------------------------------------------------------------------

CONVERSIONS = {
    "km_to_miles": 0.621371,
    "miles_to_km": 1.60934,
    "meters_to_feet": 3.28084,
    "feet_to_meters": 0.3048,
    "celsius_to_fahrenheit": None,
    "fahrenheit_to_celsius": None,
    "kg_to_lbs": 2.20462,
    "lbs_to_kg": 0.453592,
}


def convert_units(value: float, conversion: str) -> float:
    """Convert a value between units.

    Parameters
    ----------
    value : float
        The numeric value to convert.
    conversion : str
        The conversion to apply, e.g. "km_to_miles", "celsius_to_fahrenheit".

    Returns
    -------
    float
        The converted value, rounded to 4 decimal places.
    """
    if conversion not in CONVERSIONS:
        raise ValueError(f"Unknown conversion: {conversion}")

    if conversion == "celsius_to_fahrenheit":
        return round((value * 9 / 5) + 32, 4)
    elif conversion == "fahrenheit_to_celsius":
        return round((value - 32) * 5 / 9, 4)
    else:
        factor = CONVERSIONS[conversion]
        return round(value * factor, 4)


# ---------------------------------------------------------------------------
# TASK 4: Custom tool — percentage_change (cell ids: n45or0z8xfq, nrph1lgkeq)
# ---------------------------------------------------------------------------
# This is one example of a custom tool. You can choose any tool you like.

def percentage_change(old_value: float, new_value: float) -> float:
    """Calculate the percentage change between two values.

    Parameters
    ----------
    old_value : float
        The original value.
    new_value : float
        The new value.

    Returns
    -------
    float
        The percentage change, rounded to 2 decimal places.
    """
    if old_value == 0:
        raise ValueError("Old value cannot be zero")
    return round(((new_value - old_value) / old_value) * 100, 2)


# To register this as an MCP tool with FastMCP, add to the server script:
#
# @mcp.tool()
# def percentage_change(old_value: float, new_value: float) -> str:
#     """Calculate the percentage change between two values."""
#     if old_value == 0:
#         return "Error: old value cannot be zero"
#     result = round(((new_value - old_value) / old_value) * 100, 2)
#     return f"{result}%"


# ---------------------------------------------------------------------------
# Updated server script with the custom tool included
# ---------------------------------------------------------------------------

UPDATED_SERVER_SCRIPT = '''
from mcp.server import FastMCP

mcp = FastMCP("bootcamp-tools")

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

# Tool 3: Percentage change
@mcp.tool()
def percentage_change(old_value: float, new_value: float) -> str:
    """Calculate the percentage change between two values."""
    if old_value == 0:
        return "Error: old value cannot be zero"
    result = round(((new_value - old_value) / old_value) * 100, 2)
    return f"{result}%"

if __name__ == "__main__":
    mcp.run()
'''.strip()
