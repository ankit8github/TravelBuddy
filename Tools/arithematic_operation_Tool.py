import os
import requests
from dotenv import load_dotenv
from langchain.tools import tool

load_dotenv()


@tool
def multiply(a: int, b: int) -> int:
    """Multiply two integers."""
    return a * b


@tool
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


@tool
def currency_converter(from_curr: str, to_curr: str, value: float) -> float:
    """Convert currency using ExchangeRate API."""
    
    api_key = os.getenv("EXCHANGE_RATE_API_KEY")
    if not api_key:
        raise ValueError("EXCHANGE_RATE_API_KEY not found in environment variables")

    url = f"https://v6.exchangerate-api.com/v6/{api_key}/pair/{from_curr}/{to_curr}"

    response = requests.get(url)
    data = response.json()

    if response.status_code != 200 or "conversion_rate" not in data:
        raise ValueError("Failed to fetch exchange rate")

    exchange_rate = data["conversion_rate"]

    return value * exchange_rate