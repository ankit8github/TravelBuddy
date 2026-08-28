import requests

from utils.redaction import redact_secrets


class CurrencyConverter:
    def __init__(self, api_key: str):
        # ExchangeRate-API puts the key directly in the URL PATH (not a
        # query param), so ANY exception raised by the request below -
        # ConnectionError, Timeout, HTTPError - has the key embedded
        # verbatim in its own string representation. Every raise/except
        # path here goes through redact_secrets() before the message can
        # reach a log line, a tool-output string fed back to an LLM, or an
        # API error response.
        self.base_url = f"https://v6.exchangerate-api.com/v6/{api_key}/latest"

    def convert(self, amount:float, from_currency:str, to_currency:str):
        """Convert the amount from one currency to another"""
        url = f"{self.base_url}/{from_currency}"
        try:
            response = requests.get(url, timeout=10)
        except requests.exceptions.RequestException as e:
            raise RuntimeError(f"Currency conversion request failed: {redact_secrets(str(e))}") from None
        if response.status_code != 200:
            raise RuntimeError(f"Currency conversion API call failed with status {response.status_code}")
        rates = response.json()["conversion_rates"]
        if to_currency not in rates:
            raise ValueError(f"{to_currency} not found in exchange rates.")
        return amount * rates[to_currency]