import os
from utils.weather_info import WeatherForecastTool, describe_current_weather, group_forecast_by_date
from langchain.tools import tool
from typing import List
from dotenv import load_dotenv

class WeatherInfoTool:
    def __init__(self):
        load_dotenv()
        self.api_key = os.environ.get("OPEN_WEATHER_API_KEY")
        self.weather_service = WeatherForecastTool(self.api_key)
        self.weather_tool_list = self._setup_tools()

    def _setup_tools(self) -> List:
        """Setup all tools for the weather forecast tool"""
        @tool
        def get_current_weather(city: str) -> str:
            """Get current weather for a city"""
            # describe_current_weather() normalizes/validates the
            # temperature (see utils/weather_info.py) before it's ever
            # turned into text - this tool never hands the LLM a raw,
            # unit-unsafe number to interpret or "fix".
            return describe_current_weather(self.weather_service, city)
        
        @tool
        def get_weather_forecast(city: str) -> str:
            """Get weather forecast for a city"""
            forecast_data = self.weather_service.get_forecast_weather(city)
            # group_forecast_by_date() collapses OpenWeather's 3-hour steps
            # to ONE entry per calendar date - previously this listed every
            # raw 3-hour step (up to 10 of them, ~30 hours), which could
            # show the SAME calendar date multiple times and never reached
            # a real 5-day spread. See utils/weather_info.py for the root
            # cause.
            grouped = group_forecast_by_date(forecast_data)
            if grouped["daily"]:
                forecast_summary = [
                    f"{day['date'].isoformat()}: {day['temp']} degree celcius, {day['description']}"
                    for day in grouped["daily"]
                ]
                return f"Weather forecast for {city}:\n" + "\n".join(forecast_summary)
            return f"Could not fetch forecast for {city}"
    
        return [get_current_weather, get_weather_forecast]