import os
from dotenv import load_dotenv
from typing import Literal, Optional, Any
from pydantic import BaseModel, Field
from utils.config_loader import load_config
from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI


# Load environment variables
load_dotenv()


class ConfigLoader:
    def __init__(self):
        print("Loaded config.....")
        self.config = load_config()

    def __getitem__(self, key):
        return self.config[key]


class ModelLoader(BaseModel):
    model_provider: Literal["groq", "gemini"] = "groq"
    config: Optional[ConfigLoader] = Field(default=None, exclude=True)

    def model_post_init(self, __context: Any) -> None:
        self.config = ConfigLoader()

    class Config:
        arbitrary_types_allowed = True

    def load_llm(self):
        print("LLM loading...")
        print(f"Loading model from provider: {self.model_provider}")

        if self.model_provider == "groq":
            print("Loading LLM from Groq..............")

            groq_api_key = os.getenv("GROQ_API_KEY")
            if not groq_api_key:
                raise ValueError("GROQ_API_KEY not found in environment variables")

            groq_config = self.config["llm"]["groq"]
            model_name = groq_config["model"]

            llm = ChatGroq(
                model=model_name,
                api_key=groq_api_key,
                temperature=groq_config.get("temperature", 0.7),
                max_tokens=groq_config.get("max_tokens", 1500),
            )

        elif self.model_provider == "gemini":
            print("Loading LLM from Gemini..............")

            gemini_api_key = os.getenv("GEMINI_API_KEY")
            if not gemini_api_key:
                raise ValueError("GEMINI_API_KEY not found in environment variables")

            gemini_config = self.config["llm"]["gemini"]
            model_name = gemini_config["model"]

            llm = ChatGoogleGenerativeAI(
                model=model_name,
                google_api_key=gemini_api_key,
                temperature=gemini_config.get("temperature", 0.7),
                max_output_tokens=gemini_config.get("max_tokens", 1500),
            )

        else:
            raise ValueError(f"Unsupported model provider: {self.model_provider}")

        print("LLM Loaded Successfully ✅")
        return llm