import os
import json
from dotenv import load_dotenv

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
load_dotenv(os.path.join(project_root, '.env'))

from openai import OpenAI
from api.core.models import BlogSection, BlogPlan, FinalBlog
from typing import Type, TypeVar, Any
from pydantic import BaseModel

T = TypeVar('T', bound=BaseModel)


def _get_api_key(*names: str) -> str | None:
    for name in names:
        value = os.environ.get(name)
        if value:
            return value
    return None


groq_api_key = _get_api_key("GROQ_API_KEY", "OPENAI_API_KEY", "OPENAI_ADMIN_KEY")
groq_client = OpenAI(
    base_url="https://api.groq.com/openai/v1",
    api_key=groq_api_key
) if groq_api_key else None

gemini_api_key = _get_api_key("GEMINI_API_KEY")
gemini_client = OpenAI(
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    api_key=gemini_api_key
) if gemini_api_key else None


def _looks_like_placeholder(value: str | None) -> bool:
    if not value:
        return True
    cleaned = value.strip().lower()
    return cleaned in {"", "your_groq_key_here", "your_gemini_key_here", "your_api_key_here", "changeme", "placeholder", "<your-key>"} or cleaned.startswith("your_")


def _resolve_client_and_model(model: str):
    if "gemini" in model.lower():
        if _looks_like_placeholder(gemini_api_key) or gemini_client is None:
            raise RuntimeError("GEMINI_API_KEY is not set or is still a placeholder. Add a real key to the project .env file.")
        return gemini_client, model

    if not _looks_like_placeholder(groq_api_key) and groq_client is not None:
        return groq_client, model

    if not _looks_like_placeholder(gemini_api_key) and gemini_client is not None:
        return gemini_client, "gemini-2.0-flash"

    raise RuntimeError("No valid AI API key is configured. Set GROQ_API_KEY or GEMINI_API_KEY in the project .env file.")


def _get_client(model: str):
    client, _ = _resolve_client_and_model(model)
    return client


def call_structured_llm(model: str, system_prompt: str, user_prompt: str, response_model: Type[T]) -> T:
    """
    Call the LLM and enforce a structured Pydantic response format.
    """
    client, effective_model = _resolve_client_and_model(model)
    
    schema_json = json.dumps(response_model.model_json_schema())
    full_system_prompt = (
        f"{system_prompt}\n\n"
        "### OUTPUT REQUIREMENT ###\n"
        "You MUST return a valid JSON object that follows the schema below. "
        "IMPORTANT: Do not return the schema itself. Return a JSON INSTANCE that represents the data.\n"
        f"SCHEMA: {schema_json}"
    )
    
    try:
        response = client.chat.completions.create(
            model=effective_model,
            messages=[
                {"role": "system", "content": full_system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            response_format={"type": "json_object"}
        )
        content = response.choices[0].message.content
        return response_model.model_validate_json(content)
    except Exception as e:
        print(f"[DEBUG] LLM Error or Validation Fail: {str(e)}")
        raise

def run_pydantic_ai_pipeline(topic: str) -> FinalBlog:
    """
    Structured multi-agent pipeline using Pydantic for validation.
    """

    print(f"[AI] Planning: {topic}...")
    plan = call_structured_llm(
        model="llama-3.3-70b-versatile",
        system_prompt="You are a high-level Blog Planner. Create a structured 5+ section outline for a blog post.",
        user_prompt=f"Topic: {topic}",
        response_model=BlogPlan
    )
    
    print(f"[AI] Researching: {plan.suggested_title}...")
    researched_plan = call_structured_llm(
        model="llama-3.3-70b-versatile",
        system_prompt=(
            "You are a Researcher. For each section in the provided BlogPlan JSON, add in-depth research_notes. "
            "CRITICAL: You MUST preserve the 'topic' and 'suggested_title' fields exactly as they are in the input. "
            "The research_notes field MUST be a single cohesive Markdown string. DO NOT use lists or objects."
        ),
        user_prompt=f"Please research this plan and fill in the missing research_notes: {plan.model_dump_json()}",
        response_model=BlogPlan
    )
    
    print(f"[AI] Writing: {researched_plan.suggested_title}...")
    final_blog = call_structured_llm(
        model="llama-3.3-70b-versatile",
        system_prompt=(
            "You are a Professional Blogger. Write a comprehensive, high-quality long-form blog post (1000+ words) in Markdown format. "
            "Use the provided research_notes and outline to create a structured, engaging, and SEO-optimized post. "
            "Your output must be a JSON object with 'title', 'content' (Markdown), and 'word_count' fields."
        ),
        user_prompt=f"Please write the final blog post based on this researched plan: {researched_plan.model_dump_json()}",
        response_model=FinalBlog
    )
    
    return final_blog