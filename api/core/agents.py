import json
from openai import OpenAI
from api.core.models import BlogPlan, FinalBlog
from typing import Type, TypeVar
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


# ============================================================
# OLLAMA CLIENT
# ============================================================

ollama_client = OpenAI(
    base_url="http://localhost:11434/v1/",
    api_key="ollama"
)


# ============================================================
# STRUCTURED LLM CALL
# ============================================================

def call_structured_llm(
    model: str,
    system_prompt: str,
    user_prompt: str,
    response_model: Type[T]
) -> T:
    """
    Call an Ollama model through its OpenAI-compatible API
    and validate the response using Pydantic.
    """

    schema_json = json.dumps(
        response_model.model_json_schema(),
        indent=2
    )

    full_system_prompt = (
        f"{system_prompt}\n\n"
        "### OUTPUT REQUIREMENT ###\n"
        "Return ONLY a valid JSON object.\n"
        "The JSON object MUST follow the provided schema.\n"
        "Do NOT return the schema itself.\n"
        "Do NOT use Markdown code fences.\n"
        "Do NOT add explanations outside the JSON object.\n\n"
        f"SCHEMA:\n{schema_json}"
    )

    try:
        response = ollama_client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": full_system_prompt
                },
                {
                    "role": "user",
                    "content": user_prompt
                }
            ],
            response_format={
                "type": "json_object"
            }
        )

        content = response.choices[0].message.content

        if not content:
            raise RuntimeError(
                "Ollama returned an empty response."
            )

        return response_model.model_validate_json(content)

    except Exception as e:
        print(
            f"[DEBUG] Ollama Error or Validation Fail: {str(e)}"
        )
        raise


# ============================================================
# SWARM / MULTI-AGENT PIPELINE
# ============================================================

def run_pydantic_ai_pipeline(topic: str) -> FinalBlog:
    """
    Structured multi-agent pipeline using Ollama + Pydantic.

    Pipeline:
        1. Planner
        2. Researcher
        3. Writer
    """

    MODEL = "gpt-oss:120b-cloud"

    # ========================================================
    # 1. PLANNING AGENT
    # ========================================================

    print(f"[AI] Planning: {topic}...")

    plan = call_structured_llm(
        model=MODEL,
        system_prompt=(
            "You are a high-level Blog Planner. "
            "Create a structured 5+ section outline "
            "for a blog post."
        ),
        user_prompt=f"Topic: {topic}",
        response_model=BlogPlan
    )

    # ========================================================
    # 2. RESEARCH AGENT
    # ========================================================

    print(
        f"[AI] Researching: "
        f"{plan.suggested_title}..."
    )

    researched_plan = call_structured_llm(
        model=MODEL,
        system_prompt=(
            "You are a Researcher. "
            "For each section in the provided BlogPlan JSON, "
            "add in-depth research_notes. "

            "CRITICAL: You MUST preserve the "
            "'topic' and 'suggested_title' fields "
            "exactly as they are in the input. "

            "The research_notes field MUST be a single "
            "cohesive Markdown string. "

            "DO NOT use lists or objects."
        ),
        user_prompt=(
            "Please research this plan and fill in the "
            "missing research_notes:\n\n"
            f"{plan.model_dump_json()}"
        ),
        response_model=BlogPlan
    )

    # ========================================================
    # 3. WRITING AGENT
    # ========================================================

    print(
        f"[AI] Writing: "
        f"{researched_plan.suggested_title}..."
    )

    final_blog = call_structured_llm(
        model=MODEL,
        system_prompt=(
            "You are a Professional Blogger. "

            "Write a comprehensive, high-quality "
            "long-form blog post of 1000+ words "
            "in Markdown format. "

            "Use the provided research_notes and "
            "outline to create a structured, engaging, "
            "and SEO-optimized post. "

            "Your output MUST be a JSON object with "
            "'title', 'content', and 'word_count' fields."
        ),
        user_prompt=(
            "Please write the final blog post based "
            "on this researched plan:\n\n"
            f"{researched_plan.model_dump_json()}"
        ),
        response_model=FinalBlog
    )

    print(
        "[AI] Blog generation completed successfully."
    )

    return final_blog