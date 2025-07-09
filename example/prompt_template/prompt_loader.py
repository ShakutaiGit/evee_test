from pathlib import Path
from llama_index.core.prompts import RichPromptTemplate

def load_chat_prompt(path: str | Path, inputs: dict) -> str:
    path = Path(path).resolve()
    with open(path, "r", encoding="utf-8") as f:
        raw_template = f.read()
    prompt_template = RichPromptTemplate(raw_template)
    return prompt_template.format_messages(**inputs)

def load_prompt(path: str | Path, inputs: dict) -> str:
    path = Path(path).resolve()
    with open(path, "r", encoding="utf-8") as f:
        raw_template = f.read()
    prompt_template = RichPromptTemplate(raw_template)
    return prompt_template.format(**inputs)