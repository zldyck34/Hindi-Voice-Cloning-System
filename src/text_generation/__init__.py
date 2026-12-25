"""Generates Hindi sentences for voice cloning: Devanagari only, numbers spoken as words, no duplicates."""
from .audit import audit_text, get_text_hash
from .corpus import generate_corpus, generate_single_sample
from .dates import DAYS_OF_WEEK, MONTHS, TIMES_OF_DAY, get_random_hindi_date, get_random_hindi_time
from .domains import DOMAIN_ARCHETYPES, DOMAIN_CODEBOOK
from .edge_cases import generate_edge_case_spec
from .numbers import HINDI_0_TO_99, digits_to_words, get_random_hindi_number, hindi_num2words
from .prompts import SYSTEM_PROMPT, build_prompt
from .vocabulary import CITIES, FILLERS, PERSONAL_NAMES, REPAIRS

__all__ = [
    "generate_corpus",
    "generate_single_sample",
    "audit_text",
    "get_text_hash",
    "DOMAIN_CODEBOOK",
    "DOMAIN_ARCHETYPES",
    "FILLERS",
    "REPAIRS",
    "CITIES",
    "PERSONAL_NAMES",
    "MONTHS",
    "DAYS_OF_WEEK",
    "TIMES_OF_DAY",
    "get_random_hindi_date",
    "get_random_hindi_time",
    "HINDI_0_TO_99",
    "hindi_num2words",
    "digits_to_words",
    "get_random_hindi_number",
    "generate_edge_case_spec",
    "build_prompt",
    "SYSTEM_PROMPT",
]
