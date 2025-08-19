import os
import yaml
from smolagents import CodeAgent, DuckDuckGoSearchTool, InferenceClientModel, Tool, tool
import random
import re
from typing import Dict, List


HF_TOKEN = os.getenv("HF_TOKEN")

# -----------------------
# Utility: Dice notation
# -----------------------
_dice_re = re.compile(r"^(?P<count>\d+)?d(?P<sides>\d+)(?P<mod>[+-]\d+)?$", re.I)

def _roll_notation(notation: str) -> Dict:
    """Parse NdM[+/-K] dice notation and roll it.
    Returns {"notation", "rolls", "modifier", "total"}.
    """
    m = _dice_re.match(notation.replace(" ", ""))
    if not m:
        raise ValueError("Use standard dice notation like '2d6', '1d20+3'.")
    count = int(m.group("count") or 1)
    sides = int(m.group("sides"))
    mod = int(m.group("mod") or 0)
    if count <= 0 or sides <= 0:
        raise ValueError("Dice count and sides must be positive.")
    rolls = [random.randint(1, sides) for _ in range(count)]
    total = sum(rolls) + mod
    return {
        "notation": notation,
        "rolls": rolls,
        "modifier": mod,
        "total": total,
    }

# -----------------------
# Tools
# -----------------------

class DiceRollTool(Tool):
    name = "roll_dice"
    description = (
        "Roll dice using NdM notation (e.g., '1d20', '2d6+3'). Returns JSON with rolls and total."
    )
    inputs = {
        "notation": {"type": "string", "description": "Dice in NdM[+/-K] format"}
    }
    output_type = 'Dict'

    def forward(self, notation: str):
        return _roll_notation(notation)

# -----------------------
# Agent wiring
# -----------------------

with open('prompts.yaml', 'r') as stream:
    prompt_template = yaml.safe_load(stream)

agent = CodeAgent(
        tools=[DuckDuckGoSearchTool()], 
        model=InferenceClientModel(),
        prompt_templates=prompt_template
    )

user_input = input("What type of party would you like to build?\n")

agent.run(user_input)