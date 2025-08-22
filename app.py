import os
import yaml
from smolagents import CodeAgent, DuckDuckGoSearchTool, LiteLLMModel, InferenceClientModel, Tool, tool
from openinference.instrumentation.smolagents import SmolagentsInstrumentor
from langfuse import get_client
import random
import re
from typing import Dict, List, Optional, TypedDict

# -----------------------
# Keys
# -----------------------
HF_TOKEN = os.getenv("HF_TOKEN")

LANGFUSE_PUBLIC_KEY = os.getenv("LANGFUSE_PUBLIC_KEY")
LANGFUSE_SECRET_KEY = os.getenv("LANGFUSE_SECRET_KEY")
LANGFUSE_HOST = os.getenv("LANGFUSE_HOST")

# -----------------------
# Utility: Dice notation
# -----------------------
_dice_re = re.compile(r"^(?P<count>\d+)?d(?P<sides>\d+)(?P<mod>[+-]\d+)?$", re.I)

class RollResult(TypedDict):
    notation: str
    rolls: List[int]
    modifier: int
    total: int

def _roll_notation(notation: str) -> RollResult:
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

@tool
def dice_roll_tool(notation: str) -> RollResult:
    """
    Roll dice using NdM notation (e.g., '1d20', '2d6+3'). Returns JSON with rolls and total.

    Args:
        notation: what kind of dice to roll (e.g., '1d20', '2d6+3') as a string in NdM[+/-K] format
    
    """
    roll_notation =  _roll_notation(notation)
    return roll_notation

# RoleClassTool
# -----------------------

class RoleClassTool(Tool):
    name = "pick_class"
    description = (
        "Choose a class for an RPG team role. If you provide a favorite character, first use a web search to get a short summary and pass it here as character_summary so this tool can infer role/style."
    )
    inputs = {
        "role": {"type": "string", "description": "Team role: tank|dps|healer|support|controller", "optional": True, "nullable": True},
        "style": {"type": "string", "description": "Optional flavor: western|jrpg|steampunk|dark|whimsical|neutral", "optional": True, "nullable": True},
        "character": {"type": "string", "description": "Name of a fantasy/anime/game character to emulate", "optional": True, "nullable": True},
        "character_summary": {"type": "string", "description": "Short text summary of the character (provide from web search results)", "optional": True, "nullable": True},
    }
    output_type = "object"
    # Example class table and style override for demonstration; replace with your full data.
    CLASS_TABLE = {
        "tank": [
            {"class": "Paladin", "blurb": "A stalwart protector clad in heavy armor."},
            {"class": "Guardian", "blurb": "Shields allies from harm."},
        ],
        "dps": [
            {"class": "Assassin", "blurb": "Strikes quickly from the shadows."},
            {"class": "Spellblade", "blurb": "Combines swordplay and magic."},
        ],
        "healer": [
            {"class": "Cleric", "blurb": "Channels divine power to heal wounds."},
            {"class": "White Mage", "blurb": "Master of restorative magic."},
        ],
        "support": [
            {"class": "Bard", "blurb": "Inspires allies with music and magic."},
            {"class": "Engineer", "blurb": "Deploys gadgets and helpful devices."},
        ],
        "controller": [
            {"class": "Illusionist", "blurb": "Manipulates the battlefield with trickery."},
            {"class": "Hexblade", "blurb": "Curses foes and bends fate."},
        ],
    }
    STYLE_OVERRIDES = {
        "jrpg": {
            "dps": ["Spellblade"],
            "healer": ["White Mage"],
        },
        "steampunk": {
            "support": ["Engineer"],
        },
        "dark": {
            "controller": ["Hexblade"],
        },
        "whimsical": {
            "support": ["Bard"],
        },
    }

    def _infer_role(self, text: str) -> 'Optional[str]':
        t = text.lower()
        if any(k in t for k in ["shield", "protect", "defend", "tank", "guardian", "paladin", "taunt", "block"]):
            return "tank"
        if any(k in t for k in ["assassin", "ninja", "rogue", "crit", "burst", "sniper", "damage dealer", "dps", "duelist", "dragoon", "swordmaster", "spellblade"]):
            return "dps"
        if any(k in t for k in ["heal", "healer", "restoration", "cleric", "white mage", "mender", "supportive magic"]):
            return "healer"
        if any(k in t for k in ["haste", "slow", "buff", "song", "dance", "bard", "aura", "turret", "gadget", "support"]):
            return "support"
        if any(k in t for k in ["control", "crowd control", "cc", "root", "freeze", "stun", "illusion", "debuff", "curse", "hex"]):
            return "controller"
        return None

    def _infer_style(self, text: str) -> str:
        t = text.lower()
        if any(k in t for k in ["jrpg", "anime", "square enix", "final fantasy", "dragon quest"]):
            return "jrpg"
        if any(k in t for k in ["dark", "grim", "souls", "soulslike", "berserk", "occult", "gothic"]):
            return "dark"
        if any(k in t for k in ["steampunk", "gear", "gadget", "airship", "engineer"]):
            return "steampunk"
        if any(k in t for k in ["whimsical", "ghibli", "playful", "lighthearted", "cute"]):
            return "whimsical"
        return "neutral"

    def forward(self, role: 'Optional[str]' = None, style: 'Optional[str]' = None, character: 'Optional[str]' = None, character_summary: 'Optional[str]' = None):
        # If a character summary is provided (ideally sourced from the web search tool), infer role/style
        if role is None and character_summary:
            inferred = self._infer_role(character_summary)
            if inferred:
                role = inferred
        if style is None and character_summary:
            style = self._infer_style(character_summary)

        if role is None:
            raise ValueError("No role provided and could not infer from character. First, use web search to fetch a short summary of the character, then call this tool with character_summary.")

        r = role.strip().lower()
        if r not in self.CLASS_TABLE:
            raise ValueError("Unknown role. Choose from: tank, dps, healer, support, controller")

        pool = list(self.CLASS_TABLE[r])
        if style:
            s = style.strip().lower()
            if s in self.STYLE_OVERRIDES and r in self.STYLE_OVERRIDES[s]:
                favored = self.STYLE_OVERRIDES[s][r]
                for item in pool:
                    if item["class"] in favored:
                        pool.append(item)
        pick = random.choice(pool)
        return {"role": r, "class": pick["class"], "blurb": pick["blurb"], "style": (style or "neutral"), "character": character}
    
class StatRollTool(Tool):
    name = "roll_stats"
    description = (
        "Roll core character stats using a chosen method. Default: 4d6 drop lowest for STR, DEX, CON, INT, WIS, CHA."
    )
    inputs = {
        "method": {"type": "string", "description": "'3d6' or '4d6dl' (drop lowest)", "optional": True, "nullable": True},
        "stats": {"type": "array", "description": "List of stat names to roll", "optional": True, "nullable": True},
    }
    output_type = "object"

    DEFAULT_STATS = ["STR", "DEX", "CON", "INT", "WIS", "CHA"]

    def _roll_method(self, method: str) -> Dict:
        method = (method or "4d6dl").lower()
        if method == "3d6":
            dice = [random.randint(1, 6) for _ in range(3)]
            return {"dice": dice, "kept": dice, "sum": sum(dice), "method": method}
        elif method == "4d6dl":
            dice = [random.randint(1, 6) for _ in range(4)]
            kept = sorted(dice)[1:]  # drop lowest
            return {"dice": dice, "kept": kept, "sum": sum(kept), "method": method}
        else:
            # Fallback: parse generic NdM
            parsed = _roll_notation(method)
            return {"dice": parsed["rolls"], "kept": parsed["rolls"], "sum": parsed["total"], "method": method}

    def forward(self, method: Optional[str] = None, stats: Optional[List[str]] = None):
        names = stats or list(self.DEFAULT_STATS)
        breakdown = {}
        totals = {}
        for name in names:
            r = self._roll_method(method or "4d6dl")
            breakdown[name] = {"rolled": r["dice"], "kept": r["kept"]}
            totals[name] = r["sum"]
        return {"method": (method or "4d6dl"), "stats": totals, "breakdown": breakdown}

# -----------------------
# Agent wiring
# -----------------------

with open('prompts.yaml', 'r') as stream:
    prompt_template = yaml.safe_load(stream)

available_tools = [
    DuckDuckGoSearchTool(),
    dice_roll_tool,
    RoleClassTool(),
    StatRollTool(),
]

# If the agent does not answer, the model is overloaded, please use another model or the following Hugging Face Endpoint that also contains qwen2.5 coder:
# model_id='https://pflgm2locj2t89co.us-east-1.aws.endpoints.huggingface.cloud' 

# model = InferenceClientModel(
#     max_tokens=2096,
#     temperature=0.5,
#     model_id='meta-llama/Llama-3.2-3B-Instruct',# it is possible that this model may be overloaded
#     custom_role_conversions=None,
# )

model = LiteLLMModel(
        model_id="ollama_chat/qwen2:7b",  # Or try other Ollama-supported models
        api_base="http://127.0.0.1:11434",  # Default Ollama local server
        num_ctx=8192,
    )

agent = CodeAgent(
        tools=available_tools,
        model=model,
        # prompt_templates=prompt_template,
    )

langfuse = get_client()

def main():
    # Verify Langfuse connection for logs
    if langfuse.auth_check():
        print("Langfuse client is authenticated and ready!")
    else:
        print("Authentication failed. Please check your credentials and host.")

    SmolagentsInstrumentor().instrument()

    print("\nRPG Party Planner — type 'exit' to quit.\n")
    print("Examples: 'Pick a role for my character, I want them to be like Guts from Beserk', 'Roll stats with 4d6dl', 'roll_dice 2d8+1'.")
    while True:
        try:
            user_input = input("You: ")
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break
        if not user_input:
            continue
        if user_input.strip().lower() in {"exit", "quit"}:
            print("Farewell, adventurer.")
            break
        try:
            result = agent.run(user_input)
            if result is not None:
                print(result)
        except Exception as e:
            print(f"[Error] {e}")

if __name__ == "__main__":
    main()