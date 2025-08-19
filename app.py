import os
import yaml
from smolagents import CodeAgent, DuckDuckGoSearchTool, InferenceClientModel, Tool, tool
import random
import re
from typing import Dict, List, Optional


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

# RoleClassTool
# -----------------------

class RoleClassTool(Tool):
    name = "pick_class"
    description = (
        "Choose a class for an RPG team role. If you provide a favorite character, first use a web search to get a short summary and pass it here as character_summary so this tool can infer role/style."
    )
    inputs = {
        "role": {"type": "string", "description": "Team role: tank|dps|healer|support|controller", "optional": True},
        "style": {"type": "string", "description": "Optional flavor: western|jrpg|steampunk|dark|whimsical|neutral", "optional": True},
        "character": {"type": "string", "description": "Name of a fantasy/anime/game character to emulate", "optional": True},
        "character_summary": {"type": "string", "description": "Short text summary of the character (provide from web search results)", "optional": True},
    }
    output_type = 'Dict'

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