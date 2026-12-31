"""Simulation only. SuperMimic policies and GigaBrain control handoffs."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STORE = ROOT / "fighter/output/specialist"
UPSTREAM = STORE / "upstream"
REVISION = "4a85658c95390ba90b3b9a9564a25352b24199ab"
SKILLS = ("left_punch", "right_punch", "right_kick")


def run_name(skill, entry=False, impact=False):
    if impact:
        if entry:
            raise ValueError("Choose one experiment")
        return "impact_" + skill
    return "entry_" + skill if entry else skill
