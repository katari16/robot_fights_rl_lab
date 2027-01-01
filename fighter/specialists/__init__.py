"""Simulation only. SuperMimic policies and GigaBrain control handoffs."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STORE = ROOT / "fighter/output/specialist"
UPSTREAM = STORE / "upstream"
REVISION = "4a85658c95390ba90b3b9a9564a25352b24199ab"
SKILLS = ("left_punch", "right_punch", "right_kick")
STRIKES = (*SKILLS, "right_knee")
RETARGETED = STORE / "retargeted_v2"


def contact_point(skill):
    from supermimic.envs.box import CONTACT_POINTS

    if skill == "right_knee":
        return "right_knee_link", (0.04, 0, -0.035)
    return CONTACT_POINTS[(0, 1, 3)[SKILLS.index(skill)]]


def run_name(skill, entry=False, impact=False):
    if impact:
        if entry:
            raise ValueError("Choose one experiment")
        return "impact_" + skill
    return "entry_" + skill if entry else skill
