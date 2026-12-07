"""Read the MJCF body order used by the G1 motion library."""

from dataclasses import dataclass
import xml.etree.ElementTree as ET


@dataclass
class SkeletonTree:
    node_names: list[str]

    @classmethod
    def from_mjcf(cls, path: str) -> "SkeletonTree":
        root = ET.parse(path).getroot().find("worldbody/body")
        if root is None:
            raise ValueError(f"MJCF has no root body: {path}")
        return cls([body.attrib["name"] for body in root.iter("body")])
