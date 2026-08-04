"""Deterministic entity extraction using regex patterns.

Supplements the LLM-based entity extraction in Step 3 with hard-coded
patterns for Ricoh-specific entities. This is more reliable than LLM
extraction for structured identifiers.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass
class ExtractedEntities:
    """All entities found in a text block."""
    sc_codes: list[str] = field(default_factory=list)       # SC-542, SC-322
    model_numbers: list[str] = field(default_factory=list)   # IM C3000, MP C6004
    software_names: list[str] = field(default_factory=list)  # ProcessDirector, FusionPro
    property_names: list[str] = field(default_factory=list)  # EnableAfterRestart
    os_names: list[str] = field(default_factory=list)        # Windows, Linux, AIX
    version_numbers: list[str] = field(default_factory=list) # v4.2, 10.1.0
    commands: list[str] = field(default_factory=list)        # stopaiw, startaiw
    memory_specs: list[str] = field(default_factory=list)    # 16 GB, 512 MB

    def all_entities(self) -> list[str]:
        """Flat list of all unique entities found."""
        all_e: list[str] = []
        for entities in [
            self.sc_codes, self.model_numbers, self.software_names,
            self.property_names, self.os_names, self.version_numbers,
            self.commands, self.memory_specs,
        ]:
            all_e.extend(entities)
        return list(set(all_e))

    def summary(self) -> str:
        parts: list[str] = []
        if self.sc_codes: parts.append(f"SC codes: {self.sc_codes}")
        if self.model_numbers: parts.append(f"Models: {self.model_numbers}")
        if self.software_names: parts.append(f"Software: {self.software_names}")
        if self.property_names: parts.append(f"Properties: {self.property_names}")
        if self.os_names: parts.append(f"OS: {self.os_names}")
        if self.commands: parts.append(f"Commands: {self.commands}")
        if self.memory_specs: parts.append(f"Memory: {self.memory_specs}")
        return "; ".join(parts) if parts else "No entities found"


# ── Pattern Definitions ──

# SC error codes: SC-542, SC 322, SC542
_SC_CODE = re.compile(r"\bSC[-\s]?(\d{3,4})\b", re.IGNORECASE)

# Ricoh model numbers: IM C3000, MP C6004, Pro C5300s
_MODEL_NUM = re.compile(
    r"\b(IM\s*C\d{4}|MP\s*C\d{4}|Pro\s*C\d{4}[a-z]?|SP\s*C?\d{3,4}|"
    r"MPC\d{4}|Aficio\s*\w+\d+)\b",
    re.IGNORECASE,
)

# Ricoh software products
_SOFTWARE_NAMES = [
    "ProcessDirector", "Ricoh ProcessDirector", "RPD",
    "FusionPro", "MarcomCentral", "TotalFlow",
    "Fiery", "EFI Fiery", "Streamline NX",
    "GlobalScan NX", "Device Manager NX",
    "Printer Connector", "InfoPrint Manager",
    "RICOH Supervisor", "RICOH Streamline NX",
]
_SOFTWARE_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(s) for s in _SOFTWARE_NAMES) + r")\b",
    re.IGNORECASE,
)

# Property/setting names: typically CamelCase or dot.separated
_PROPERTY = re.compile(r"\b([A-Z][a-z]+(?:[A-Z][a-z]+){1,5})\b")
_DOT_PROPERTY = re.compile(r"\b([a-z]+\.[a-z]+(?:\.[a-z]+)*)\b", re.IGNORECASE)

# Operating systems
_OS = re.compile(
    r"\b(Windows\s*(?:Server\s*)?(?:20\d{2}(?:\s*R2)?)?|"
    r"Linux|Red\s*Hat|RHEL|SUSE|Ubuntu|AIX|"
    r"CentOS|Debian)\b",
    re.IGNORECASE,
)

# Version numbers: v4.2, 10.1.0, version 3.2.1
_VERSION = re.compile(r"\b[vV]?(\d+\.\d+(?:\.\d+)?(?:\.\d+)?)\b")

# Commands (common Ricoh/AIX-style): stopaiw, startaiw, etc.
_COMMAND = re.compile(
    r"\b(stopaiw|startaiw|stopgpe|startgpe|stopsrv|startsrv|"
    r"rpm\s+-[a-z]+|systemctl\s+\w+|service\s+\w+)\b",
    re.IGNORECASE,
)

# Memory specifications: 16 GB, 512 MB, 2 TB
_MEMORY = re.compile(r"\b(\d+(?:\.\d+)?\s*(?:GB|MB|TB|GiB|MiB))\b", re.IGNORECASE)


def extract_entities(text: str) -> ExtractedEntities:
    """Extract all Ricoh-specific entities from a text block."""
    entities = ExtractedEntities()

    # SC codes
    for m in _SC_CODE.finditer(text):
        entities.sc_codes.append(f"SC-{m.group(1)}")

    # Model numbers
    for m in _MODEL_NUM.finditer(text):
        entities.model_numbers.append(m.group(1).strip())

    # Software names
    for m in _SOFTWARE_PATTERN.finditer(text):
        entities.software_names.append(m.group(1).strip())

    # OS names
    for m in _OS.finditer(text):
        entities.os_names.append(m.group(1).strip())

    # Version numbers (filter out common false positives)
    for m in _VERSION.finditer(text):
        ver = m.group(1)
        # Skip very common version-like numbers that are probably page numbers etc.
        if len(ver) > 3:
            entities.version_numbers.append(ver)

    # Commands
    for m in _COMMAND.finditer(text):
        entities.commands.append(m.group(1).strip())

    # Memory specs
    for m in _MEMORY.finditer(text):
        entities.memory_specs.append(m.group(1).strip())

    # Property names (CamelCase)
    for m in _PROPERTY.finditer(text):
        prop = m.group(1)
        # Filter: must not be common English words, should look like a setting name
        if len(prop) > 8 and prop not in _COMMON_WORDS:
            entities.property_names.append(prop)

    # Deduplicate all fields
    entities.sc_codes = sorted(set(entities.sc_codes))
    entities.model_numbers = sorted(set(entities.model_numbers))
    entities.software_names = sorted(set(entities.software_names))
    entities.property_names = sorted(set(entities.property_names))
    entities.os_names = sorted(set(entities.os_names))
    entities.version_numbers = sorted(set(entities.version_numbers))
    entities.commands = sorted(set(entities.commands))
    entities.memory_specs = sorted(set(entities.memory_specs))

    return entities


# Common English words that match CamelCase pattern but aren't property names
_COMMON_WORDS = {
    "Introduction", "Information", "Description", "Configuration",
    "Installation", "Application", "Communication", "Documentation",
    "Troubleshooting", "Maintenance", "Operation", "Processing",
    "Connection", "Permission", "Specification", "Notification",
    "Administrator", "Environment", "Performance", "Management",
    "Verification", "Certificate", "Authentication", "Requirements",
    "Additionally", "Furthermore", "Nevertheless", "Alternatively",
}
