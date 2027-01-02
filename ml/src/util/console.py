"""Small helpers that make the printed output easy to read."""
import pandas as pd


def print_section(title: str):
    """A banner above every part of the output."""
    print(f"\n{'=' * 90}\n{title}\n{'=' * 90}")


def print_table(table: pd.DataFrame, title: str | None = None, decimals: int = 3):
    if title:
        print(f"\n{title}")
    print(table.round(decimals).to_string(index=False))


def print_settings(settings: dict):
    """One 'name : value' line per setting, with the values under each other."""
    width = max(len(name) for name in settings)
    for name, value in settings.items():
        print(f"  {name:<{width}} : {value:.4g}" if isinstance(value, float) else f"  {name:<{width}} : {value}")
