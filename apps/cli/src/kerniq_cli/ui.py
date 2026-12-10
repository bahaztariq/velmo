"""Terminal output helpers in the Kerniq palette."""

from rich.console import Console
from rich.text import Text

console = Console(highlight=False)

PINK, SKY, YELLOW, BLUE = "#FF8DF0", "#12A8F8", "#FFC000", "#3060FF"
WIDTH = 30


def banner(title: str = "Kerniq Studio") -> None:
    t = Text()
    t.append("▌", style=PINK)
    t.append("▞", style=SKY)
    t.append("▚ ", style=YELLOW)
    t.append(title, style="bold")
    console.print()
    console.print(t)
    console.print()


def step(label: str, status: str, ok: bool | None = True) -> None:
    """Print `  Label ........ STATUS` with ok=True green, False red, None yellow."""
    color = {True: "green", False: "red", None: "yellow"}[ok]
    dots = "." * max(2, WIDTH - len(label))
    console.print(f"  {label} [dim]{dots}[/dim] [{color}]{status}[/{color}]")


def info(msg: str) -> None:
    console.print(f"  {msg}")


def error(msg: str) -> None:
    console.print(f"  [red]Error:[/red] {msg}")


def hint(msg: str) -> None:
    console.print(f"  [dim]{msg}[/dim]")
