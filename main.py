from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from rich.markdown import Markdown
from engine.orchestrator import Orchestrator
from engine.config import LLM_PROVIDER

console = Console()


def print_banner():
    banner = Text()
    banner.append("AI Co-Worker Engine", style="bold cyan")
    banner.append(" — Edtronaut Simulation Prototype\n", style="dim")
    banner.append(f"Mode: {'🟢 Live (Gemini)' if LLM_PROVIDER == 'google' else '🟡 Mock (No API Key)'}", style="yellow")
    console.print(Panel(banner, border_style="cyan"))


def print_agents(agents: list[dict]):
    table = Table(title="Available Co-Workers", border_style="cyan")
    table.add_column("ID", style="bold green")
    table.add_column("Name", style="bold white")
    table.add_column("Title", style="dim")
    for agent in agents:
        table.add_row(agent["id"], agent["name"], agent["title"])
    console.print(table)


def print_status(status: dict):
    if not status.get("persona"):
        return
    table = Table(title="Session Status", border_style="yellow")
    table.add_column("Field", style="bold")
    table.add_column("Value")
    table.add_row("Co-Worker", f"{status['persona']} ({status['title']})")
    table.add_row("Turns", str(status["turns"]))
    table.add_row("Relationship", f"{status['relationship_score']}/100")
    if status["facts"]:
        facts_str = "\n".join(f"• {k}: {v}" for k, v in status["facts"].items())
        table.add_row("Key Decisions", facts_str)
    console.print(table)


def print_response(name: str, text: str):
    console.print(Panel(
        Markdown(text),
        title=f"[bold magenta]{name}[/bold magenta]",
        border_style="magenta",
        padding=(1, 2),
    ))


def show_help():
    help_text = (
        "[bold cyan]Commands:[/bold cyan]\n"
        "  [green]/select <id>[/green]  — Switch to a co-worker (ceo, chro, regional_manager)\n"
        "  [green]/status[/green]       — Show current session status\n"
        "  [green]/agents[/green]       — List available co-workers\n"
        "  [green]/reset[/green]        — Reset current conversation\n"
        "  [green]/help[/green]         — Show this help message\n"
        "  [green]/quit[/green]         — Exit the simulation\n"
        "\n"
        "Type anything else to chat with the selected co-worker."
    )
    console.print(Panel(help_text, title="Help", border_style="blue"))


def main():
    print_banner()
    orchestrator = Orchestrator()
    agents = orchestrator.list_agents()
    print_agents(agents)
    show_help()

    console.print("\n[dim]Select a co-worker to begin the simulation.[/dim]\n")

    while True:
        try:
            user_input = console.input("[bold green]You > [/bold green]").strip()
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Exiting simulation.[/dim]")
            break

        if not user_input:
            continue

        if user_input.startswith("/"):
            parts = user_input.split(maxsplit=1)
            command = parts[0].lower()
            arg = parts[1] if len(parts) > 1 else ""

            if command == "/quit":
                console.print("[dim]Goodbye.[/dim]")
                break
            elif command == "/help":
                show_help()
            elif command == "/agents":
                print_agents(agents)
            elif command == "/status":
                print_status(orchestrator.get_status())
            elif command == "/select":
                if not arg:
                    console.print("[red]Usage: /select <agent_id>[/red]")
                    continue
                greeting = orchestrator.select_agent(arg.strip())
                agent_info = orchestrator.agents.get(arg.strip())
                if agent_info:
                    print_response(agent_info.persona["name"], greeting)
                else:
                    console.print(f"[red]{greeting}[/red]")
            elif command == "/reset":
                if orchestrator.active_agent_id:
                    orchestrator.agents[orchestrator.active_agent_id].memory.reset()
                    console.print("[yellow]Conversation reset.[/yellow]")
                else:
                    console.print("[red]No active agent to reset.[/red]")
            else:
                console.print(f"[red]Unknown command: {command}. Type /help for options.[/red]")
            continue

        if not orchestrator.active_agent_id:
            console.print("[red]No co-worker selected. Use /select <id> first.[/red]")
            continue

        response = orchestrator.chat(user_input)
        agent = orchestrator.agents[orchestrator.active_agent_id]
        print_response(agent.persona["name"], response)


if __name__ == "__main__":
    main()
