"""CLI entry point for the AI Data Generation Agent."""

import asyncio
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.panel import Panel
from rich.table import Table

from .config import load_config, ProviderType
from .providers.openai_provider import OpenAIProvider
from .providers.claude_provider import ClaudeProvider
from .agents.orchestrator import OrchestratorAgent
from .tools.csv_writer import CSVWriter
from .utils.logging import setup_logging

app = typer.Typer(
    name="datagen",
    help="AI-powered data generation from natural language prompts",
)
console = Console()


def get_provider(provider_type: ProviderType, config):
    """Get the appropriate LLM provider."""
    if provider_type == "openai":
        if not config.provider.openai_api_key:
            console.print("[red]Error: OPENAI_API_KEY not set[/red]")
            raise typer.Exit(1)
        return OpenAIProvider(
            api_key=config.provider.openai_api_key,
            model=config.provider.openai_model,
        )
    else:
        if not config.provider.anthropic_api_key:
            console.print("[red]Error: ANTHROPIC_API_KEY not set[/red]")
            raise typer.Exit(1)
        return ClaudeProvider(
            api_key=config.provider.anthropic_api_key,
            model=config.provider.claude_model,
        )


@app.command()
def generate(
    prompt: str = typer.Argument(..., help="Natural language description of the data to generate"),
    provider: Optional[ProviderType] = typer.Option(
        None, "--provider", "-p", help="LLM provider (openai/claude)"
    ),
    rows: int = typer.Option(100, "--rows", "-r", help="Number of rows to generate"),
    output: str = typer.Option("generated_data.csv", "--output", "-o", help="Output filename"),
    output_dir: str = typer.Option("./output", "--dir", "-d", help="Output directory"),
    max_iterations: int = typer.Option(3, "--max-iter", "-m", help="Max reflection iterations"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Verbose output"),
):
    """Generate CSV data from a natural language prompt."""
    config = load_config()
    setup_logging("DEBUG" if verbose else "INFO")

    # Use specified provider or default
    provider_type = provider or config.provider.default_provider

    console.print(Panel.fit(
        "[bold blue]AI Data Generation Agent[/bold blue]\n"
        f"Provider: {provider_type} | Rows: {rows} | Max iterations: {max_iterations}",
        title="datagen",
    ))

    # Get provider
    llm_provider = get_provider(provider_type, config)

    # Create orchestrator
    orchestrator = OrchestratorAgent(
        provider=llm_provider,
        max_iterations=max_iterations,
    )

    # Run generation
    async def run_generation():
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            task = progress.add_task("Generating data...", total=None)

            try:
                result = await orchestrator.run(prompt=prompt, rows=rows)

                progress.update(task, description="Complete!")

                return result
            except Exception as e:
                progress.update(task, description=f"[red]Error: {e}[/red]")
                raise

    try:
        result = asyncio.run(run_generation())
    except Exception as e:
        console.print(f"[red]Generation failed: {e}[/red]")
        raise typer.Exit(1)

    # Display results
    if result.is_valid:
        console.print("[green]Validation PASSED[/green]")
    else:
        console.print(f"[yellow]Validation completed with issues (best effort)[/yellow]")
        if result.validation_result:
            for issue in result.validation_result.issues[:5]:
                console.print(f"  - {issue}")

    # Export to CSV
    writer = CSVWriter(output_dir=output_dir)
    output_path = writer.write(result.data, filename=output)

    console.print(f"\n[green]Saved {len(result.data)} rows to {output_path}[/green]")

    # Show sample
    if result.data:
        table = Table(title="Sample Data (first 3 rows)")
        columns = list(result.data[0].keys())
        for col in columns:
            table.add_column(col)

        for row in result.data[:3]:
            table.add_row(*[str(row.get(col, "")) for col in columns])

        console.print(table)


@app.command()
def config_show():
    """Show current configuration."""
    config = load_config()

    table = Table(title="Current Configuration")
    table.add_column("Setting", style="cyan")
    table.add_column("Value", style="green")

    table.add_row("Default Provider", config.provider.default_provider)
    table.add_row("OpenAI Model", config.provider.openai_model)
    table.add_row("Claude Model", config.provider.claude_model)
    table.add_row("OpenAI API Key", "***" if config.provider.openai_api_key else "[red]Not set[/red]")
    table.add_row("Anthropic API Key", "***" if config.provider.anthropic_api_key else "[red]Not set[/red]")
    table.add_row("Max Iterations", str(config.agent.max_reflection_iterations))
    table.add_row("Output Directory", config.output.default_output_dir)

    console.print(table)

    errors = config.validate()
    if errors:
        console.print("\n[yellow]Configuration warnings:[/yellow]")
        for error in errors:
            console.print(f"  - {error}")


@app.command()
def version():
    """Show version information."""
    from . import __version__
    console.print(f"datagen version {__version__}")


def main():
    """Main entry point."""
    app()


if __name__ == "__main__":
    main()
