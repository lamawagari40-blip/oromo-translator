"""Base Agent class — common interface for all specialized agents."""


class BaseAgent:
    """Base class for all agents in the Saiko multi-agent system."""

    name = "base_agent"

    def __init__(self, config=None):
        self.config = config or {}
        self.state = {}

    def run(self, *args, **kwargs):
        """Override this method in specialized agents."""
        raise NotImplementedError("Subclasses must implement run()")

    def describe(self):
        """Return a short description of this agent."""
        return f"Agent: {self.name}"
