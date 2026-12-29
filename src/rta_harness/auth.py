"""Authentication providers for remote agents."""

from abc import ABC, abstractmethod


class AuthProvider(ABC):
    """Base class for authentication providers."""
    
    @abstractmethod
    async def get_auth_headers(self) -> dict[str, str]:
        """Get authorization headers for requests."""
        pass

class NoAuth(AuthProvider):
    """No authentication."""
    
    async def get_auth_headers(self) -> dict[str, str]:
        """Return empty headers."""
        return {}
