"""Header-based HTTP authentication providers."""

from abc import ABC, abstractmethod


class AuthProvider(ABC):
    """Base class for authentication providers. Authentication is header based. Providers should implement the method 'get_auth_headers' to return the necessary authorization headers."""
    
    @abstractmethod
    async def get_auth_headers(self) -> dict[str, str]:
        """Get authorization headers for requests."""
        pass

class NoAuth(AuthProvider):
    """No authentication. For testing purposes only."""
    
    async def get_auth_headers(self) -> dict[str, str]:
        """Return empty headers."""
        return {}
