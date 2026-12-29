"""Remote agent client for communicating with agents over HTTP."""

import httpx
import logging
from .agent import Agent
from .auth import AuthProvider, NoAuth


class RemoteAgent(Agent):
    """Remote agent that communicates with a remote Agent over HTTP."""
    
    def __init__(self, agent_name: str, endpoint: str, auth: AuthProvider = None, 
                timeout: float = 30.0, agent_description: str = ""):
        super().__init__(agent_name, agent_description)
        self.endpoint = endpoint
        self.auth = auth or NoAuth()
        self.timeout = timeout
    
    def _create_endpoint_path(self) -> str:
        """Create the full endpoint path for the chat request.
        
        Override this method to customize the endpoint path.
        
        Returns:
            The full URL path for the chat endpoint.
        """
        return f"{self.endpoint}/chat"
    
    def _create_payload(self, message: str, image_path: str = None) -> dict:
        """Create the payload for the chat request.
        
        Override this method to customize the payload structure.
        
        Args:
            message: The message to send.
            image_path: Optional path to an image to analyze.
            
        Returns:
            The payload dictionary to send in the HTTP request.
        """
        payload = {
            "message": message,
        }
        if image_path:
            payload["image_path"] = image_path
        return payload
    
    def extract_response_data(self, response_data: dict) -> str:
        """Extract content from the remote agent's response.
        
        Override this method to customize response extraction.
        
        Args:
            response_data: The JSON response from the remote agent.
            
        Returns:
            The extracted content from the response.
        """
        return response_data.get("content", "")
    
    async def chat(self, message: str, image_path: str = None) -> str:
        """Send a message to the remote agent over HTTP.
        
        Args:
            message: The message to send.
            image_path: Optional path to an image to analyze.
            
        Returns:
            The response from the remote agent.
        """
        headers = await self.auth.get_auth_headers()
        payload = self._create_payload(message, image_path)
        endpoint_path = self._create_endpoint_path()
        
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.post(
                    endpoint_path,
                    json=payload,
                    headers=headers
                )
                response.raise_for_status()
                data = response.json()
                return self.extract_response_data(data)
        except httpx.HTTPError as e:
            logging.error(f"Error calling remote agent '{self.agent_name}' at {self.endpoint}: {e}")
            raise
