from typing import List, Dict, Any

class SessionMemory:
    """
    Manages multi-turn conversation memory per session.
    """

    def __init__(self, max_turns: int = 6):
        self.max_turns = max_turns
        self.sessions: Dict[str, List[Dict[str, str]]] = {}

    def add_user_message(self, session_id: str, message: str):
        if session_id not in self.sessions:
            self.sessions[session_id] = []
        self.sessions[session_id].append({"role": "user", "content": message})
        self._trim(session_id)

    def add_assistant_message(self, session_id: str, message: str):
        if session_id not in self.sessions:
            self.sessions[session_id] = []
        self.sessions[session_id].append({"role": "assistant", "content": message})
        self._trim(session_id)

    def get_history(self, session_id: str) -> List[Dict[str, str]]:
        return self.sessions.get(session_id, [])

    def get_formatted_history(self, session_id: str) -> str:
        history = self.get_history(session_id)
        if not history:
            return "No previous conversation."
        formatted = []
        for msg in history[-self.max_turns * 2:]:
            role = "Human" if msg["role"] == "user" else "Assistant"
            formatted.append(f"{role}: {msg['content']}")
        return "\n".join(formatted)

    def clear(self, session_id: str):
        if session_id in self.sessions:
            del self.sessions[session_id]

    def _trim(self, session_id: str):
        if len(self.sessions[session_id]) > self.max_turns * 2:
            self.sessions[session_id] = self.sessions[session_id][-self.max_turns * 2:]
