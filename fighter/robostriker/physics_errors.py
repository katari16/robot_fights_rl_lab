"""Turn native PhysX errors into failed runs instead of plausible scores."""

from pathlib import Path


class PhysicsErrorGuard:
    def __init__(self, path=None):
        if path is None:
            import carb.settings
            import carb.tokens
            # Kit documents this setting as the current native log file.
            name = carb.settings.get_settings().get("/log/file")
            if not name:
                raise RuntimeError("Cannot locate the native physics log")
            path = carb.tokens.get_tokens_interface().resolve(name)
        self.stream = Path(path).open(errors="replace")
        self.errors = []
        self.tail = ""

    def check(self):
        text = self.tail + self.stream.read()
        for line in text.splitlines():
            if "PhysX error:" in line:
                self.errors.append(line)
        # A writer may stop partway through a line between two checks.
        self.tail = text[-1024:] if not text.endswith("\n") else ""
        if self.errors:
            raise RuntimeError("Invalid physics run: " + self.errors[0])

    def close(self):
        self.stream.close()
