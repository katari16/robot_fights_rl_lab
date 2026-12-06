"""Turn native PhysX errors into failed runs instead of plausible scores."""


class PhysicsErrorGuard:
    def __init__(self):
        import carb.logging
        self.errors = []
        self.logging = carb.logging.acquire_logging()
        self.handle = self.logging.add_logger(self.on_log)

    def on_log(self, *fields):
        # Native log callbacks may run on another thread. Only retain evidence
        # here; raising or calling back into the logger would be unsafe.
        for field in fields:
            if isinstance(field, str) and "PhysX error:" in field:
                self.errors.append(field)

    def check(self):
        if self.errors:
            raise RuntimeError("Invalid physics run: " + self.errors[0])

    def close(self):
        self.logging.remove_logger(self.handle)
