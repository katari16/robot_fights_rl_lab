"""Reject native errors even when their log lines arrive in separate writes."""

from pathlib import Path
import tempfile
import unittest
from physics_errors import PhysicsErrorGuard


class PhysicsErrorTest(unittest.TestCase):
    def test_native_error_after_incremental_writes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "kit.log"
            path.write_text("[Warning] harmless renderer warning\n")
            guard = PhysicsErrorGuard(path)
            try:
                guard.check()
                with path.open("a") as writer:
                    writer.write("[Error] [omni.physx.plugin] PhysX err")
                guard.check()
                with path.open("a") as writer:
                    writer.write("or: Patch buffer overflow detected\n")
                with self.assertRaisesRegex(RuntimeError, "Patch buffer overflow"):
                    guard.check()
            finally:
                guard.close()


if __name__ == "__main__":
    unittest.main()
