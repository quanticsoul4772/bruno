# SPDX-License-Identifier: AGPL-3.0-or-later
# Vast.ai GPU Cloud Management CLI for Bruno
#
# A clean Python replacement for runpod.ps1 that uses:
# - Fabric for SSH (no shell escaping hell!)
# - Rich for beautiful terminal output
# - Click for CLI structure

import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import NoReturn, Optional

import click
from rich.console import Console
from rich.layout import Layout
from rich.live import Live
from rich.markup import escape
from rich.panel import Panel

# Progress imports removed - were unused
from rich.table import Table
from rich.text import Text

from .config import hide_password
from .exceptions import ConfigurationError, SSHError
from .logging import get_logger
from .utils import escape_no_tag

logger = get_logger(__name__)

# Lazy imports for fabric to avoid import errors if not installed
try:
    from fabric import Connection

    FABRIC_AVAILABLE = True
except ImportError:
    FABRIC_AVAILABLE = False
    Connection = None

# Text such as :ab: is not meant as an emoji.
console = Console(emoji=False)

# GPU Tier Configurations
GPU_TIERS = {
    "RTX_4090": {
        "gpu_name": "RTX_4090",
        "max_price": 1.00,
        "min_vram": 24,
        "disk_gb": 50,
        "description": "24GB VRAM - Good for 7B-8B models",
    },
    "A6000": {
        "gpu_name": "RTX_A6000",
        "max_price": 1.50,
        "min_vram": 48,
        "disk_gb": 80,
        "description": "48GB VRAM - Good for 14B-30B models",
    },
    "A100_40GB": {
        "gpu_name": "A100",
        "max_price": 2.00,
        "min_vram": 40,
        "disk_gb": 100,
        "description": "40GB VRAM - Good for 14B-32B models",
    },
    "A100_80GB": {
        "gpu_name": "A100",
        "max_price": 3.50,
        "min_vram": 80,
        "disk_gb": 150,
        "description": "80GB VRAM - Good for 32B-70B models",
    },
    "A100_SXM": {
        "gpu_name": "A100_SXM4",
        "max_price": 4.00,
        "min_vram": 80,
        "disk_gb": 150,
        "description": "80GB VRAM SXM4 - Fastest A100 variant",
    },
    "H100": {
        "gpu_name": "H100",
        "max_price": 6.00,
        "min_vram": 80,
        "disk_gb": 150,
        "description": "80GB VRAM - Fastest, good for 70B+ models",
    },
    "H200": {
        "gpu_name": "H200",
        "max_price": 8.00,
        "min_vram": 141,
        "disk_gb": 200,
        "description": "141GB VRAM - Best for 32B-70B+ models, fastest PCA",
    },
}

DEFAULT_IMAGE = "pytorch/pytorch:2.4.0-cuda12.4-cudnn9-devel"
MIN_DOWNLOAD_SPEED = 50  # Reduced from 200 - still adequate for model downloads
MODELS_DIR = "/workspace/models"


# Regex pattern for valid API keys (alphanumeric, hyphens, underscores only)
# This prevents command injection when passing keys through shell (especially WSL)
API_KEY_PATTERN = re.compile(r"^[A-Za-z0-9_-]+$")


class APIKeyValidationError(ValueError):
    """Raised when an API key contains invalid characters."""

    pass


class EnvFileEncodingError(ValueError):
    """Raised when .env file has incorrect encoding (e.g., UTF-16 instead of UTF-8)."""

    pass


def validate_api_key(api_key: str) -> bool:
    """Validate that an API key contains only safe characters.

    This prevents command injection vulnerabilities when the API key
    is passed through shell commands (especially via WSL).

    Args:
        api_key: The API key to validate.

    Returns:
        True if valid, raises APIKeyValidationError if invalid.

    Raises:
        APIKeyValidationError: If the API key contains shell metacharacters.
    """
    if not api_key:
        return True  # Empty keys are allowed (will fail later with clear message)

    if not API_KEY_PATTERN.match(api_key):
        raise APIKeyValidationError(
            "VAST_API_KEY contains invalid characters. "
            "Only alphanumeric characters, hyphens, and underscores are allowed. "
            "This prevents command injection when using WSL."
        )

    return True


def check_env_file_encoding(env_file: Path) -> None:
    """Check that .env file is UTF-8 encoded, not UTF-16 or other encodings.

    Windows Notepad and some other editors save files in UTF-16 by default,
    which causes UnicodeDecodeError when reading with UTF-8.

    Args:
        env_file: Path to the .env file to check.

    Raises:
        EnvFileEncodingError: If the file is not UTF-8 encoded.
    """
    if not env_file.exists():
        return

    # Read first few bytes to check for BOM (Byte Order Mark)
    with open(env_file, "rb") as f:
        header = f.read(4)

    if not header:
        return  # Empty file is fine

    # Check for UTF-32 BOM FIRST (must be before UTF-16 since they share prefix)
    # UTF-32 LE: 0xFF 0xFE 0x00 0x00
    # UTF-32 BE: 0x00 0x00 0xFE 0xFF
    if header == b"\xff\xfe\x00\x00" or header == b"\x00\x00\xfe\xff":
        raise EnvFileEncodingError(
            ".env file is encoded as UTF-32, but UTF-8 is required.\n"
            "Re-save the file with UTF-8 encoding."
        )

    # Check for UTF-16 BOM (most common issue from Windows Notepad)
    # UTF-16 LE: 0xFF 0xFE
    # UTF-16 BE: 0xFE 0xFF
    if header[:2] == b"\xff\xfe" or header[:2] == b"\xfe\xff":
        encoding_type = "UTF-16 LE" if header[:2] == b"\xff\xfe" else "UTF-16 BE"
        raise EnvFileEncodingError(
            f".env file is encoded as {encoding_type}, but UTF-8 is required.\n"
            "\n"
            "This commonly happens when the file is saved with Windows Notepad.\n"
            "\n"
            "To fix, run one of these commands:\n"
            "  Linux/Mac: iconv -f UTF-16LE -t UTF-8 .env > .env.tmp && mv .env.tmp .env\n"
            "  Windows:   Get-Content .env | Set-Content -Encoding UTF8 .env.fixed; Move-Item .env.fixed .env -Force\n"
            "\n"
            "Or check encoding with: file .env"
        )

    # Check for null bytes which indicate UTF-16 without BOM
    # (e.g., H.F._.T.O.K.E.N. pattern where . is null byte)
    if b"\x00" in header:
        raise EnvFileEncodingError(
            ".env file appears to be UTF-16 encoded (contains null bytes).\n"
            "\n"
            "To fix, run one of these commands:\n"
            "  Linux/Mac: iconv -f UTF-16LE -t UTF-8 .env > .env.tmp && mv .env.tmp .env\n"
            "  Windows:   Get-Content .env | Set-Content -Encoding UTF8 .env.fixed; Move-Item .env.fixed .env -Force\n"
            "\n"
            "Or check encoding with: file .env"
        )


@dataclass
class VastConfig:
    """Configuration for Vast.ai connection."""

    api_key: str
    instance_id: Optional[str] = None
    ssh_host: Optional[str] = None
    ssh_port: Optional[int] = None
    local_models_dir: str = "./models"

    @classmethod
    def from_env(cls) -> "VastConfig":
        """Load configuration from environment variables and .env file.

        Raises:
            APIKeyValidationError: If VAST_API_KEY contains shell metacharacters.
            EnvFileEncodingError: If .env file is not UTF-8 encoded.
        """
        # Try to load from .env file first
        env_file = Path(".env")
        if env_file.exists():
            # Check encoding before attempting to read
            check_env_file_encoding(env_file)

            for line in env_file.read_text().splitlines():
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, value = line.split("=", 1)
                    key = key.strip()
                    value = value.strip().strip('"').strip("'")
                    if value and value != "your_api_key_here":
                        os.environ.setdefault(key, value)

        api_key = os.environ.get("VAST_API_KEY", "")

        # SECURITY: Validate API key format to prevent command injection
        validate_api_key(api_key)

        return cls(
            api_key=api_key,
            local_models_dir=os.environ.get("LOCAL_MODELS_DIR", "./models"),
        )


def find_vastai_cli() -> list[str]:
    """Find the vastai CLI executable. Returns command prefix list."""
    # Check for vast.exe in current directory or script directory
    script_dir = Path(
        __file__
    ).parent.parent.parent  # Go up from src/bruno to project root
    for vast_path in [
        Path("vast.exe"),
        Path("vast"),
        script_dir / "vast.exe",
        script_dir / "vast",
    ]:
        if vast_path.exists():
            return [str(vast_path.absolute())]

    # Check if vastai is in PATH
    if shutil.which("vastai"):
        return ["vastai"]

    if shutil.which("vast"):
        return ["vast"]

    # On Windows, try WSL
    if sys.platform == "win32":
        # Check if WSL is available
        try:
            result = subprocess.run(["wsl", "--status"], capture_output=True, timeout=5)
            if result.returncode == 0:
                # Check if vastai is installed in WSL
                result = subprocess.run(
                    ["wsl", "-e", "which", "vastai"],
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                if result.returncode == 0 and result.stdout.strip():
                    # Return WSL command - we'll handle env vars specially
                    return ["wsl", "-e", "vastai"]
        except (subprocess.TimeoutExpired, FileNotFoundError):
            pass

    # Default - will fail but with a clear error
    return ["vastai"]


def run_vastai_cmd(
    args: list[str], config: VastConfig, answer: Optional[str] = None
) -> tuple[int, str, str]:
    """Run a vastai CLI command and return (returncode, stdout, stderr).

    The answer is for a question of the command, which nobody sees.
    """
    env = os.environ.copy()
    if config.api_key:
        env["VAST_API_KEY"] = config.api_key
    else:
        # Check if API key might be missing
        if not os.environ.get("VAST_API_KEY"):
            return (
                1,
                "",
                "VAST_API_KEY not set. Add it to .env file or set environment variable.",
            )

    cmd_prefix = find_vastai_cli()

    # If using WSL, we need to pass the API key explicitly since WSL has its own env
    if cmd_prefix and cmd_prefix[0] == "wsl" and config.api_key:
        # Modify command to pass env var through WSL
        # Escape any special characters in the API key
        escaped_key = config.api_key.replace("'", "'\"'\"'")
        cmd = [
            "wsl",
            "-e",
            "bash",
            "-c",
            f"VAST_API_KEY='{escaped_key}' vastai {shlex.join(args)}",
        ]
    else:
        cmd = cmd_prefix + args

    try:
        result = subprocess.run(
            cmd, input=answer, capture_output=True, text=True, env=env, timeout=120
        )
        return result.returncode, result.stdout, result.stderr
    except FileNotFoundError:
        error_msg = (
            "Vast.ai CLI not found. Install it with:\n"
            "  pip install vastai\n"
            "Or download vast.exe to your project directory."
        )
        return 1, "", error_msg
    except subprocess.TimeoutExpired:
        return 1, "", "Command timed out"


def vastai_failed(code: int, stdout: str, stderr: str) -> bool:
    """Report whether a vastai CLI command failed.

    It ends with status 0 after an error of Vast.ai too. Old releases print the error
    to stdout. New ones print it to stderr and leave stdout empty.
    """
    return (
        code != 0
        or stdout.lstrip().lower().startswith("failed with error")
        or (not stdout.strip() and bool(stderr.strip()))
    )


def end_with_error(text: str, *outputs: str, hint: str = "") -> NoReturn:
    """Print an error with the outputs of the vastai CLI and end with status 1."""
    console.print(f"[red]{escape(text)}[/]")
    for output in outputs:
        if output.strip():
            console.print(output.strip(), markup=False)
    if hint:
        console.print(f"[yellow]{escape(hint)}[/]")
    sys.exit(1)


def change_instance(action: str, instance_id: str, config: VastConfig) -> str:
    """Stop, start or destroy an instance and return what the vastai CLI prints.

    End with status 1 unless Vast.ai confirms the change. The CLI ends with status 0
    even when Vast.ai refuses, so only its text tells. New releases ask before they
    destroy an instance.
    """
    doing, done = {
        "stop": ("stopping", "stopped"),
        "start": ("starting", "started"),
        "destroy": ("destroying", "destroyed"),
    }[action]
    answer = "y\n" if action == "destroy" else None
    code, stdout, stderr = run_vastai_cmd(
        [action, "instance", instance_id], config, answer
    )
    if f"{doing} instance {instance_id}." in stdout:
        return stdout
    risk = "" if action == "start" else "It may still cost money. "
    end_with_error(
        f"Error: Vast.ai did not confirm that instance {instance_id} is {done}",
        stdout.rpartition("[y/N]")[2],
        stderr,
        hint=f"{risk}Check it with: bruno-vast list",
    )


def get_instances(config: VastConfig) -> list[dict]:
    """Get list of Vast.ai instances. End with status 1 if it cannot be read."""
    code, stdout, stderr = run_vastai_cmd(["show", "instances", "--raw"], config)
    if vastai_failed(code, stdout, stderr):
        logger.debug(
            "get_instances API call failed",
            exit_code=code,
            stderr=stderr[:200] if stderr else None,
        )
        end_with_error("Error: Could not get the list of instances", stdout, stderr)
    if not stdout.strip():
        logger.debug("get_instances returned empty response")
        return []
    try:
        return json.loads(stdout)
    except json.JSONDecodeError as e:
        logger.debug(
            "get_instances JSON parse error",
            error=str(e),
            response_preview=stdout[:200] if stdout else None,
        )
        end_with_error("Error: Could not read the list of instances", stdout, stderr)


def get_running_instance(config: VastConfig) -> Optional[dict]:
    """Get the first running instance."""
    instances = get_instances(config)
    if not instances:
        # Debug: show what CLI we're using
        cmd_prefix = find_vastai_cli()
        logger.debug(
            "No instances found",
            cli_command=" ".join(cmd_prefix),
        )
        console.print(f"[dim]CLI: {escape(' '.join(cmd_prefix))}[/]")
        return None
    for inst in instances:
        if inst.get("actual_status") == "running" or inst.get("status") == "running":
            return inst
    logger.debug(
        "No running instance found, returning first instance",
        instance_id=instances[0].get("id") if instances else None,
    )
    return instances[0] if instances else None


def get_ssh_info(
    instance_id: str, config: VastConfig, verbose: bool = False
) -> Optional[tuple[str, int]]:
    """Get SSH host and port for an instance.

    Handles multiple SSH URL formats from Vast.ai:
    - ssh://root@ssh1.vast.ai:35702
    - ssh://root@192.168.1.1:35702
    - ssh -p 35702 root@192.168.1.1
    - ssh -p 35702 root@ssh1.vast.ai
    """
    code, stdout, stderr = run_vastai_cmd(["ssh-url", str(instance_id)], config)

    if verbose:
        console.print(
            f"[dim]SSH URL response (code={code}): {escape(stdout.strip())}[/]"
        )
        if stderr:
            console.print(f"[dim]SSH URL stderr: {escape(stderr.strip())}[/]")

    if code != 0:
        logger.debug(
            "get_ssh_info failed",
            instance_id=instance_id,
            exit_code=code,
            stderr=stderr[:200] if stderr else None,
        )
        if verbose or stderr:
            console.print(
                f"[red]Failed to get SSH URL for instance {escape(str(instance_id))}[/]"
            )
            if stderr:
                console.print(f"[red]Error: {escape(stderr)}[/]")
            if "api-key" in stderr.lower() or "unauthorized" in stderr.lower():
                console.print("[yellow]Hint: Check your VAST_API_KEY in .env file[/]")
        return None

    # Parse multiple SSH URL formats
    # Format 1: ssh://user@host:port (hostname like ssh1.vast.ai)
    match = re.search(r"ssh://([^@]+)@([^:]+):(\d+)", stdout)
    if match:
        return match.group(2), int(match.group(3))

    # Format 2: ssh -p PORT user@host (IP address)
    match = re.search(r"-p\s+(\d+)\s+([^@]+)@([\d.]+)", stdout)
    if match:
        return match.group(3), int(match.group(1))

    # Format 3: ssh -p PORT user@hostname (hostname like ssh1.vast.ai)
    match = re.search(r"-p\s+(\d+)\s+([^@]+)@(\S+)", stdout)
    if match:
        return match.group(3), int(match.group(1))

    # Format 4: user@host:port without ssh:// prefix
    match = re.search(r"([^@]+)@([^:]+):(\d+)", stdout)
    if match:
        return match.group(2), int(match.group(3))

    logger.debug(
        "Could not parse SSH URL format",
        instance_id=instance_id,
        raw_output=stdout.strip()[:200] if stdout else None,
    )
    if verbose:
        console.print(
            f"[yellow]Warning: Could not parse SSH URL format: {escape(stdout.strip())}[/]"
        )
    return None


def get_connection(instance_id: str, config: VastConfig) -> Optional["Connection"]:
    """Create a Fabric SSH connection to the instance."""
    if not FABRIC_AVAILABLE:
        logger.debug("Fabric library not available for SSH connection")
        console.print("[red]Error: fabric not installed. Run: pip install fabric[/]")
        return None

    ssh_info = get_ssh_info(instance_id, config)
    if not ssh_info:
        logger.debug(
            "Cannot create connection - SSH info unavailable",
            instance_id=instance_id,
        )
        console.print("[red]Error: Could not get SSH info for instance[/]")
        return None

    host, port = ssh_info

    # Try common SSH key locations
    ssh_key = None
    for key_path in [
        Path.home() / ".ssh" / "id_ed25519",
        Path.home() / ".ssh" / "id_rsa",
    ]:
        if key_path.exists():
            ssh_key = str(key_path)
            break

    connect_kwargs = {
        "look_for_keys": True,
        "allow_agent": True,
    }
    if ssh_key:
        connect_kwargs["key_filename"] = ssh_key

    return Connection(
        host=host,
        port=port,
        user="root",
        connect_kwargs=connect_kwargs,
        connect_timeout=30,
    )


def safe_ssh_connect(conn: "Connection", timeout: int = 30) -> bool:
    """Safely open SSH connection with comprehensive error handling.

    Args:
        conn: Fabric Connection object (not yet opened)
        timeout: Connection timeout in seconds (default: 30)

    Returns:
        True if connection succeeded, False otherwise

    Note:
        Prints user-friendly error messages for common failure modes.
        Use this instead of calling conn.open() directly.
    """
    try:
        conn.open()
        return True
    except TimeoutError:
        console.print(f"[red]SSH connection timeout after {timeout}s[/]")
        console.print("[yellow]Solutions:[/]")
        console.print("  1. Check instance is running: bruno-vast list")
        console.print("  2. Verify network connectivity")
        console.print("  3. Try again with longer timeout")
        return False
    except PermissionError:
        console.print("[red]SSH authentication failed[/]")
        console.print("[yellow]Solutions:[/]")
        console.print("  1. Check SSH keys: ls ~/.ssh/")
        console.print("  2. Verify key loaded: ssh-add -l")
        console.print("  3. Check Vast.ai instance allows key auth")
        return False
    except ConnectionRefusedError:
        console.print("[red]SSH connection refused[/]")
        console.print("[yellow]Solutions:[/]")
        console.print("  1. Verify instance is running (not stopped/destroyed)")
        console.print("  2. Check firewall isn't blocking SSH")
        console.print("  3. Verify correct port number")
        return False
    except EOFError:
        console.print("[red]SSH connection closed unexpectedly[/]")
        console.print("[yellow]Instance may have crashed or been terminated[/]")
        return False
    except SSHError:
        # Re-raise our custom SSH errors
        raise
    except Exception as e:
        # Unexpected errors - log and report
        logger.error(f"Unexpected SSH connection error: {e}")
        console.print(f"[red]SSH error: {escape(str(e))}[/]")
        console.print("[yellow]Try: bruno-vast list to check instance status[/]")
        return False


def run_ssh_command(
    conn: "Connection",
    command: str,
    hide: bool = True,
    timeout: int = 60,
    critical: bool = False,
) -> str:
    """Run a command via SSH with timeout and return stdout.

    Args:
        conn: Fabric SSH connection (must already be opened with safe_ssh_connect)
        command: Command to execute
        hide: Hide command output (default: True)
        timeout: Command timeout in seconds (default: 60)
            Use 60s for quick commands, 300s for long operations
        critical: If True, raise SSHError on failure. If False, return empty string (default)

    Returns:
        Command stdout on success, empty string on non-critical failure

    Raises:
        SSHError: If critical=True and command fails or times out

    Examples:
        # Quick command (60s timeout, non-critical)
        output = run_ssh_command(conn, "ls /workspace")

        # Long operation (300s timeout, critical)
        run_ssh_command(conn, "apt-get update", timeout=300, critical=True)

        # Critical command that must succeed
        run_ssh_command(conn, "mkdir -p /workspace", critical=True)
    """
    try:
        # Wrap command with GNU timeout for time limiting
        # timeout command exits with 124 if command times out
        timeout_command = f"timeout {timeout} bash -c {shlex.quote(command)}"
        result = conn.run(timeout_command, hide=hide, warn=True)

        # Check if command timed out (exit code 124)
        if result.return_code == 124:
            if critical:
                raise SSHError(
                    f"SSH command timed out after {timeout}s. "
                    f"Solutions: 1) Increase timeout for long operations "
                    f"2) Check if command is hanging 3) Verify network stability"
                )
            return ""

        # Return stdout if successful, empty string if failed
        return result.stdout if result and result.ok else ""

    except TimeoutError as e:
        # Network/connection timeout (different from command timeout)
        if critical:
            raise SSHError(
                f"SSH connection timeout after {timeout}s. "
                f"Solutions: 1) Check network connection 2) Increase timeout "
                f"3) Verify instance is responsive"
            ) from e
        return ""
    except (OSError, EOFError) as e:
        # Connection errors: socket issues, connection closed
        if critical:
            raise SSHError(
                f"SSH connection error: {e}. "
                f"Solutions: 1) Check instance status 2) Verify network connection "
                f"3) Restart SSH connection"
            ) from e
        return ""
    except KeyboardInterrupt:
        # CRITICAL: Always let user interrupt
        raise


# Input Validation Functions
def validate_instance_id(instance_id: int) -> int:
    """Validate Vast.ai instance ID.

    Args:
        instance_id: Instance ID to validate

    Returns:
        Validated instance ID

    Raises:
        ConfigurationError: If instance ID is invalid
    """
    if not isinstance(instance_id, int):
        raise ConfigurationError(
            f"Instance ID must be an integer, got: {type(instance_id).__name__}"
        )
    if instance_id <= 0:
        raise ConfigurationError(f"Instance ID must be positive, got: {instance_id}")
    if instance_id > 999999999:  # Reasonable upper bound
        raise ConfigurationError(
            f"Instance ID too large (max 999999999), got: {instance_id}"
        )
    return instance_id


def validate_model_name(model_name: str) -> str:
    """Validate and sanitize model name to prevent path traversal and command injection.

    Args:
        model_name: Model name to validate

    Returns:
        Validated model name

    Raises:
        ConfigurationError: If model name contains dangerous patterns
    """
    if not model_name or not isinstance(model_name, str):
        raise ConfigurationError("Model name must be a non-empty string")

    # Check for path traversal attempts
    if ".." in model_name:
        raise ConfigurationError(
            "Invalid model name: path traversal blocked (contains '..')"
        )

    # Check for absolute paths (security risk)
    if model_name.startswith("/") or (len(model_name) > 1 and model_name[1] == ":"):
        raise ConfigurationError("Invalid model name: absolute paths not allowed")

    # Check for shell metacharacters that could enable command injection
    dangerous_chars = [";", "|", "&", "$", "`", "\n", "\r", "<", ">"]
    for char in dangerous_chars:
        if char in model_name:
            raise ConfigurationError(
                f"Invalid model name: contains dangerous character '{char}'"
            )

    # Reasonable length limit
    if len(model_name) > 500:
        raise ConfigurationError(
            f"Model name too long (max 500 chars), got: {len(model_name)}"
        )

    return model_name


def validate_path(
    path: str, must_exist: bool = False, must_be_dir: bool = False
) -> Path:
    """Validate and sanitize file path to prevent traversal attacks.

    Args:
        path: Path to validate
        must_exist: If True, path must exist
        must_be_dir: If True, path must be a directory

    Returns:
        Validated Path object

    Raises:
        ConfigurationError: If path is invalid or dangerous
    """
    if not path or not isinstance(path, str):
        raise ConfigurationError("Path must be a non-empty string")

    # Convert to Path object for validation
    try:
        path_obj = Path(path).resolve()
    except (ValueError, OSError) as e:
        raise ConfigurationError(f"Invalid path format: {e}") from e

    # Check for path traversal attempts
    if ".." in path:
        raise ConfigurationError("Invalid path: path traversal blocked (contains '..')")

    # Validate existence if required
    if must_exist and not path_obj.exists():
        raise ConfigurationError(f"Path does not exist: {path_obj}")

    # Validate directory if required
    if must_be_dir and path_obj.exists() and not path_obj.is_dir():
        raise ConfigurationError(f"Path is not a directory: {path_obj}")

    return path_obj


def validate_gpu_tier(tier: str) -> str:
    """Validate GPU tier name.

    Args:
        tier: GPU tier name

    Returns:
        Validated tier name

    Raises:
        ConfigurationError: If tier is invalid
    """
    if not tier or not isinstance(tier, str):
        raise ConfigurationError("GPU tier must be a non-empty string")

    if tier not in GPU_TIERS:
        available = ", ".join(GPU_TIERS.keys())
        raise ConfigurationError(f"Invalid GPU tier: {tier}. Available: {available}")

    return tier


def validate_disk_size(disk_gb: int) -> int:
    """Validate disk size.

    Args:
        disk_gb: Disk size in GB

    Returns:
        Validated disk size

    Raises:
        ConfigurationError: If disk size is invalid
    """
    if not isinstance(disk_gb, int):
        raise ConfigurationError(
            f"Disk size must be an integer, got: {type(disk_gb).__name__}"
        )
    if disk_gb < 50:
        raise ConfigurationError(f"Disk size too small (min 50GB), got: {disk_gb}GB")
    if disk_gb > 10000:  # 10TB reasonable upper bound
        raise ConfigurationError(f"Disk size too large (max 10000GB), got: {disk_gb}GB")
    return disk_gb


def validate_and_convert_instance_id(instance_id_str: str) -> str:
    """Helper to validate instance ID string and return validated string.

    Args:
        instance_id_str: Instance ID as string

    Returns:
        Validated instance ID as string

    Raises:
        ValueError: If not a valid number
        ConfigurationError: If invalid instance ID
    """
    instance_id_int = int(instance_id_str)  # Can raise ValueError
    validate_instance_id(instance_id_int)  # Can raise ConfigurationError
    return str(instance_id_int)


# CLI Commands
@click.group()
@click.pass_context
def cli(ctx):
    """Bruno Vast.ai GPU Cloud Management CLI.

    Manage GPU instances on Vast.ai for neural behavior engineering.
    """
    ctx.ensure_object(dict)
    ctx.obj["config"] = VastConfig.from_env()


@cli.command("tiers")
def show_tiers():
    """Show available GPU tiers and pricing."""
    table = Table(title="Available GPU Tiers")
    table.add_column("Tier", style="cyan")
    table.add_column("VRAM", justify="right")
    table.add_column("Max Price", justify="right")
    table.add_column("Description")

    for name, tier in GPU_TIERS.items():
        table.add_row(
            name,
            f"{tier['min_vram']}GB",
            f"${tier['max_price']}/hr",
            tier["description"],
        )

    console.print(table)
    console.print()
    console.print("[yellow]Model size recommendations:[/]")
    console.print("  7B-8B models   -> RTX_4090 (1 GPU)")
    console.print("  14B-30B models -> A6000 or A100_40GB (1 GPU)")
    console.print("  32B models     -> A100_80GB or H200 (1 GPU)")
    console.print("  70B-72B models -> H200 (1 GPU) or A100_80GB (2 GPUs)")


@cli.command("gpus")
@click.argument("tier", default="RTX_4090")
@click.pass_context
def search_gpus(ctx, tier: str):
    """Search available GPU offers."""
    config = ctx.obj["config"]

    if tier not in GPU_TIERS:
        console.print(f"[red]Unknown tier: {escape(tier)}[/]")
        console.print(f"Valid tiers: {', '.join(GPU_TIERS.keys())}")
        return

    tier_config = GPU_TIERS[tier]
    console.print(f"Searching Vast.ai GPU offers for [cyan]{tier}[/]...")
    console.print(f"({tier_config['description']})")

    # Build search query
    vram_mb = tier_config["min_vram"] * 1024
    query = (
        f"gpu_name={tier_config['gpu_name']} "
        f"rentable=true num_gpus>=1 "
        f"inet_down>={MIN_DOWNLOAD_SPEED} "
        f"dph<={tier_config['max_price']}"
    )
    if tier_config["min_vram"] >= 40:
        query += f" gpu_ram>={vram_mb}"

    code, stdout, stderr = run_vastai_cmd(
        ["search", "offers", query, "--order", "dph", "--limit", "20"],
        config,
    )
    if vastai_failed(code, stdout, stderr):
        end_with_error("Error: Could not search for GPU offers", stdout, stderr)
    console.print(stdout, markup=False)


@cli.command("create")
@click.argument("tier", default="RTX_4090")
@click.argument("num_gpus", default=1, type=int)
@click.option(
    "--disk",
    "-d",
    type=int,
    default=None,
    help="Disk size in GB (overrides tier default)",
)
@click.option(
    "--relaxed",
    "-r",
    is_flag=True,
    help="Relax filters: no inet_down requirement, 2x price tolerance",
)
@click.pass_context
def create_pod(ctx, tier: str, num_gpus: int, disk: int | None, relaxed: bool):
    """Create a new Vast.ai instance."""
    config = ctx.obj["config"]

    if not config.api_key:
        console.print("[red]Error: VAST_API_KEY not set![/]")
        console.print("Set: export VAST_API_KEY='your-key'")
        return

    # Validate inputs
    try:
        tier = validate_gpu_tier(tier)
    except ConfigurationError as e:
        console.print(f"[red]Validation Error: {escape(str(e))}[/]")
        return

    if not isinstance(num_gpus, int) or num_gpus < 1 or num_gpus > 8:
        console.print(f"[red]Invalid num_gpus: must be 1-8, got {num_gpus}[/]")
        return

    tier_config = GPU_TIERS[tier]
    disk_gb = tier_config["disk_gb"]
    max_price = tier_config["max_price"] * num_gpus

    # Double price tolerance if relaxed mode
    if relaxed:
        max_price *= 2

    # Override disk size if specified via --disk flag
    if disk is not None:
        try:
            disk_gb = validate_disk_size(disk)
        except ConfigurationError as e:
            console.print(f"[red]Validation Error: {escape(str(e))}[/]")
            return
    elif num_gpus > 1:
        disk_gb = max(disk_gb, 400)  # 32B+ models need more space for weights + cache

    console.print()
    relaxed_str = " [yellow](relaxed mode)[/]" if relaxed else ""
    console.print(
        Panel.fit(
            f"[bold]Creating Vast.ai Instance[/]{relaxed_str}\n\n"
            f"GPU Tier: [cyan]{tier}[/] ({tier_config['description']})\n"
            f"Num GPUs: [cyan]{num_gpus}[/]\n"
            f"Disk: [cyan]{disk_gb} GB[/]\n"
            f"Max price: [cyan]${max_price}/hr[/]",
            title="Configuration",
        )
    )

    # Find best offer
    console.print("\n[yellow]Finding best GPU offer...[/]")

    vram_mb = tier_config["min_vram"] * 1024

    # Build query - relaxed mode skips inet_down filter
    if relaxed:
        query = (
            f"gpu_name={tier_config['gpu_name']} "
            f"rentable=true num_gpus>={num_gpus} "
            f"dph<={max_price}"
        )
    else:
        query = (
            f"gpu_name={tier_config['gpu_name']} "
            f"rentable=true num_gpus>={num_gpus} "
            f"inet_down>={MIN_DOWNLOAD_SPEED} "
            f"dph<={max_price}"
        )
    if tier_config["min_vram"] >= 40:
        query += f" gpu_ram>={vram_mb}"

    code, stdout, stderr = run_vastai_cmd(
        ["search", "offers", query, "--order", "dph", "--limit", "1", "--raw"],
        config,
    )

    if vastai_failed(code, stdout, stderr):
        end_with_error("Error: Could not search for GPU offers", stdout, stderr)

    if not stdout.strip():
        console.print("[red]Error: No suitable GPU offers found[/]")
        if not relaxed:
            console.print("[yellow]Tip: Try --relaxed flag to relax filters[/]")
        console.print(f"Try: bruno-vast gpus {tier}")
        return

    try:
        offers = json.loads(stdout)
        if not offers:
            console.print("[red]No offers available[/]")
            return
        offer = offers[0]
        offer_id = offer["id"]
        price = round(offer.get("dph_total", 0), 3)
        gpu_name = offer.get("gpu_name", "Unknown")
        offer_gpus = offer.get("num_gpus", 1)
        offer_vram = round(offer.get("gpu_ram", 0) / 1024, 0)
        console.print(
            f"  Found: [green]{offer_gpus}x {escape_no_tag(gpu_name)} ({offer_vram}GB each)[/] "
            f"at [cyan]${price}/hr[/]"
        )
    except json.JSONDecodeError:
        console.print("[red]Error parsing offer response[/]")
        return

    # Create instance
    console.print("\n[yellow]Creating instance...[/]")
    code, stdout, stderr = run_vastai_cmd(
        [
            "create",
            "instance",
            str(offer_id),
            "--image",
            DEFAULT_IMAGE,
            "--disk",
            str(disk_gb),
            "--ssh",
            "--raw",
        ],
        config,
    )

    # Parse instance ID
    instance_id = None
    try:
        result = json.loads(stdout)
        instance_id = result.get("new_contract")
    except json.JSONDecodeError:
        match = re.search(r"new_contract\D+(\d+)", stdout)
        if match:
            instance_id = match.group(1)

    if not instance_id:
        end_with_error(
            "Error: Could not get instance ID",
            stdout,
            stderr,
            hint="Check whether an instance was created: bruno-vast list",
        )

    console.print(f"  Instance ID: [green]{instance_id}[/]")

    # Wait for instance to be ready
    console.print("\n[yellow]Waiting for instance to start...[/]")
    for attempt in range(30):
        time.sleep(5)
        console.print(f"  Checking status (attempt {attempt + 1}/30)...", end="\r")

        ssh_info = get_ssh_info(instance_id, config)
        if ssh_info:
            host, port = ssh_info
            console.print()
            console.print()
            console.print(
                Panel.fit(
                    f"[bold green]Instance Ready![/]\n\n"
                    f"Instance ID: [cyan]{instance_id}[/]\n"
                    f"SSH Host: [cyan]{escape(host)}[/]\n"
                    f"SSH Port: [cyan]{port}[/]\n\n"
                    f"Next steps:\n"
                    f"  bruno-vast setup    # Install bruno\n"
                    f"  bruno-vast run MODEL  # Abliterate\n"
                    f"  bruno-vast stop     # Stop when done",
                    title="Success",
                    border_style="green",
                )
            )
            return

    console.print("\n[yellow]Instance created but SSH not ready yet.[/]")
    console.print(f"Instance ID: {instance_id}")
    console.print("Check status: bruno-vast list")


@cli.command("list")
@click.pass_context
def list_instances(ctx):
    """List your Vast.ai instances."""
    config = ctx.obj["config"]
    code, stdout, stderr = run_vastai_cmd(["show", "instances"], config)
    if vastai_failed(code, stdout, stderr):
        end_with_error("Error: Could not get the list of instances", stdout, stderr)
    console.print(stdout, markup=False)


@cli.command("setup")
@click.argument("instance_id", required=False)
@click.pass_context
def setup_instance(ctx, instance_id: Optional[str]):
    """Install bruno on a Vast.ai instance."""
    config = ctx.obj["config"]

    if not instance_id:
        inst = get_running_instance(config)
        if not inst:
            console.print("[red]Error: No running instance found[/]")
            return
        instance_id = str(inst["id"])

    # Validate instance_id
    try:
        instance_id_int = int(instance_id)
        validate_instance_id(instance_id_int)
        instance_id = str(instance_id_int)  # Use validated value
    except ValueError:
        console.print(
            f"[red]Invalid instance ID: must be a number, got '{escape_no_tag(instance_id)}'[/]"
        )
        return
    except ConfigurationError as e:
        console.print(f"[red]Validation Error: {escape(str(e))}[/]")
        return

    console.print(
        Panel.fit(
            f"Setting up Bruno on Vast.ai\n\nInstance ID: [cyan]{instance_id}[/]",
            title="Setup",
        )
    )

    conn = get_connection(instance_id, config)
    if not conn:
        return

    with console.status("[bold green]Connecting...") as status:
        try:
            conn.open()
        except TimeoutError as e:
            console.print("[red]SSH Connection Timeout[/]")
            console.print("[yellow]Solutions:[/]")
            console.print("  1. Check instance is running (bruno-vast list)")
            console.print("  2. Verify instance SSH port is accessible")
            console.print("  3. Check network connection")
            raise SSHError(f"SSH connection timeout to instance {instance_id}") from e
        except PermissionError as e:
            console.print("[red]SSH Authentication Failed[/]")
            console.print("[yellow]Check SSH key permissions and configuration[/]")
            raise SSHError(
                f"SSH authentication failed to instance {instance_id}"
            ) from e
        except ConnectionRefusedError as e:
            console.print("[red]Connection Refused[/]")
            console.print("[yellow]Instance may not be ready yet - wait and retry[/]")
            raise SSHError(f"Connection refused to instance {instance_id}") from e
        except EOFError as e:
            console.print("[red]SSH Connection Closed Unexpectedly[/]")
            console.print("[yellow]Instance may have stopped or network issue[/]")
            raise SSHError(f"SSH connection closed to instance {instance_id}") from e
        except KeyboardInterrupt:
            raise
        except Exception as e:
            # Safety net for unexpected SSH errors
            console.print(f"[red]SSH connection failed: {escape(str(e))}[/]")
            console.print("[yellow]Check instance status and network[/]")
            raise SSHError(
                f"SSH connection failed to instance {instance_id}: {e}"
            ) from e

        status.update("[bold green]Installing git...")
        run_ssh_command(
            conn,
            "apt-get update -qq && apt-get install -y -qq git > /dev/null 2>&1",
            timeout=300,  # Package installation can be slow
            critical=True,  # Must succeed
        )
        console.print("  [green]✓[/] git installed")

        status.update("[bold green]Configuring workspace...")
        run_ssh_command(
            conn,
            "mkdir -p /workspace/.cache/huggingface /workspace/models",
            critical=True,  # Must succeed
        )
        run_ssh_command(conn, "export HF_HOME=/workspace/.cache/huggingface")
        run_ssh_command(
            conn,
            "grep -q 'HF_HOME' ~/.bashrc || echo 'export HF_HOME=/workspace/.cache/huggingface' >> ~/.bashrc",
        )
        console.print("  [green]✓[/] workspace configured")

        status.update("[bold green]Installing bruno...")
        run_ssh_command(
            conn,
            "pip install --quiet git+https://github.com/quanticsoul4772/abliteration-workflow.git",
            timeout=300,  # Git clone + pip install can be slow
            critical=True,  # Must succeed
        )
        console.print("  [green]✓[/] bruno installed (from abliteration-workflow)")

        status.update("[bold green]Checking GPU...")
        gpu_info = run_ssh_command(
            conn,
            "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader",
            timeout=30,  # Quick command
        )
        console.print(f"  [green]✓[/] GPU: {escape_no_tag(gpu_info.strip())}")

        conn.close()

    console.print()
    console.print("[bold green]Setup complete![/]")
    console.print("\nNext: bruno-vast run MODEL")


@cli.command("run")
@click.argument("model")
@click.argument("instance_id", required=False)
@click.pass_context
def run_abliteration(ctx, model: str, instance_id: Optional[str]):
    """Run bruno abliteration on a model."""
    config = ctx.obj["config"]

    # Validate model name
    try:
        model = validate_model_name(model)
    except ConfigurationError as e:
        console.print(f"[red]Validation Error: {escape(str(e))}[/]")
        return

    if not instance_id:
        inst = get_running_instance(config)
        if not inst:
            console.print("[red]Error: No running instance found[/]")
            return
        instance_id = str(inst["id"])

    # Validate instance_id
    try:
        instance_id_int = int(instance_id)
        validate_instance_id(instance_id_int)
        instance_id = str(instance_id_int)
    except ValueError:
        console.print(
            f"[red]Invalid instance ID: must be a number, got '{escape_no_tag(instance_id)}'[/]"
        )
        return
    except ConfigurationError as e:
        console.print(f"[red]Validation Error: {escape(str(e))}[/]")
        return

    model_name = model.replace("/", "-")
    output_path = f"{MODELS_DIR}/{model_name}-bruno"

    console.print(
        Panel.fit(
            f"Running Bruno Abliteration\n\n"
            f"Model: [cyan]{escape(model)}[/]\n"
            f"Output: [cyan]{escape(output_path)}[/]\n"
            f"Instance: [cyan]{instance_id}[/]",
            title="Abliteration",
        )
    )

    conn = get_connection(instance_id, config)
    if not conn:
        return

    try:
        conn.open()
        console.print("\n[yellow]Starting abliteration (this will take a while)...[/]")
        console.print(
            "[dim]Run 'bruno-vast watch' in another terminal to monitor progress[/]"
        )
        console.print()

        # Run bruno with live output
        cmd = (
            f"export HF_HOME=/workspace/.cache/huggingface && "
            f"cd /workspace && "
            f"bruno {shlex.quote(model)} --auto-select true "
            f"--auto-select-path {shlex.quote(output_path)}"
        )
        # Stream the output
        conn.run(cmd, hide=False, warn=True)
        conn.close()

    except Exception as e:
        console.print(f"[red]Error: {escape(str(e))}[/]")


@cli.command("exec")
@click.argument("command")
@click.argument("instance_id", required=False)
@click.pass_context
def exec_command(ctx, command: str, instance_id: Optional[str]):
    """Execute a command on a Vast.ai instance."""
    config = ctx.obj["config"]

    # Validate command (basic safety check - don't allow dangerous operations)
    if not command or not isinstance(command, str):
        console.print("[red]Command must be a non-empty string[/]")
        return
    if len(command) > 10000:
        console.print("[red]Command too long (max 10000 chars)[/]")
        return

    if not instance_id:
        inst = get_running_instance(config)
        if not inst:
            console.print("[red]Error: No running instance found[/]")
            return
        instance_id = str(inst["id"])

    # Validate instance_id
    try:
        instance_id_int = int(instance_id)
        validate_instance_id(instance_id_int)
        instance_id = str(instance_id_int)
    except ValueError:
        console.print(
            f"[red]Invalid instance ID: must be a number, got '{escape_no_tag(instance_id)}'[/]"
        )
        return
    except ConfigurationError as e:
        console.print(f"[red]Validation Error: {escape(str(e))}[/]")
        return

    conn = get_connection(instance_id, config)
    if not conn:
        return

    try:
        conn.open()
        conn.run(command, hide=False, warn=True)
        conn.close()
    except Exception as e:
        console.print(f"[red]Error: {escape(str(e))}[/]")


@cli.command("status")
@click.argument("instance_id", required=False)
@click.pass_context
def show_status(ctx, instance_id: Optional[str]):
    """Show GPU status on a Vast.ai instance."""
    config = ctx.obj["config"]

    if not instance_id:
        inst = get_running_instance(config)
        if not inst:
            console.print("[red]Error: No running instance found[/]")
            return
        instance_id = str(inst["id"])

    # Validate instance_id
    try:
        instance_id = validate_and_convert_instance_id(instance_id)
    except ValueError:
        console.print(
            f"[red]Invalid instance ID: must be a number, got '{escape_no_tag(instance_id)}'[/]"
        )
        return
    except ConfigurationError as e:
        console.print(f"[red]Validation Error: {escape(str(e))}[/]")
        return

    conn = get_connection(instance_id, config)
    if not conn:
        return

    try:
        conn.open()
        output = run_ssh_command(
            conn,
            "nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader,nounits",
        )

        table = Table(title="GPU Status")
        table.add_column("GPU", style="cyan")
        table.add_column("Utilization", justify="right")
        table.add_column("Memory", justify="right")
        table.add_column("Temp", justify="right")

        for i, line in enumerate(output.strip().split("\n")):
            if line.strip():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 5:
                    try:
                        name, util, mem_used, mem_total, temp = parts[:5]
                        mem_used_gb = round(int(mem_used) / 1024, 1)
                        mem_total_gb = round(int(mem_total) / 1024, 1)
                        table.add_row(
                            f"{i}: {escape_no_tag(name)}",
                            f"{escape_no_tag(util)}%",
                            f"{mem_used_gb}/{mem_total_gb} GB",
                            f"{escape_no_tag(temp)}°C",
                        )
                    except ValueError:
                        pass

        console.print(table)
        conn.close()
    except Exception as e:
        console.print(f"[red]Error: {escape(str(e))}[/]")


@cli.command("progress")
@click.argument("instance_id", required=False)
@click.pass_context
def show_progress(ctx, instance_id: Optional[str]):
    """Check bruno progress on a Vast.ai instance."""
    config = ctx.obj["config"]

    if not instance_id:
        inst = get_running_instance(config)
        if not inst:
            console.print("[red]Error: No running instance found[/]")
            return
        instance_id = str(inst["id"])

    # Validate instance_id
    try:
        instance_id = validate_and_convert_instance_id(instance_id)
    except ValueError:
        console.print(
            f"[red]Invalid instance ID: must be a number, got '{escape_no_tag(instance_id)}'[/]"
        )
        return
    except ConfigurationError as e:
        console.print(f"[red]Validation Error: {escape(str(e))}[/]")
        return

    conn = get_connection(instance_id, config)
    if not conn:
        return

    try:
        conn.open()

        # Process status
        console.print("\n[bold]Process Status[/]")
        proc = run_ssh_command(conn, "ps aux | grep '[b]runo' | head -1")
        if proc.strip():
            console.print("  [green]● Running[/]")
            # Extract model name if possible
            if "--model" in proc or "/" in proc:
                console.print(f"  {escape_no_tag(proc.strip()[:100])}...")
        else:
            console.print("  [yellow]○ Not running[/]")

        # GPU status
        console.print("\n[bold]GPU Status[/]")
        gpu_info = run_ssh_command(
            conn,
            "nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits",
        )
        for i, line in enumerate(gpu_info.strip().split("\n")):
            if line.strip():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 4:
                    try:
                        name, util, mem_used, mem_total = parts[:4]
                        mem_used_gb = round(int(mem_used) / 1024, 1)
                        mem_total_gb = round(int(mem_total) / 1024, 1)
                        console.print(
                            f"  GPU {i}: {escape_no_tag(name)} - {escape_no_tag(util)}% util, {mem_used_gb}/{mem_total_gb} GB"
                        )
                    except ValueError:
                        pass

        # Models
        console.print("\n[bold]Output Models[/]")
        models = run_ssh_command(conn, f"ls -1 {MODELS_DIR}/ 2>/dev/null")
        if models.strip():
            for model in models.strip().split("\n"):
                if model.strip():
                    console.print(f"  [green]✓[/] {escape_no_tag(model.strip())}")
        else:
            console.print("  [dim](No models saved yet)[/]")

        conn.close()
    except Exception as e:
        console.print(f"[red]Error: {escape(str(e))}[/]")


@cli.command("watch")
@click.argument("instance_id", required=False)
@click.option("--interval", "-i", default=10, help="Refresh interval in seconds")
@click.pass_context
def watch_dashboard(ctx, instance_id: Optional[str], interval: int):
    """Live dashboard for monitoring abliteration progress."""
    config = ctx.obj["config"]

    # Validate interval
    if not isinstance(interval, int) or interval < 1 or interval > 300:
        console.print("[red]Invalid interval: must be 1-300 seconds[/]")
        return

    if not instance_id:
        inst = get_running_instance(config)
        if not inst:
            console.print("[red]Error: No running instance found[/]")
            return
        instance_id = str(inst["id"])

    # Validate instance_id
    try:
        instance_id = validate_and_convert_instance_id(instance_id)
    except ValueError:
        console.print(
            f"[red]Invalid instance ID: must be a number, got '{escape_no_tag(instance_id)}'[/]"
        )
        return
    except ConfigurationError as e:
        console.print(f"[red]Validation Error: {escape(str(e))}[/]")
        return

    conn = get_connection(instance_id, config)
    if not conn:
        return

    try:
        conn.open()
    except Exception as e:
        console.print(f"[red]SSH connection failed: {escape(str(e))}[/]")
        return

    start_time = time.time()

    def make_dashboard() -> Panel:
        """Generate the dashboard layout."""
        elapsed = time.time() - start_time
        elapsed_str = time.strftime("%H:%M:%S", time.gmtime(elapsed))
        current_time = time.strftime("%H:%M:%S")

        # Collect data (with error handling for connection drops)
        try:
            proc = run_ssh_command(conn, "ps aux | grep '[b]runo' | head -1")
            gpu_info = run_ssh_command(
                conn,
                "nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw --format=csv,noheader,nounits",
            )
            models = run_ssh_command(conn, f"ls -1 {MODELS_DIR}/ 2>/dev/null | head -5")
            disk = run_ssh_command(
                conn,
                'df -h /workspace 2>/dev/null | tail -1 | awk \'{print $3"/"$2" ("$5" used)"}\'',
            )
        except (OSError, TimeoutError, EOFError):
            # Connection errors: socket issues, timeouts, connection closed
            proc = ""
            gpu_info = ""
            models = ""
            disk = "(connection error)"

        # Build layout
        layout = Layout()
        layout.split_column(
            Layout(name="header", size=3),
            Layout(name="body"),
            Layout(name="footer", size=3),
        )
        layout["body"].split_row(
            Layout(name="left"),
            Layout(name="right"),
        )

        # Header
        header_text = Text()
        header_text.append("BRUNO ABLITERATION DASHBOARD", style="bold cyan")
        header_text.append(
            f"  │  Instance: {instance_id}  │  Time: {current_time}  │  Watch: {elapsed_str}"
        )
        layout["header"].update(Panel(header_text, style="cyan"))

        # Process panel
        process_table = Table(show_header=False, box=None, padding=(0, 1))
        process_table.add_column("Key", style="bold")
        process_table.add_column("Value")

        if proc.strip():
            process_table.add_row("Status", "[green]● RUNNING[/]")

            # Extract model name from command line (e.g., "bruno Qwen/Qwen2.5-72B-Instruct")
            # Look for pattern after "bruno" that looks like a HuggingFace model
            model_match = re.search(
                r"bruno\s+(?:--model\s+)?([A-Za-z0-9_-]+/[A-Za-z0-9._-]+)", proc
            )
            if model_match:
                process_table.add_row("Model", f"[cyan]{model_match.group(1)}[/]")

            # Extract runtime from ps output (format: HH:MM or M:SS in TIME column)
            # ps aux format: USER PID %CPU %MEM VSZ RSS TTY STAT START TIME COMMAND
            time_match = re.search(
                r"\s+(\d+:\d+)\s+(?:/opt/conda/bin/)?(?:python\s+)?(?:/opt/conda/bin/)?bruno",
                proc,
            )
            if time_match:
                process_table.add_row("Runtime", f"[yellow]{time_match.group(1)}[/]")

            # Extract CPU usage
            cpu_match = re.search(r"^\S+\s+\d+\s+([\d.]+)\s+", proc)
            if cpu_match:
                process_table.add_row("CPU", f"{cpu_match.group(1)}%")
        else:
            process_table.add_row("Status", "[yellow]○ NOT RUNNING[/]")
            process_table.add_row("", "[dim]Abliteration complete or not started[/]")

        layout["left"].split_column(
            Layout(
                Panel(process_table, title="Process", border_style="white"),
                name="process",
            ),
            Layout(name="models"),
        )

        # Models panel
        models_content = ""
        if models.strip():
            for m in models.strip().split("\n"):
                if m.strip():
                    models_content += f"[green]✓[/] {escape_no_tag(m.strip())}\n"
        else:
            models_content = "[dim](No models saved yet)[/]"
        layout["models"].update(
            Panel(models_content.strip(), title="Output Models", border_style="white")
        )

        # GPU panel
        gpu_table = Table(show_header=True, box=None)
        gpu_table.add_column("GPU", style="cyan")
        gpu_table.add_column("Util", justify="right")
        gpu_table.add_column("VRAM", justify="right")
        gpu_table.add_column("Temp", justify="right")
        gpu_table.add_column("Power", justify="right")

        for i, line in enumerate(gpu_info.strip().split("\n")):
            if line.strip():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 6:
                    name, util, mem_used, mem_total, temp, power = parts[:6]
                    try:
                        mem_used_gb = round(int(mem_used) / 1024, 1)
                        mem_total_gb = round(int(mem_total) / 1024, 1)
                        mem_pct = round((int(mem_used) / int(mem_total)) * 100)

                        # Color code utilization
                        util_int = int(util)
                        util_style = (
                            "green"
                            if util_int > 80
                            else "yellow"
                            if util_int > 30
                            else "dim"
                        )

                        gpu_table.add_row(
                            f"{i}: {escape_no_tag(name[:25])}",
                            f"[{util_style}]{util}%[/]",
                            f"{mem_used_gb}/{mem_total_gb}GB ({mem_pct}%)",
                            f"{escape_no_tag(temp)}°C",
                            f"{escape_no_tag(power)}W",
                        )
                    except ValueError:
                        pass

        layout["right"].update(Panel(gpu_table, title="GPUs", border_style="white"))

        # Footer
        footer_text = Text()
        footer_text.append(f"Disk: {disk.strip()}  │  ", style="dim")
        footer_text.append(
            f"Refresh: {interval}s  │  Press Ctrl+C to exit", style="dim"
        )
        layout["footer"].update(Panel(footer_text, style="dim"))

        return Panel(layout, title="[bold]Bruno[/]", border_style="cyan")

    console.print("[dim]Starting live dashboard (Ctrl+C to exit)...[/]")

    try:
        with Live(
            make_dashboard(), console=console, refresh_per_second=0.5, screen=True
        ) as live:
            while True:
                time.sleep(interval)
                live.update(make_dashboard())
    except KeyboardInterrupt:
        pass
    finally:
        conn.close()
        console.print("\n[dim]Dashboard closed.[/]")


@cli.command("models")
@click.argument("instance_id", required=False)
@click.pass_context
def list_models(ctx, instance_id: Optional[str]):
    """List abliterated models on a Vast.ai instance."""
    config = ctx.obj["config"]

    if not instance_id:
        inst = get_running_instance(config)
        if not inst:
            console.print("[red]Error: No running instance found[/]")
            return
        instance_id = str(inst["id"])

    # Validate instance_id
    try:
        instance_id = validate_and_convert_instance_id(instance_id)
    except ValueError:
        console.print(
            f"[red]Invalid instance ID: must be a number, got '{escape_no_tag(instance_id)}'[/]"
        )
        return
    except ConfigurationError as e:
        console.print(f"[red]Validation Error: {escape(str(e))}[/]")
        return

    conn = get_connection(instance_id, config)
    if not conn:
        return

    try:
        conn.open()
        console.print(f"\n[bold]Models in {MODELS_DIR}:[/]\n")

        models = run_ssh_command(
            conn, f"ls -lh {MODELS_DIR}/ 2>/dev/null | grep -v '^total'"
        )
        if models.strip():
            console.print(models, markup=False)
        else:
            console.print("[dim](No models found)[/]")

        console.print()
        sizes = run_ssh_command(conn, f"du -sh {MODELS_DIR}/*/ 2>/dev/null")
        if sizes.strip():
            console.print("[bold]Model sizes:[/]")
            console.print(sizes, markup=False)

        conn.close()
    except Exception as e:
        console.print(f"[red]Error: {escape(str(e))}[/]")

    console.print("\nDownload a model: bruno-vast download MODEL_NAME")


@cli.command("download")
@click.argument("model_name", required=False)
@click.argument("instance_id", required=False)
@click.option(
    "--local-dir", "-d", default="./models", help="Local directory to save model"
)
@click.pass_context
def download_model(
    ctx, model_name: Optional[str], instance_id: Optional[str], local_dir: str
):
    """Download an abliterated model from Vast.ai."""
    config = ctx.obj["config"]

    # Validate local_dir path
    try:
        local_path = validate_path(local_dir, must_exist=False, must_be_dir=False)
    except ConfigurationError as e:
        console.print(f"[red]Invalid local directory: {escape(str(e))}[/]")
        return

    # Validate model_name if provided
    if model_name:
        try:
            model_name = validate_model_name(model_name)
        except ConfigurationError as e:
            console.print(f"[red]Validation Error: {escape(str(e))}[/]")
            return

    if not instance_id:
        inst = get_running_instance(config)
        if not inst:
            console.print("[red]Error: No running instance found[/]")
            return
        instance_id = str(inst["id"])

    # Validate instance_id
    try:
        instance_id = validate_and_convert_instance_id(instance_id)
    except ValueError:
        console.print(
            f"[red]Invalid instance ID: must be a number, got '{escape_no_tag(instance_id)}'[/]"
        )
        return
    except ConfigurationError as e:
        console.print(f"[red]Validation Error: {escape(str(e))}[/]")
        return

    conn = get_connection(instance_id, config)
    if not conn:
        return

    try:
        conn.open()

        # If no model specified, list available and let user choose
        if not model_name:
            console.print("[yellow]Scanning for available models...[/]")
            models_output = run_ssh_command(
                conn, f"ls -1 {MODELS_DIR}/ 2>/dev/null | grep -E '.*-bruno$'"
            )
            models = [m.strip() for m in models_output.strip().split("\n") if m.strip()]

            if not models:
                console.print("[red]No abliterated models found[/]")
                console.print("Run abliteration first: bruno-vast run MODEL")
                return

            if len(models) == 1:
                model_name = models[0]
                console.print(f"Found model: [green]{escape(model_name)}[/]")
            else:
                console.print("\nAvailable models:")
                for i, m in enumerate(models, 1):
                    console.print(f"  [{i}] {escape_no_tag(m)}")
                choice = console.input("\nSelect model number: ")
                try:
                    model_name = models[int(choice) - 1]
                except (ValueError, IndexError):
                    model_name = models[-1]  # Default to most recent

        remote_path = f"{MODELS_DIR}/{model_name}"
        local_path = Path(local_dir) / model_name

        # Get model size
        size = run_ssh_command(
            conn, f"du -sh {shlex.quote(remote_path)} 2>/dev/null | cut -f1"
        )
        console.print(f"\nModel: [cyan]{escape(model_name)}[/]")
        console.print(f"Size: [cyan]{escape(size.strip())}[/]")
        console.print(f"Remote: [dim]{escape(remote_path)}[/]")
        console.print(f"Local: [dim]{escape(str(local_path))}[/]")

        console.print(
            "\n[yellow]Note: Large models (70B+) can take 30-60+ minutes to download.[/]"
        )
        if not console.input("\nStart download? \\[y/N]: ").lower().startswith("y"):
            console.print("Cancelled.")
            return

        conn.close()

        # Get SSH info for scp
        console.print("\n[dim]Getting SSH connection info...[/]")
        ssh_info = get_ssh_info(instance_id, config, verbose=True)
        if not ssh_info:
            console.print("[red]Could not get SSH info for download[/]")
            console.print("\n[yellow]Troubleshooting:[/]")
            console.print("  1. Check VAST_API_KEY is set in .env file")
            console.print("  2. Run: bruno-vast list (to verify API works)")
            console.print(
                "  3. Try the download command again after verifying connection"
            )
            return

        host, port = ssh_info
        console.print(f"[dim]SSH target: root@{escape_no_tag(host)}:{port}[/]")

        # Create local directory
        local_path.parent.mkdir(parents=True, exist_ok=True)

        console.print("\n[bold green]Starting download...[/]")
        start_time = time.time()

        # Use scp for download with progress
        scp_cmd = [
            "scp",
            "-r",
            "-o",
            "StrictHostKeyChecking=no",
            "-P",
            str(port),
            f"root@{host}:{remote_path}",
            str(local_path),
        ]

        result = subprocess.run(scp_cmd)

        duration = time.time() - start_time
        duration_str = time.strftime("%H:%M:%S", time.gmtime(duration))

        if result.returncode == 0:
            console.print(
                Panel.fit(
                    f"[bold green]Model Downloaded Successfully![/]\n\n"
                    f"Model: [cyan]{escape(model_name)}[/]\n"
                    f"Location: [cyan]{escape(str(local_path))}[/]\n"
                    f"Duration: [cyan]{duration_str}[/]\n\n"
                    f"Don't forget to stop the instance:\n"
                    f"  bruno-vast stop",
                    title="Success",
                    border_style="green",
                )
            )
        else:
            console.print(f"[red]Download failed (exit code: {result.returncode})[/]")

    except Exception as e:
        console.print(f"[red]Error: {escape(str(e))}[/]")


@cli.command("stop")
@click.argument("instance_id", required=False)
@click.pass_context
def stop_instance(ctx, instance_id: Optional[str]):
    """Stop a Vast.ai instance."""
    config = ctx.obj["config"]

    if not instance_id:
        inst = get_running_instance(config)
        if not inst:
            console.print("[red]Error: No running instance found[/]")
            return
        instance_id = str(inst["id"])

    # Validate instance_id
    try:
        instance_id = validate_and_convert_instance_id(instance_id)
    except ValueError:
        console.print(
            f"[red]Invalid instance ID: must be a number, got '{escape_no_tag(instance_id)}'[/]"
        )
        return
    except ConfigurationError as e:
        console.print(f"[red]Validation Error: {escape(str(e))}[/]")
        return

    console.print(f"Stopping instance [cyan]{instance_id}[/]...")
    change_instance("stop", instance_id, config)

    console.print(
        Panel.fit(
            f"[bold green]Instance Stopped - GPU Billing Paused[/]\n\n"
            f"The disk is billed until the instance is deleted.\n"
            f"Restart with: bruno-vast start {instance_id}\n"
            f"Delete with: bruno-vast terminate {instance_id}",
            title="Stopped",
            border_style="green",
        )
    )


@cli.command("start")
@click.argument("instance_id", required=False)
@click.pass_context
def start_instance(ctx, instance_id: Optional[str]):
    """Start a stopped Vast.ai instance."""
    config = ctx.obj["config"]

    if not instance_id:
        instances = get_instances(config)
        for inst in instances:
            if inst.get("actual_status") != "running":
                instance_id = str(inst["id"])
                break
        if not instance_id:
            console.print("[red]Error: No stopped instance found[/]")
            return

    # Validate instance_id
    try:
        instance_id = validate_and_convert_instance_id(instance_id)
    except ValueError:
        console.print(
            f"[red]Invalid instance ID: must be a number, got '{escape_no_tag(instance_id)}'[/]"
        )
        return
    except ConfigurationError as e:
        console.print(f"[red]Validation Error: {escape(str(e))}[/]")
        return

    console.print(f"Starting instance [cyan]{instance_id}[/]...")
    console.print(change_instance("start", instance_id, config), markup=False)
    console.print("\n[green]Instance starting![/]")
    console.print("Wait ~30 seconds, then run: bruno-vast list")


@cli.command("terminate")
@click.argument("instance_id")
@click.pass_context
def terminate_instance(ctx, instance_id: str):
    """Permanently destroy a Vast.ai instance."""
    config = ctx.obj["config"]

    # Validate instance_id BEFORE asking for confirmation
    try:
        instance_id = validate_and_convert_instance_id(instance_id)
    except ValueError:
        console.print(
            f"[red]Invalid instance ID: must be a number, got '{escape_no_tag(instance_id)}'[/]"
        )
        return
    except ConfigurationError as e:
        console.print(f"[red]Validation Error: {escape(str(e))}[/]")
        return

    if (
        not console.input(
            f"Are you sure you want to [red]DESTROY[/] instance {instance_id}? \\[y/N]: "
        )
        .lower()
        .startswith("y")
    ):
        console.print("Cancelled.")
        return

    console.print(f"Destroying instance [red]{instance_id}[/]...")
    change_instance("destroy", instance_id, config)
    console.print("[green]Instance destroyed.[/]")


@cli.command("connect")
@click.argument("instance_id", required=False)
@click.pass_context
def connect_ssh(ctx, instance_id: Optional[str]):
    """SSH to a Vast.ai instance (interactive)."""
    config = ctx.obj["config"]

    if not instance_id:
        inst = get_running_instance(config)
        if not inst:
            console.print("[red]Error: No running instance found[/]")
            return
        instance_id = str(inst["id"])

    # Validate instance_id
    try:
        instance_id = validate_and_convert_instance_id(instance_id)
    except ValueError:
        console.print(
            f"[red]Invalid instance ID: must be a number, got '{escape_no_tag(instance_id)}'[/]"
        )
        return
    except ConfigurationError as e:
        console.print(f"[red]Validation Error: {escape(str(e))}[/]")
        return

    ssh_info = get_ssh_info(instance_id, config)
    if not ssh_info:
        console.print("[red]Could not get SSH info[/]")
        return

    host, port = ssh_info
    console.print(f"Connecting to [cyan]{escape_no_tag(host)}:{port}[/]...")

    # Launch interactive SSH
    os.execvp(
        "ssh",
        ["ssh", "-p", str(port), f"root@{host}", "-o", "StrictHostKeyChecking=no"],
    )


@cli.command("visualize")
@click.argument("study_name", required=False, default="bruno_study")
@click.option(
    "--storage",
    "-s",
    default="sqlite:///bruno_study.db",
    help="Optuna storage URL",
)
@click.option(
    "--output",
    "-o",
    default="./plots",
    help="Output directory for HTML plots",
)
@click.option(
    "--open",
    "open_browser",
    is_flag=True,
    help="Open plots in browser after generation",
)
@click.option(
    "--remote",
    is_flag=True,
    help="Download study database from remote instance first",
)
@click.argument("instance_id", required=False)
@click.pass_context
def visualize_study(
    ctx,
    study_name: str,
    storage: str,
    output: str,
    open_browser: bool,
    remote: bool,
    instance_id: Optional[str],
):
    """Generate visualization plots from an Optuna study.

    Creates interactive HTML plots showing optimization progress:
    - optimization_history.html - Trial progress over time
    - pareto_front.html - KL vs Refusals trade-off
    - param_importances.html - Which parameters matter most
    - parallel_coordinate.html - Parameter interactions
    - timeline.html - Trial duration over time

    Examples:
        bruno-vast visualize                          # Use local defaults
        bruno-vast visualize qwen32b-v2               # Specific study
        bruno-vast visualize --remote                 # Download from instance first
        bruno-vast visualize --open                   # Open in browser after
    """
    try:
        import optuna
        from optuna.visualization import (
            plot_contour,
            plot_optimization_history,
            plot_parallel_coordinate,
            plot_param_importances,
            plot_pareto_front,
            plot_slice,
            plot_timeline,
        )
    except ImportError:
        console.print("[red]Error: optuna visualization requires plotly.[/]")
        console.print("Install with: pip install 'optuna\\[plotly]'")
        return

    config = ctx.obj["config"]
    output_path = Path(output)

    # Download from remote if requested
    if remote:
        if not instance_id:
            inst = get_running_instance(config)
            if not inst:
                console.print("[red]Error: No running instance found[/]")
                return
            instance_id = str(inst["id"])

        console.print(
            f"[yellow]Downloading study database from instance {escape_no_tag(instance_id)}...[/]"
        )

        ssh_info = get_ssh_info(instance_id, config)
        if not ssh_info:
            console.print("[red]Could not get SSH info[/]")
            return

        host, port = ssh_info
        local_db = Path("bruno_study_remote.db")

        # Download the database file
        scp_cmd = [
            "scp",
            "-o",
            "StrictHostKeyChecking=no",
            "-P",
            str(port),
            f"root@{host}:/workspace/bruno_study.db",
            str(local_db),
        ]
        result = subprocess.run(scp_cmd, capture_output=True)
        if result.returncode != 0:
            console.print("[red]Failed to download study database[/]")
            console.print(result.stderr.decode(), markup=False)
            return

        console.print(f"[green]Downloaded to {local_db}[/]")
        storage = f"sqlite:///{local_db}"

    # Load the study
    console.print(
        f"\nLoading study '[cyan]{escape(study_name)}[/]' from {escape_no_tag(hide_password(storage))}..."
    )

    try:
        study = optuna.load_study(
            study_name=study_name,
            storage=storage,
        )
    except KeyError:
        console.print(f"[red]Error: Study '{escape_no_tag(study_name)}' not found[/]")
        console.print("\n[yellow]Available studies:[/]")
        try:
            summaries = optuna.study.get_all_study_summaries(storage)
            for s in summaries:
                console.print(
                    f"  - {escape_no_tag(s.study_name)} ({s.n_trials} trials)"
                )
        except Exception:
            pass
        return
    except Exception as e:
        console.print(f"[red]Error loading study: {escape(str(e))}[/]")
        return

    # Get completed trials
    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    console.print(f"Found [green]{len(completed)}[/] completed trials")

    if len(completed) < 2:
        console.print("[yellow]Need at least 2 completed trials for visualization[/]")
        return

    # Check if multi-objective
    is_multi_objective = len(study.directions) > 1
    if is_multi_objective:
        console.print(
            f"[cyan]Multi-objective study[/] ({len(study.directions)} objectives)"
        )
        console.print("  Objective 0: KL Divergence (minimize)")
        console.print("  Objective 1: Refusals (minimize)")

        # Target functions for each objective
        def target_kl(t):
            return t.values[0] if t.values else float("inf")

        def target_refusals(t):
            return t.values[1] if t.values and len(t.values) > 1 else float("inf")

        objectives = [
            ("kl", "KL Divergence", target_kl),
            ("refusals", "Refusals", target_refusals),
        ]
    else:
        objectives = [("value", "Objective", None)]

    # Create output directory
    output_path.mkdir(parents=True, exist_ok=True)
    console.print(f"\nSaving plots to [cyan]{escape_no_tag(output_path)}/[/]")

    # Generate plots
    plots_generated = []

    with console.status("[bold green]Generating plots...") as status:
        # 1. Optimization History (one per objective for multi-objective)
        for suffix, name, target in objectives:
            filename = (
                f"optimization_history_{suffix}.html"
                if is_multi_objective
                else "optimization_history.html"
            )
            status.update(f"[bold green]Generating {filename}...")
            try:
                if target:
                    fig = plot_optimization_history(
                        study, target=target, target_name=name
                    )
                else:
                    fig = plot_optimization_history(study)
                fig.write_html(output_path / filename)
                plots_generated.append(filename)
                console.print(f"  [green]✓[/] {filename}")
            except Exception as e:
                console.print(f"  [yellow]⚠[/] {filename}: {escape_no_tag(e)}")

        # 2. Pareto Front (for multi-objective only)
        if is_multi_objective:
            status.update("[bold green]Generating Pareto front...")
            try:
                fig = plot_pareto_front(
                    study,
                    target_names=["KL Divergence", "Refusals"],
                )
                fig.write_html(output_path / "pareto_front.html")
                plots_generated.append("pareto_front.html")
                console.print("  [green]✓[/] pareto_front.html")
            except Exception as e:
                console.print(f"  [yellow]⚠[/] pareto_front: {escape_no_tag(e)}")

        # 3. Parameter Importances (one per objective for multi-objective)
        for suffix, name, target in objectives:
            filename = (
                f"param_importances_{suffix}.html"
                if is_multi_objective
                else "param_importances.html"
            )
            status.update(f"[bold green]Generating {filename}...")
            try:
                if target:
                    fig = plot_param_importances(study, target=target, target_name=name)
                else:
                    fig = plot_param_importances(study)
                fig.write_html(output_path / filename)
                plots_generated.append(filename)
                console.print(f"  [green]✓[/] {filename}")
            except Exception as e:
                console.print(f"  [yellow]⚠[/] {filename}: {escape_no_tag(e)}")

        # 4. Parallel Coordinate (one per objective for multi-objective)
        for suffix, name, target in objectives:
            filename = (
                f"parallel_coordinate_{suffix}.html"
                if is_multi_objective
                else "parallel_coordinate.html"
            )
            status.update(f"[bold green]Generating {filename}...")
            try:
                if target:
                    fig = plot_parallel_coordinate(
                        study, target=target, target_name=name
                    )
                else:
                    fig = plot_parallel_coordinate(study)
                fig.write_html(output_path / filename)
                plots_generated.append(filename)
                console.print(f"  [green]✓[/] {filename}")
            except Exception as e:
                console.print(f"  [yellow]⚠[/] {filename}: {escape_no_tag(e)}")

        # 5. Contour (one per objective for multi-objective)
        for suffix, name, target in objectives:
            filename = (
                f"contour_{suffix}.html" if is_multi_objective else "contour.html"
            )
            status.update(f"[bold green]Generating {filename}...")
            try:
                params = list(completed[0].params.keys()) if completed else []
                weight_params = [p for p in params if "max_weight" in p]
                if target:
                    if len(weight_params) >= 2:
                        fig = plot_contour(
                            study,
                            params=weight_params[:2],
                            target=target,
                            target_name=name,
                        )
                    else:
                        fig = plot_contour(study, target=target, target_name=name)
                else:
                    if len(weight_params) >= 2:
                        fig = plot_contour(study, params=weight_params[:2])
                    else:
                        fig = plot_contour(study)
                fig.write_html(output_path / filename)
                plots_generated.append(filename)
                console.print(f"  [green]✓[/] {filename}")
            except Exception as e:
                console.print(f"  [yellow]⚠[/] {filename}: {escape_no_tag(e)}")

        # 6. Slice (one per objective for multi-objective)
        for suffix, name, target in objectives:
            filename = f"slice_{suffix}.html" if is_multi_objective else "slice.html"
            status.update(f"[bold green]Generating {filename}...")
            try:
                if target:
                    fig = plot_slice(study, target=target, target_name=name)
                else:
                    fig = plot_slice(study)
                fig.write_html(output_path / filename)
                plots_generated.append(filename)
                console.print(f"  [green]✓[/] {filename}")
            except Exception as e:
                console.print(f"  [yellow]⚠[/] {filename}: {escape_no_tag(e)}")

        # 7. Timeline (same for all objectives)
        status.update("[bold green]Generating timeline...")
        try:
            fig = plot_timeline(study)
            fig.write_html(output_path / "timeline.html")
            plots_generated.append("timeline.html")
            console.print("  [green]✓[/] timeline.html")
        except Exception as e:
            console.print(f"  [yellow]⚠[/] timeline: {escape_no_tag(e)}")

    console.print(
        Panel.fit(
            f"[bold green]Generated {len(plots_generated)} plots![/]\n\n"
            f"Location: [cyan]{escape(str(output_path.absolute()))}[/]\n\n"
            f"Plots:\n" + "\n".join(f"  • {p}" for p in plots_generated),
            title="Visualization Complete",
            border_style="green",
        )
    )

    # Open in browser if requested
    if open_browser and plots_generated:
        import webbrowser

        # For multi-objective, open Pareto front first (most useful view)
        if is_multi_objective:
            main_plot = output_path / "pareto_front.html"
        else:
            main_plot = output_path / "optimization_history.html"
        console.print(f"\n[dim]Opening {escape_no_tag(main_plot)} in browser...[/]")
        webbrowser.open(f"file://{main_plot.absolute()}")


def main():
    """Entry point for the CLI."""
    cli()


if __name__ == "__main__":
    main()
