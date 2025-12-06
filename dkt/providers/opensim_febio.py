from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List

from dkt.config import ScenarioConfig
from dkt.models import StressFrame
from dkt.providers.base import ProviderOutput, SimulationProvider


class OpenSimFEBioProvider(SimulationProvider):
    """Runs an external OpenSim/FEBio pipeline (via CLI hook) to obtain tensors."""

    def __init__(
        self,
        *,
        runner: str | None = None,
        env: Dict[str, str] | None = None,
        timeout_s: int = 600,
        pipeline_config: str | None = None,
    ) -> None:
        default_runner = Path(__file__).resolve().parents[2] / "scripts" / "opensim_febio_stub.py"
        self.runner = runner or str(default_runner)
        self.env = env or {}
        self.timeout_s = timeout_s
        self.pipeline_config = pipeline_config

    def generate(
        self,
        config: ScenarioConfig,
        *,
        steps: int,
        duration_s: float,
        seed: int | None = None,
        patient_id: str | None = None,
    ) -> ProviderOutput:
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            cmd = self._build_command(config, steps, duration_s, seed, patient_id, tmp_path)
            env = os.environ.copy()
            env.update(self.env)
            subprocess.run(cmd, check=True, env=env, timeout=self.timeout_s)
            data = json.loads(tmp_path.read_text(encoding="utf-8"))
            frames = [StressFrame(**frame) for frame in data["frames"]]
            context = data.get("context")
            context = context if isinstance(context, dict) else {}
            context.setdefault("provider", "opensim_febio")
            return ProviderOutput(frames=frames, context=context)
        finally:
            if tmp_path.exists():
                tmp_path.unlink()

    def _build_command(
        self,
        config: ScenarioConfig,
        steps: int,
        duration_s: float,
        seed: int | None,
        patient_id: str | None,
        out_path: Path,
    ) -> List[str]:
        runner_path = Path(self.runner)
        if not runner_path.exists():
            raise FileNotFoundError(
                f"Configured OpenSim/FEBio runner '{runner_path}' does not exist. "
                "Point --opensim-runner to your integration script."
            )
        cmd: List[str]
        if runner_path.suffix == ".py":
            cmd = [sys.executable, str(runner_path)]
        else:
            cmd = [str(runner_path)]
        cmd.extend(
            [
                "--scenario",
                config.name,
                "--steps",
                str(steps),
                "--duration",
                str(duration_s),
                "--out",
                str(out_path),
            ]
        )
        if seed is not None:
            cmd.extend(["--seed", str(seed)])
        if patient_id:
            cmd.extend(["--patient-id", patient_id])
        if self.pipeline_config:
            cmd.extend(["--config", self.pipeline_config])
        return cmd
