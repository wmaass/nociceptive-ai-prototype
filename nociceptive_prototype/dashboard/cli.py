from __future__ import annotations

from typing import Dict, Iterable, List

from nociceptive_prototype.amm.memory import NociceptivePrior


class DashboardCLI:
    """Minimal textual dashboard for CNT timelines and priors."""

    def render(self, events: Iterable[Dict], priors: List[NociceptivePrior]) -> str:
        events_list = list(events)
        lines = ["\n=== CNT Timeline (last runs) ==="]
        lines.extend(self._timeline(events_list))
        lines.append("\n=== Nociceptive Priors ===")
        lines.extend(self._prior_table(priors))
        snapshot = "\n".join(lines)
        print(snapshot)
        return snapshot

    def _timeline(self, events: List[Dict]) -> List[str]:
        if not events:
            return ["No CNT events recorded yet."]
        timeline = []
        for event in events:
            bar = self._cnt_bar(event["cnt"])
            patient_label = event.get("patient_id") or "global"
            timeline.append(f"{patient_label}:{event['scenario']:>12} CNT {event['cnt']:.2f} {bar}")
        return timeline

    def _prior_table(self, priors: List[NociceptivePrior]) -> List[str]:
        if not priors:
            return ["No priors consolidated."]
        header = "Scenario            | mean CNT | peak CNT | episodes"
        rows = [header, "-" * len(header)]
        for prior in priors:
            rows.append(
                f"{prior.scenario:>18} |    {prior.mean_cnt:.2f} |     {prior.peak_cnt:.2f} |    {prior.episodes}"
            )
        return rows

    def _cnt_bar(self, cnt: float, width: int = 20) -> str:
        filled = int(cnt * width)
        return "[" + "#" * filled + "-" * (width - filled) + "]"
