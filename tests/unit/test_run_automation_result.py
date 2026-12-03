# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""``run_automation`` hands the task result back so the queue worker can save it."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from third_party.mobile_use import main


@pytest.mark.asyncio
async def test_run_automation_returns_the_task_report_and_cleans_up(monkeypatch):
    report = {"status": "completed", "explanation": "Battery is 80%"}
    agent = MagicMock()
    agent.init = AsyncMock()
    agent.run_task = AsyncMock(return_value=report)
    agent.clean = AsyncMock()
    monkeypatch.setattr(main, "Agent", MagicMock(return_value=agent))

    result = await main.run_automation(MagicMock(), "goal", session_id="sid")

    assert result == report
    agent.clean.assert_awaited_once()
