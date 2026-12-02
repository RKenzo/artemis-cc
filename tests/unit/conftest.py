# Copyright 2026 RKenzo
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

"""Unit-test fixtures that keep the suite independent of the host ``.env``."""

import os

import pytest
from pydantic import SecretStr


@pytest.fixture(autouse=True)
def _placeholder_google_key(monkeypatch):
    """Unit tests build Gemini clients and validate the google profile; never depend on the host .env."""
    from artemis.config.settings import settings

    if not settings.GOOGLE_API_KEY:
        monkeypatch.setattr(settings, "GOOGLE_API_KEY", SecretStr("test-google-key"))
    if not os.environ.get("GOOGLE_API_KEY"):
        monkeypatch.setenv("GOOGLE_API_KEY", "test-google-key")
