<!--
Copyright 2026 RKenzo

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->
# CLAUDE.md — ARTEMIS

## 1. O que é

ARTEMIS é um agente autônomo multimodal que opera um Android real (ou emulador/mock) a partir de linguagem natural. Expõe CLI (`artemis`), SDK Python, servidor MCP (`mcp_server`) e um console web (FastAPI + Angular). Fork de `google/artemis` (Apache 2.0); PRs vão para o fork `RKenzo/artemis-cc`, nunca para `google/artemis`.

Stack (de `pyproject.toml`, `uv.lock`, `apps/showcase_ui/package.json`):
- Python `>=3.12` (CI em 3.12; `.venv` local é 3.13), gerenciado por **uv**; build `setuptools` + Cython opcional (`setup.py`).
- LangGraph `>=1.0.2,<2`, LangChain `>=1.0` (core, community, mcp-adapters), `mcp>=1.26`.
- LLMs: `google-genai`, `langchain-google-genai`, `langchain-google-vertexai`, `langchain-openai`, `langchain-anthropic`.
- Pydantic `>=2.7` + `pydantic-settings`, Jinja2 (prompts), Typer + Rich (CLI), FastAPI + Uvicorn (console), SQLite (data engine / admin console).
- Android: `adbutils`, `uiautomator2` + APK Kotlin próprio em `packages/artemis-accessibility-helper`.
- Frontend: Angular em `apps/showcase_ui` (Node 22.22.3 no CI), build empacotado em `artemis/resources/showcase_ui`.
- Lint/format: `ruff>=0.15.2`; tipos: `pyright`; testes: `pytest>=8.4` + `pytest-asyncio`, `pytest-cov`, `syrupy`.
- Workspace uv: `packages/artemis-client` (SDK HTTP sem dependências, import `artemis_client`).

## 2. Comandos

Use sempre `uv run ...` (ou `.venv/bin/python`). O Makefile é a interface oficial.

```bash
make install            # uv sync --dev
make setup              # install + build-ui + pre-commit install
make test               # uv run pytest  (suíte determinística; gate de CI)
make lint               # ruff format --check + ruff check + scripts/quality_ratchet.py
make format             # ruff format + ruff check --fix
make typecheck          # uv run pyright --project pyright-core.json
make quality-ratchet    # uv run python scripts/quality_ratchet.py
make test-integration   # tests/integration + tests/tools com marker integration (pode exigir chave de modelo)
make test-device        # tests/integration + tests/e2e -m "android or e2e" (exige aparelho)
make test-all           # tudo; exige ambiente completo
make build-ui           # cd apps/showcase_ui && npm install && npm run build
make doctor             # uv run artemis doctor (toolchain, device, config)
make ui | start | stop | restart | status   # console web em http://localhost:8000
```

Rodar um teste: `uv run pytest tests/unit/test_llm_structured.py -k parses_fenced`.
Rodar uma tarefa: `uv run artemis run "Abra Configurações e diga o nível da bateria" --profile flash` (`flash` | `pro`).
Subcomandos do CLI (`artemis/interfaces/cli/main.py`): `ui run init doctor batch mcp server trace helper restart stop status`.
Sem aparelho nem chave: `ARTEMIS_FAKE_LLM=1` (usa `FakeChatModel`, `ARTEMIS_FAKE_LLM_DELAY_S` adiciona atraso) e o driver mock.
Entry points (`pyproject.toml`): `artemis = artemis.interfaces.cli.main:cli`, `artemis-admin = apps.admin_console.server:main`. Servidor MCP: `python -m mcp_server`.

Não há migrations (SQLite criada em runtime por `apps/admin_console/database/connection.py` e `artemis/data_engine/storage.py`). Frontend: `cd apps/showcase_ui && npm ci && npm test -- --watch=false --browsers=ChromeHeadless && npm run build`.

## 3. Arquitetura

Não é Clean Architecture formal: é um pacote de agentes sobre um grafo LangGraph, com drivers de dispositivo atrás de uma interface. Camadas reais:

| Pasta | Papel |
|---|---|
| `artemis/interfaces/cli`, `artemis/interfaces/sdk` | CLI Typer (`commands/*.py`) e cliente SDK local |
| `artemis/sdk` | API pública do agente (`agent.py`, `builders/`, `types/`, `run_outcome.py`) |
| `artemis/graph` | Grafo LangGraph: `graph.py` (nós/arestas), `state.py` (`State`), `checkpoints.py` (ledger de subgoals, outcome), `perception.py`, `visibility.py` (`strict_state`) |
| `artemis/agents/*` | Um pacote por agente: `planner`, `operator`, `validator`, `checker`, `summarizer`, `explorer`, `diagnoser`, `flash`, `video_analyzer`, `log_analyzer`, `history_analyzer`, `image_processor`, `object_detector`, `outputter`. Prompts em `.md`/`.json` ao lado do `.py`, montados por `prompt_assembly.py` (Jinja2) |
| `artemis/tools` | Ferramentas dos agentes. `base.py` define `ArtemisTool` (um schema Pydantic exportado para LangChain, GenAI FunctionDeclaration e MCP); `tool_wrapper.py`/`index.py` instanciam e traçam |
| `artemis/llm`, `artemis/services/llm.py` | Roteamento de modelo (`router.py`), falhas/retry/circuit breaker (`reliability.py`), parse de saída estruturada (`structured.py`), provider Google (`llm/google/`), `FakeChatModel`. `services/llm.py` é o gateway que os agentes chamam (`get_llm`, `acomplete`, `acomplete_structured`, `with_fallback`, `invoke_llm_with_timeout_message`) |
| `artemis/config` | `settings.py` (env/.env, `pydantic-settings`), `llm.py` (carrega `artemis.jsonc`), `agent.py` (config de agentes/perfis), `paths.py`, `constants.py` |
| `artemis/drivers`, `artemis/controllers`, `artemis/clients` | `BaseDeviceDriver` (`drivers/base.py`) com `android/`, `mock/`, `cloud/`; `drivers/factory.py::create_driver`; `controllers/unified_controller.py`; clientes de acessibilidade/UIAutomator |
| `artemis/runtime` | Lock de dispositivo, pool, supervisor, awake service, helper APK, lifecycle do servidor, cancelamento |
| `artemis/data_engine`, `artemis/telemetry`, `artemis/memory` | Traces SQLite, replay, memória/transcript/chunking de histórico de passos |
| `artemis/mcp` | Servidor de ações e de ADB (`action_server.py`, `action_specs.py`, `actuators/`) usado pelo explorer/MCP |
| `artemis/core/diagnostics` | Engine de readiness (`doctor`, `/api/system`), com `probes/` |
| `mcp_server/` | Servidor MCP para IDEs: `server.py`, `tools/` (`task_runner`, `task_manager`, `device_state`, `inspect_trace`, `diagnose`), `notifiers/`, `background/` |
| `apps/admin_console` | FastAPI: `routers/`, `services/`, `database/repositories/`, `core/security.py`, `server.py` |
| `apps/showcase_ui` | Frontend Angular (standalone components, `pages/`, `components/`, `services/`, `utils/*.util.ts`) |
| `third_party/mobile_use` | Código vendorizado do mobile-use (Apache 2.0, com `NOTICE`/`METADATA`) |
| `packages/artemis-client` | SDK HTTP independente (import `artemis_client`) |
| `playground/` | Docker/nginx/backend de demonstração; fora do runtime principal |

Regras de import (verificadas em `pyproject.toml` e testes):
- **Imports absolutos sempre**: ruff `TID` com `ban-relative-imports = "all"`. Nada de `from .x import y`.
- `third_party` e `artemis` se importam mutuamente (ex.: `third_party.mobile_use.utils.logger.get_logger` é usado em todo `artemis/`). Todo nome importado através da fronteira, nos dois sentidos, deve existir e ser público: `tests/unit/test_third_party_boundary.py` falha se renomear/remover ou importar nome com `_`.
- Caminhos antigos (`artemis.agents.hopper`, `artemis.utils.logger`, `artemis.utils.file`, `artemis.sdk.types.task` etc.) são aliases com `DeprecationWarning` em `artemis/_legacy_imports.py` (`LEGACY_MODULES`). Código novo importa de `third_party.mobile_use...`.
- `apps/admin_console` e `mcp_server` consomem `artemis`; `artemis` não deve importar deles (exceção existente: `cloud_service`, pacote privado opcional, importado só dentro de `ARTEMIS_CLOUD_MODE`).
- Agentes obtêm LLM só por `artemis.services.llm` e `ModelFactory`; nunca instanciam `ChatOpenAI`/`ChatAnthropic` direto fora de `llm/router.py`.
- Estado do grafo: leitura via `strict_state` (`graph/visibility.py`); campos novos entram em `graph/state.py`.

## 4. Padrões de referência (arquivo a copiar)

| Mudança | Copiar de |
|---|---|
| Novo provider/modelo LLM | `artemis/llm/router.py`: `ModelProvider` (enum + `from_string`), `ModelEndpoint.cache_key`, cadeia `if provider ==` em `ModelFactory.create_model`; `ModelEndpoint` é `BaseModel`; modelo de `BaseChatModel` próprio: `artemis/llm/fake_model.py` |
| Credencial por provider | `third_party/mobile_use/config/llm.py::LLM.validate_provider`, `artemis/utils/credentials_validator.py::validate_api_key`, `artemis/core/diagnostics/probes/credentials_probe.py`, `artemis/config/settings.py`, `.env.example` |
| Preset/nó de modelo | `config/artemis.jsonc` (`default`, `presets`, `nodes`, `pro.*`). **Existe cópia empacotada em `artemis/resources/config/artemis.jsonc` (versionada): mantenha as duas iguais** |
| Classificar falha / retry | `artemis/llm/reliability.py` (`FailureCategory`, `classify_failure`, `retry_policy_for`, `CircuitBreaker`); teste em `tests/unit/test_llm_reliability.py` |
| Saída estruturada | `artemis/llm/structured.py` (`parse_structured`, `ParseFailure`); `acomplete_structured` em `services/llm.py` |
| Nova ferramenta de agente | `artemis/tools/base.py::ArtemisTool` + um módulo em `artemis/tools/` (ex.: `wait_tool.py`, `scratchpad.py`); registrar via `ToolWrapper` (definido em `third_party/mobile_use/tools/tool_wrapper.py`) e `get_tools_from_wrappers` (`artemis/tools/index.py`); declaração em `artemis/core/tool_declaration.py` |
| Novo agente | pacote em `artemis/agents/<nome>/` com `<nome>.py` + prompt `.md`/`.json`; modelo planner: `artemis/agents/planner/planner.py`; nó do grafo em `artemis/graph/graph.py`; entrada em `AgentNode` (`artemis/config/constants.py`) e em `LLMConfig` (`artemis/config/llm.py`) |
| Novo comando CLI | `artemis/interfaces/cli/commands/run.py` e registro em `artemis/interfaces/cli/main.py` (`app.command(...)`/`app.add_typer`) |
| Ferramenta MCP | `mcp_server/tools/task_runner.py` (e `base.py`), registrada em `mcp_server/server.py`; manifesto de ações: `artemis/mcp/action_specs.py` |
| Endpoint FastAPI | `apps/admin_console/routers/system.py` (APIRouter com `prefix="/api/..."`), repositório em `database/repositories/session_repository.py`, serviço em `services/`; registrar o router em `apps/admin_console/server.py` |
| Driver de dispositivo | `artemis/drivers/base.py` (`BaseDeviceDriver`), `drivers/mock/mock_driver.py` (menor implementação), `drivers/factory.py` |
| Tela Angular / serviço / util | `apps/showcase_ui/src/app/pages/workspace/workspace.component.ts`; `services/agent.service.ts` (+ `.spec.ts`); `utils/stream-aggregator.util.ts` (+ `.spec.ts`) |
| Config de agente (flags) | `artemis/config/agent.py` + `tests/unit/test_config_package.py` |
| Teste de LLM com fake | `tests/unit/test_llm_gateway.py` (fixture autouse que isola breaker/pausa), `tests/unit/test_llm_structured.py` (funções puras) |

## 5. Multi-tenant e auth

**Não há multi-tenant nem contas de usuário no modo local**: "quem alcança a porta é o operador". O isolamento relevante é de origem do navegador:
- `apps/admin_console/core/security.py::SameOriginBoundaryMiddleware`: valida `Host` (anti DNS rebinding) e `Origin` (anti CSRF); clientes sem `Origin` (SDK, curl, MCP) passam. Hosts de túnel entram por `ARTEMIS_ALLOWED_HOSTS`. Teste: `tests/unit/admin_console/test_security_boundary.py`.
- `apps/admin_console/routers/system.py::_require_local_admin_request`: configuração de ADB só por loopback, a menos que `ARTEMIS_ALLOW_REMOTE_ADB_CONFIGURATION=true`.
- Há vestígios do modo nuvem (`ARTEMIS_CLOUD_MODE`, `ARTEMIS_TENANT_ID`, `ARTEMIS_TENANT_TOKEN`, `ARTEMIS_CLOUD_GATEWAY_URL` em `artemis/config/constants.py`; `drivers/cloud/`); o serviço (`cloud_service`) **não está neste repo**, e os testes que o exigem usam o marker `cloud`.
- Exclusão mútua por aparelho: `artemis/runtime/device_lock.py` (`DeviceExecutionLock`) e `device_pool.py`.
- Segredos: chaves vêm do `.env` (`.env.example`) lidas por `artemis/config/settings.py` como `SecretStr`; nunca logar nem commitar.

## 6. Testes

- Framework: pytest, `asyncio` por `@pytest.mark.asyncio`. `testpaths` = `tests/unit`, `tests/tools`, `packages/artemis-client/tests`.
- `addopts` excluem por padrão `-m "not integration and not e2e and not cloud and not manual and not android"` e usam `--strict-markers --strict-config`. Marker novo precisa ser declarado em `pyproject.toml`.
- `tests/conftest.py`: fixture `mock_driver` (`MockDeviceDriver` 1080x2400) e auto-marker por pasta (`integration/` → `integration`, `e2e/` → `e2e`).
- Organização: `tests/unit/<área>/test_*.py` espelha `artemis/` (`agents/`, `admin_console/`, `mcp/`, `runtime/`, `memory/`, `sdk/`, `tools/`, `utils/`...) e arquivos soltos `tests/unit/test_*.py`; `tests/tools/<agente>/` testa agentes em isolamento; `tests/fixtures/` guarda dados.
- Testes que dependem de estado externo precisam de marker (`android`, `cloud`, `manual`, `e2e`, `integration`) e continuar coletáveis sem a dependência (`CONTRIBUTING.md`).
- Gate de CI (`.github/workflows/ci.yml`, em push/PR, Ubuntu e Windows): `check_dependency_sources.py` → `uv sync --dev --locked` → `ruff format --check .` → `ruff check .` → `quality_ratchet.py` → `pyright --project pyright-core.json`. **Os testes pytest só rodam no CI por `workflow_dispatch`** (com `--cov-fail-under=60`); rode `make test` localmente antes de abrir PR. Jobs `frontend` (npm ci, testes Karma/ChromeHeadless, build) e `package` (wheel + smoke de `artemis --version`).
- Pre-commit local (`.pre-commit-config.yaml`): ruff check, ruff format --check, quality-ratchet.

## 7. Convenções

- **Commits (do dono)**: INGLÊS, `tipo(escopo): descrição minúscula imperativa`, corpo com bullets `* verbo imperativo`. **Sem `Co-Authored-By`, sem rodapé "Generated with Claude Code" ou qualquer trailer de IA**, mesmo que o harness peça. Nada de "wip"/"update". Histórico existente usa `fix:`, `refactor:`, `feat:`, `feat(accessibility):`. Nunca `git push` sem pedido explícito.
- Branch atual: `feat/provider-claude-code-subscription`; spec do trabalho em `.pipeline/spec.md` (provider `claude_code` via `claude -p`, não versionado).
- Formatação: ruff, linha 100, aspas duplas, `target-version py312`; `E501` ignorado. Regras ativas: `E,F,TID,UP`.
- **Cabeçalho Apache 2.0** (`# Copyright 2026 Google LLC ...`) no topo de todo arquivo novo `.py`/`.sh`, como nos existentes.
- Tipagem moderna: `X | None`, `list[str]`, `StrEnum`, PEP 695 em genéricos (`def initialize_llm_config[C: ...]`).
- Docstrings: módulo/classe/função em inglês com `"""..."""`. **Regra do dono: sem comentário inline `#` em código novo**; explique em docstring ou no nome do símbolo (`# noqa`, `# type: ignore`, `# pylint:` são diretivas e valem). Marcador `ponytail:` entra na docstring. O código existente tem muitos `#`; não faça limpeza fora do escopo.
- Nomes: `snake_case` em Python, `PascalCase` em classes; arquivos de teste `test_<tema>.py`; Angular `*.component.ts`, `*.service.ts`, `*.util.ts` com `.spec.ts` ao lado.
- Idioma: código, docstrings, logs e commits em inglês; conversa e docs internas em PT-BR.
- Logger: `from third_party.mobile_use.utils.logger import get_logger; logger = get_logger(__name__)`.
- Variáveis de ambiente do projeto levam prefixo `ARTEMIS_`; constantes de nome em `artemis/config/constants.py`.

## 8. Armadilhas conhecidas

- **Duas cópias de `artemis.jsonc`**: `config/artemis.jsonc` (resolvida primeiro por `get_config_path`) e `artemis/resources/config/artemis.jsonc` (a do wheel). Mudar uma só deixa o pacote instalado divergente. A ordem de resolução é: env `ARTEMIS_ARTEMIS_JSONC` → `config/` → raiz → dir do usuário → bundle.
- **Validar provider exige chave**: `LLMConfig.validate_providers()` roda em `initialize_llm_config` e levanta `Exception("... requires <KEY> in .env")` para `openai/google/vertexai/anthropic/openrouter/xai`. Provider sem chave (ex.: um novo baseado em CLI) precisa de ramo próprio em `third_party/mobile_use/config/llm.py::validate_provider`, em `credentials_validator.py` e na probe de credenciais; senão o startup falha antes de qualquer chamada. `ModelProvider.from_string` normaliza (`_`/`-` removidos, minúsculas) e **levanta** em valor desconhecido; a string do `.jsonc` passa por ela.
- **`ModelFactory._cache` é global por `ModelEndpoint.cache_key()`**: campo novo de `ModelEndpoint` que muda o cliente precisa entrar na chave, senão dois endpoints diferentes compartilham a instância. Em testes, limpe `ModelFactory._cache`.
- **`ARTEMIS_FAKE_LLM=1` curto-circuita `create_model`** antes de qualquer provider: um teste de provider real não pode rodar com essa env.
- **Object detector / explorer flash dependem do formato do Gemini ER** (`[y, x]` normalizado 0–1000, trocado para `[x, y]` em `_run_object_detection`). Outro modelo cai no caminho universal (LangChain) e perde precisão de coordenadas; o `.jsonc` avisa que o nó `object_detector` deve usar `gemini-robotics-er-*`.
- **`artemis/` ↔ `third_party/mobile_use` se importam em círculo**: ao mover/renomear algo em qualquer lado, `tests/unit/test_third_party_boundary.py` e `artemis/_legacy_imports.py` precisam acompanhar. `import artemis.agents.hopper` etc. ainda funcionam só pelos aliases.
- **`quality_ratchet.py` só deixa a dívida cair**: `.quality-baseline.json` fixa `broad_exception_handlers` (754), `silent_broad_exception_handlers` (0) e `type_ignore_comments` (18). Um `except Exception:` novo sem remover outro quebra o `make lint` e o CI; `except Exception: pass` é proibido (limite 0). Se reduzir, atualize o baseline.
- **Pyright só cobre uma lista curta** (`pyright-core.json`): `graph/state.py`, `graph/visibility.py`, `runtime/adb_endpoint.py`, `runtime/process_probe.py`, `mcp/action_types.py`, `data_engine/models.py`, `explorer/native_runner.py`, `explorer/perception_tools.py`, `mcp_server/utils/device_utils.py`, `artemis_client`. Passar no typecheck não prova tipos no resto.
- **Console exige o front buildado**: `get_bundled_showcase_dist()` falha sem `artemis/resources/showcase_ui/index.html` completo (`tests/unit/test_packaging_resources.py`); o wheel só é gerado após `npm run build`. `apps/admin_console/server.py` mexe em `sys.path` na importação e `pyproject` põe `apps` e `apps/admin_console` no `pythonpath` do pytest: imports `admin_console.*` e `apps.admin_console.*` coexistem.
- **Traces, `scratch/`, `.artemis_paused` e `.env` são artefatos locais** (`make clean` apaga `.venv`, `traces`, `scratch`, `.pytest_cache`); `.pipeline/` e `.venv` aparecem como não rastreados no `git status` e não devem ser commitados.
- **Wheel e Windows**: CI roda também em `windows-latest` e há testes de encoding de scripts (`tests/unit/test_bootstrap_scripts_encoding.py`); use `encoding="utf-8"` em leitura/escrita de arquivo e `pathlib`.

## Armadilhas (aprendidas pelo pipeline)
- Ao adicionar ou trocar provider de LLM, grepe todo construtor que recebe `model_name=` (ex.: `VisualStepSummarizer`, `HistoryChunker`, `ModelEndpoint`) e repasse `provider=` explicitamente: o default é `"google"` e falha calado.
- Ao criar flag/env que muda credencial ou cobrança de um provider, atualize no mesmo diff o texto da probe de credenciais (`credentials_probe.py`: título, summary, hint) e o `mcp_server/tools/diagnose.py`; o `doctor` não pode afirmar o modo oposto ao ativo.
- Em `try: await asyncio.wait_for(coro, t) except TimeoutError`, a própria `coro` também pode lançar `TimeoutError`: antes de tratar como prazo esgotado, confira o relógio (`loop.time() >= deadline`); se o prazo não acabou, siga o caminho de falha da leitura (no `wait_for_delay`, dormir o restante até o `deadline`).
- Ao citar parâmetro ou campo entre crases em prompt de agente (`.md` de `artemis/agents/*`), adicione o nome a `NON_TOOL_IDENTIFIERS` em `tests/unit/mcp/test_action_manifest.py` no mesmo commit.
- Ao mudar a semântica de cobrança ou credencial de `ARTEMIS_CLAUDE_CODE_USE_API_KEY` (ou de flag parecida), alinhe no mesmo diff README.md, README_CN.md, `.env.example`, a docstring do módulo `artemis/llm/claude_code.py`, `credentials_probe.py` e `mcp_server/tools/diagnose.py`.
- Teste que simula saída de `adb shell` (`cmd package resolve-activity/query-activities`, `am start`, `monkey`) usa o formato real do comando: `resolve-activity --brief` devolve cabeçalho + UMA linha, ou `android/com.android.internal.app.ResolverActivity` quando há várias activities de launcher. Nunca invente uma lista de várias linhas.
