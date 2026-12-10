## 0.5.0 (2026-12-10)

### Feat

- export batch size and queue wait histograms per predictor on /metrics (#259)
- run the batcher inside workers (#256)
- add cogito-cli batch command (#257)
- configurable batching.max_queue_size and validated batching config (#255)
- route requests through the batcher when batching is enabled (#252)
- bound the batcher queue and reject with 429 when it is full (#244)
- place predictors on whole MIG instances for full isolation (#241)
- per-item error handling in predict_batch batches (#240)
- reusable async batcher component (#238)
- fall back to looping over predict when a predictor has no predict_batch (#236)
- per-predictor GPU gauges on /metrics (#233)
- optional predict_batch on BasePredictor with batch models from its type hints (#234)
- select the predictor in cogito-cli predict and the SDK (#230)
- /resources endpoint with GPU devices, per-predictor allocation and NVML usage (#229)
- one route per predictor routed to its worker and aggregated /health-check (#227)
- restart every worker on a GPU after a fatal fault (#224)
- keep an in-process mode for single-predictor configs (#217)
- fractional GPU allocator with pack/spread bin-packing (#216)
- GPU inventory via NVML with CPU-only fallback (#213)
- degraded-mode warning and per-predictor CUDA OOM errors (#207)
- scaffold every config v2 predictor and generate v2 with init --config-version 2 (#201)
- upgrade config v1 to v2 (#203)
- validate GPU resource declarations in config v2 (#202)
- add config v2 schema with predictors list and resources (#200)
- detect CUDA MPS and set each worker's compute share (#199)
- cap worker VRAM via CUDA_MPS_PINNED_DEVICE_MEM_LIMIT and a torch reinforcement (#197)
- run setup() in the worker and aggregate readiness (#198)
- supervise workers with restart backoff and graceful shutdown (#195)
- gateway-worker IPC with correlation ids (#194)
- spawn one worker process per predictor with CUDA_VISIBLE_DEVICES (#193)

### Fix

- **batcher**: purge cancelled entries also without max_queue_size (closes #262) (#265)
- **batcher**: bound dead queue entries and make the 429 errors picklable (closes #250) (#260)
- send Retry-After: 1 on every 429 response (closes #248) (#261)
- **gpu**: follow the exception chain and anchor the CUDA OOM message match (closes #209) (#247)
- **worker**: do not use up max_restarts while a worker stuck on the GPU is still up (closes #226) (#228)
- kill workers from an external watchdog when the gateway dies (#206)
- enforce server.threads for synchronous predictors (#205)
- verify readiness file in health check endpoint (#129)
- include traceback in error responses (closes #84) (#127)

## 0.4.0 (2025-12-01)

### Feat

- add not return input on response option (#126)

## 0.4.0a0 (2025-11-28)

### Feat

- **wrap_handler**: pass config to wrap handler and omit 'input' if configured

### Refactor

- **ResultResponse**: made 'input' response field optional

## 0.3.1 (2025-03-20)

### Feat

- add version bump targets to Makefile

## 0.3.0 (2025-03-20)

## 0.3.0a5 (2025-03-18)

## 0.3.0a4 (2025-03-17)

## 0.3.0a3 (2025-03-13)

### Feat

- **ci**: Add testing job to GitHub Actions workflow for PyPI publishing (#107)

## 0.3.0a2 (2025-03-12)

### Refactor

- setup process and library refactoring

## 0.3.0a1 (2025-03-11)

### Refactor

- **template**: Remove docstring from train class template

## 0.3.0a0 (2025-03-11)

## 0.2.6a4 (2025-03-10)

### Feat

- **Makefile**: Enhance pre-commit hook targets
- **Makefile**: Enhance pre-commit hook installation

### Refactor

- Clean up code formatting and remove redundant lines

## 0.2.6a3 (2025-03-07)

### Feat

- Implements BadRequestError raising and 400 error code response (#94)

## 0.2.6a1 (2025-03-06)

## 0.2.6a0 (2025-02-27)

## 0.2.6 (2025-03-10)
## 0.2.6a4 (2025-03-10)

### Feat

- **Makefile**: Enhance pre-commit hook targets
- **Makefile**: Enhance pre-commit hook installation

### Refactor

- Clean up code formatting and remove redundant lines

## 0.2.6a3 (2025-03-07)

### Feat

- Implements BadRequestError raising and 400 error code response (#94)

## 0.2.6a1 (2025-02-27)

## 0.2.6a0 (2025-02-27)

## 0.2.5 (2025-02-21)

### Refactor

- hf hub version dependency removed (#85)

## 0.2.4 (2025-02-18)

### Feat

- adds version command (#81)

## 0.2.4a2 (2025-02-14)

### Fix

- **cogito.core.utils**: changes the default type from None to Any (#80)

## 0.2.4a1 (2025-02-14)

### Fix

- fix error with pydantic2 model_dump function (#78)

## 0.2.4a0 (2025-02-13)

### Fix

- **pyproject.toml**: avoid pydantic version requirements in pyproject (#77)
- changes the default value of readiness file (#75)
- Fixes predict function return type in jinja template (#74)

## 0.2.3 (2025-02-10)

### Feat

- Add readiness file support for health checks and application startup (#72)

### Refactor

- **config,template**: Simplify route configuration and update predict template (#70)

## 0.2.2 (2025-02-06)

### Fix

- **config**: remove hard-coded IP address and allow server to listen on any available IP (#67)

### Refactor

- **initialize,config**: Update project initialization and configuration defaults (#69)

## 0.2.1 (2025-02-04)

### Refactor

- **.github/workflows/publish-to-pypi-and-test-pypi.yml**: Update Sigstore Python action to version 3.0.0 (#64)
- move threads config to server node (#61)

## 0.2.0 (2025-02-04)

### BREAKING CHANGE

- Previous version of cogito.yaml is no longer supported

### Feat

- remove support for several paths per project (#55)
- implements thread limit per predict() (#54)
- add model download utils (#52)
- add metrics endpoint (#49)

### Fix

- Fix assert on test for base Model and ResultResponse.  (#59)

## 0.1.2 (2025-01-27)

### Fix

- library template

## 0.1.2b0 (2025-01-27)

### Feat

- **cli**: adds run cli command (#35)

## 0.1.2a0 (2025-01-27)

## 0.1.1 (2025-01-27)

### Fix

- input model name for http request (#36)

## 0.1.0 (2025-01-27)

### Feat

- build and publish cogito as a pip module in test pypi and pypi (#31)
- Implements type inspection of predict methods (#20)

### Fix

- Changes JSONResponse importation (#26)

### Refactor

- add codestyle pre commit (#32)
- models setup on lifespan (#25)

## 0.0.1 (2025-01-24)

### Feat

- generate predictor classes in client implementations using scaffolds (#27)
- handle setup and predict method raised exceptions (#22)
- update init command for both default/prompted values and forced initialization (#21)
- Adds inspection of predict return type  (#18)
- handling predictor initialization (#13)
- **config.py**: Handles NotFileFound if cogito.yaml not found (#15)
- add default healtcheck endpoint (#4)
- add config file management (#5)
- add app class to initialize (#3)
- initial commit

### Fix

- **cogito/core/app.py**:  re-import correct module for get_predictor_handler_return_type (#19)
- **config.py**: Fixes bug in load_from_file exception handling (#16)

### Refactor

- **setup.py, .gitignore**: Update package dependencies and ignore build artifacts
- define common inference server and training config (#17)
- **setup.py**: update project description and remove old one
- Remove unused files and modules for cleaner structure
