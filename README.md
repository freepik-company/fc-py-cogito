# Freepik Company Cogito

[![Test](https://github.com/freepik-company/fc-py-cogito/actions/workflows/pr-tests.yaml/badge.svg)](https://github.com/freepik-company/fc-py-cogito/actions/)
[![Publish](https://github.com/freepik-company/fc-py-cogito/actions/workflows/publish-to-pypi-and-test-pypi.yml/badge.svg)](https://github.com/freepik-company/fc-py-cogito/actions/)
[![PyPI version](https://img.shields.io/pypi/v/cogito.svg)](https://pypi.org/project/cogito/)
[![Downloads](https://img.shields.io/pypi/dm/cogito.svg)](https://pypi.org/project/cogito/)
[![License](https://img.shields.io/github/license/freepik-company/fc-py-cogito)](https://github.com/freepik-company/fc-py-cogito/blob/main/LICENSE)
[![Contribute](https://img.shields.io/badge/contribute-guidelines-blue)](https://github.com/freepik-company/fc-py-cogito/blob/main/CONTRIBUTING.md)


Cogito is a versatile Python framework and SDK aimed at simplifying the development and deployment of inference services. 
It allows users to wrap machine learning models or any computational logic into APIs effortlessly, while also providing 
a comprehensive library for programmatic access and a command-line interface for both inference and training operations.

With cogito, you can focus on your core algorithmic functionality while the framework takes care of the heavy lifting, 
including API structure, request handling, error management, and scalability. Cogito provides multiple ways to interact 
with your models:

1. **RESTful HTTP API** - Deploy your models as scalable web services
2. **Python SDK** - Integrate directly into your Python applications
3. **Command-line Interface** - Run predictions and training from the terminal

Key features include:
- **Ease of Use**: Simplifies the process of converting your models into production-ready APIs with minimal boilerplate code.
- **Customizable API**: Provides flexibility to define endpoints, input/output formats, and pre- / post-processing logic.
- **Scalability**: Optimized to handle high-throughput scenarios with support for modern server frameworks.
- **Extensibility**: Easily integrates with third-party libraries, monitoring tools, or cloud services.
- **Error Handling**: Built-in mechanisms to catch and handle runtime issues gracefully.
- **Training Integration**: Run and manage training processes directly through the command line.
- **Unified Workflow**: Consistent patterns for both development and production environments.

## Index

- [Installation and Getting Started](#installation-and-getting-started)
- [Multi-Model Serving and GPU Sharing](#multi-model-serving-and-gpu-sharing)
- [CLI Reference](#cli-reference)
- [Development](#development)
- [Standard API Endpoints](#standard-api-endpoints)
- [SDK API Reference](#sdk-api-reference)

## Installation and Getting Started

### Index
- [Installation](#installation)
- [Getting Started](#getting-started)
  - [Initialize Your Project](#initialize-your-project)
  - [Developing a Prediction Class](#developing-a-prediction-class)
  - [Developing a Training Class](#developing-a-training-class-optional)
- [Using Cogito](#using-cogito)
  - [Command Line Interface](#using-the-command-line-interface)
    - [Running Predictions](#running-predictions)
    - [Running Training](#running-training-optional)
    - [Launching the RESTful API](#launching-the-restful-api)
  - [Example Workflow](#example-workflow)
  - [Containerization](#dockerfile)
  - [SDK Integration](#integrate-directly-into-your-python-applications)

### Installation

#### Using pip
You can install the package:
```sh
pip install cogito
```

## Getting Started

### Initialize Your Project

Start by initializing a new Cogito project in your directory:

```bash
# Interactive initialization with prompts
cogito-cli init

# Initialize with default values
cogito-cli init --default

# Initialize and scaffold prediction classes
cogito-cli init --scaffold
```

This will create a `cogito.yaml` configuration file in your directory with the necessary settings to get started.

### Developing a Prediction Class

Create a prediction class by extending `BasePredictor`. Here's a basic example:

```python
from pydantic import BaseModel, Field
from cogito import BasePredictor

class PredictResponse(BaseModel):
    result: str
    score: float

class Predictor(BasePredictor):
    def setup(self):
        # Initialize your model and resources here
        self.model = None  # Your model initialization
        print("Model loaded and ready!")
    
    def predict(
        self,
        input_text: str,
        threshold: float = Field(0.5, gt=0.0, lt=1.0),
    ) -> PredictResponse:
        # Your prediction logic here
        return PredictResponse(
            result="Prediction result",
            score=0.95
        )
```

Save this file in your project directory according to the path specified in your `cogito.yaml` file.

A predictor may also implement the optional `predict_batch`, as `def` or `async def`. It receives a list of validated inputs and returns a list (or a tuple or other sequence) with one result per input. Returning the results in the same order as the inputs is the predictor's responsibility: Cogito does not reorder them, but a result list of the wrong length raises an error that names both lengths. An item that fails does not fail the batch: `predict_batch` may return an `Exception` instance as the result of that item, and without `predict_batch` an exception raised by `predict` for an input becomes that input's result. A `BadRequestError` (a rejected input) is an item error too. Only resource and worker errors fail the whole batch, whether returned or raised, by `predict_batch` or by `predict`, so their own handlers answer them as for a single request: `PredictorOutOfMemoryError`, `WorkerTimeoutError`, `WorkerUnavailableError`, a CUDA out-of-memory error (a `RuntimeError` or torch's `OutOfMemoryError`) and a fatal CUDA error confirmed on the CUDA context. A raw CUDA out-of-memory error is raised as a `PredictorOutOfMemoryError` and a fatal CUDA error as a `GPUFaultError`, as from a worker. A `BadRequestError` never fails the batch, whatever its message says. Without `predict_batch`, an error that fails the batch stops the loop: `predict` is not called on the remaining inputs. With `predict_batch`, they are found before the length check, so they keep their own handler. Each item of a batch response is either `{"status": "ok", "result": ...}` or `{"status": "error", "kind": ..., "error": {"message": ..., "traceback": ...}}`, the error response of that item. `kind` is `"bad_request"` for a `BadRequestError`, which never carries a traceback and is logged as a warning, and `"internal"` for any other error, which carries its `traceback` only when `server.return_traceback_on_response` is on and is logged as an error. An empty message falls back to the exception's type name. `status` tells them apart, so an error is never read as a result. The batch response model accepts a `List[R]`, `Sequence[R]`, `Tuple[R, ...]` or `Optional[List[R]]` return hint, and raises a `TypeError` for any other one. Its type hints, `Annotated` constraints and `Field(...)` defaults included, drive the batch request and response models, as `predict`'s do. When the predictor enables batching (`batching: {enabled: true, max_batch_size: ..., max_wait_ms: ..., max_queue_size: ...}` on its entry of `predictors` in a v2 config), its route groups concurrent requests into batches and calls `predict_batch` once per batch, or loops over `predict` without it. That holds for a single predictor run in process and for a predictor run in its own worker: there the gateway still sends each request to the worker on its own, and the batches are formed inside the worker, next to the model. Each request is validated with `predict`'s parameters, as without batching, then turned into one item of `predict_batch`: its inputs must be annotated as a list of a pydantic model whose fields match `predict`'s parameters, by name or by a validation alias (a string alias, an `AliasChoices`, or an `AliasPath` whose first key is a `predict` parameter). A required item field that `predict` does not take fails at startup; an optional one always takes its default, and a `predict` parameter that the item lacks is dropped, both with a warning at startup. An item model with `extra="allow"` drops nothing: it gets every `predict` parameter, the ones it lacks as its extras. Batching is off by default (`enabled: false`); limits set while it is off are ignored, with a warning. Once enabled, `max_batch_size` (at least 1, the most requests in one batch) and `max_wait_ms` (0 or more, the most milliseconds a request waits for its batch to fill up) are required, and the config fails validation without them. `max_queue_size` is optional (at least 1): the route accepts up to `max_batch_size` plus `max_queue_size` requests at once, the batch being run included, and past that it answers 429, with a `Retry-After: 1` header as every 429 Cogito sends. It defaults to the larger of the predictor's `threads` (`server.threads` when the predictor sets none) and `max_batch_size`, so a full batch can always wait behind the running one. In a worker, the gateway sets no deadline on a request it forwards, batched or not, so a queued request waits for its batch (up to `max_wait_ms` for it to fill, plus the batch being run ahead of it) without a timeout: only that capacity bounds the wait. A `max_queue_size` smaller than `max_batch_size` gives up that guarantee, so requests may get 429 sooner, and startup logs a warning. `max_queue_size` has no upper bound: every request it lets wait is held in memory instead of being answered with 429, so a very large value trades backpressure for memory and latency. The limits must be integers in range: a wrong type, a YAML boolean included, fails the config validation. An error that `predict_batch` raises for the whole batch, other than a resource or worker error, is answered to each of its requests with a generic error that names its type only, without its message or traceback, since they may echo another request's input; the original is logged once. To reject one input, return the error as the result of that item instead.

```python
class Item(BaseModel):
    input_text: str
    threshold: float = Field(0.5, gt=0.0, lt=1.0)

class Predictor(BasePredictor):
    ...

    async def predict_batch(self, inputs: list[Item]) -> list[PredictResponse]:
        return [PredictResponse(result="Prediction result", score=0.95) for _ in inputs]
```

### Developing a Training Class (Optional)

For model training capabilities, extend the `BaseTrainer` class:

```python
from cogito.core.models import BaseTrainer

class Trainer(BaseTrainer):
    def setup(self):
        # Initialize training resources
        self.training_config = {}
    
    def train(
        self,
        dataset_path: str,
        epochs: int = 10,
        learning_rate: float = 0.001,
        batch_size: int = 32
    ):
        # Your training logic here
        print(f"Training model with {epochs} epochs")
        
        # Return training results or metrics
        return {
            "status": "success",
            "accuracy": 0.92,
            "loss": 0.08
        }
```

### Using the Command Line Interface

#### Running Predictions

Once your prediction class is set up, you can use the CLI to run predictions:

```bash
# Run a prediction with a JSON payload
cogito-cli predict --payload '{"input_text": "sample text", "threshold": 0.7}'

# Using a payload from a file
cogito-cli predict --payload "$(cat input_data.json)"

# Choosing the predictor when the config declares several
cogito-cli predict --predictor sdxl --payload '{"prompt": "a red bicycle"}'
```

With a single predictor `--predictor` can be left out. Predictions outside the server run the predictor in the CLI's own process, so the selected predictor must not declare GPU resources (`gpus`, `gpu_memory` or `gpu_compute`); serve those with `cogito-cli run`.

#### Running Batch Predictions

```bash
# One JSON payload per line in in.jsonl, one result per line in out.jsonl
cogito-cli batch --input in.jsonl --output out.jsonl

# Batches of 16 lines, up to 4 batches at a time, with a named predictor
cogito-cli batch --predictor sdxl --input in.jsonl --output out.jsonl --batch-size 16 --concurrency 4
```

See [Batch](#batch) for the output format.

#### Running Training (Optional)

If you've implemented a training class:

```bash
# Run training with a JSON payload
cogito-cli train --payload '{"dataset_path": "data/training.csv", "epochs": 20, "learning_rate": 0.001}'

# Using a payload from a file
cogito-cli train --payload "$(cat training_config.json)"
```

#### Launching the RESTful API

To deploy your model as a RESTful API service:

```bash
# Start the API server using configuration in the current directory
cogito-cli run

# Start the API server with a specific configuration file
cogito-cli -c ./my-project/cogito.yaml run
```

By default, this will start a server on localhost that exposes your prediction functionality as API endpoints. You can then send HTTP requests to interact with your model.

### Example Workflow

1. Initialize a new project:
   ```bash
   mkdir my-inference-service
   cd my-inference-service
   cogito-cli init --scaffold
   ```

2. Implement your prediction and/or training logic in the scaffolded files

3. Test your implementation using the CLI:
   ```bash
   cogito-cli predict --payload '{"input_text": "test"}'
   ```

4. Run as an API:
   ```bash
   cogito-cli run
   ```

5. Send requests to your API:
   ```bash
   curl -X POST http://localhost:8000/predict \
     -H "Content-Type: application/json" \
     -d '{"input_text": "test", "threshold": 0.7}'
   ```

### Dockerfile

To deploy your Cogito application in a containerized environment, you can use the following Dockerfile example:

```dockerfile
# Use an official Python runtime as a parent image
FROM python:3.10-slim

# Set working directory
WORKDIR /app

# Install system dependencies if needed
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# Copy only requirements first to leverage Docker cache
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Install cogito
RUN pip install --no-cache-dir cogito

# Copy the current directory contents into the container
COPY . .

# Make port 8000 available to the world outside this container
EXPOSE 8000

# Define environment variables if needed
ENV MODEL_PATH=/app/models/model.pkl
ENV LOG_LEVEL=INFO

# Run the Cogito application when the container launches
CMD ["cogito-cli", "run"]
```

#### Building and Running the Docker Container

1. Build the Docker image:
   ```bash
   docker build -t my-cogito-app .
   ```

2. Run the container:
   ```bash
   docker run -p 8000:8000 my-cogito-app
   ```

3. For production deployments, you might want to add health checks and configure environment variables:
   ```bash
   docker run -p 8000:8000 \
     -e MODEL_PATH=/app/models/custom_model.pkl \
     -e LOG_LEVEL=WARNING \
     --health-cmd="curl -f http://localhost:8000/health-check || exit 1" \
     --health-interval=30s \
     --health-start-period=30s \
     my-cogito-app
   ```

   > **Note**: `/health-check` returns `503` until the model's `setup()` finishes (see [Using the Readiness File](#using-the-readiness-file)). Set `--health-start-period` (or `start_period` in Compose) to at least your model's expected load time, or Docker will report the container as `unhealthy` during a perfectly normal startup.

#### Docker Compose Example

For more complex setups, you can use Docker Compose:

```yaml
version: '3.8'

services:
  cogito-app:
    build: .
    ports:
      - "8000:8000"
    volumes:
      - ./models:/app/models
    environment:
      - MODEL_PATH=/app/models/model.pkl
      - LOG_LEVEL=INFO
    restart: unless-stopped
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/health-check"]
      interval: 30s
      timeout: 10s
      retries: 3
      start_period: 30s
```

Run with:
```bash
docker-compose up -d
```

This containerization approach ensures your Cogito application is deployable in any environment that supports Docker, from local development to cloud platforms.

### Integrate Directly into Your Python Applications

In addition to using Cogito as a CLI tool or API service, you can integrate it directly into your Python applications using the SDK interface. This allows you to leverage your Cogito models programmatically without the overhead of HTTP requests.

#### Basic SDK Usage

```python
from cogito.lib.prediction import Predict
import json

# Initialize the predictor with your configuration
predictor = Predict("./cogito.yaml")
# When the configuration declares several predictors, name the one to run:
# predictor = Predict("./cogito.yaml", predictor="sdxl")

# Setup the predictor (loads models, etc.)
predictor.setup()

# Create a payload
payload = {
    "input_text": "This is a sample text to analyze",
    "threshold": 0.7
}

# Run prediction
result = predictor.run(payload)

# Process the result
print(json.dumps(result, indent=2))
```

#### Training with the SDK

If you've implemented a training class, you can use it programmatically as well:

```python
from cogito.lib.training import Trainer

# Initialize the trainer with your configuration
trainer = Trainer("./cogito.yaml")

# Setup the trainer
trainer.setup()

# Create training parameters
training_params = {
    "dataset_path": "data/training.csv",
    "epochs": 20,
    "learning_rate": 0.001,
    "batch_size": 32
}

# Run training
result = trainer.run(training_params)

# Process the training result
print(f"Training completed with results: {result}")
```

#### Integration Example: Web Application

Here's how you might integrate Cogito into a Flask application:

```python
from flask import Flask, request, jsonify
from cogito.lib.prediction import Predict

app = Flask(__name__)

# Initialize predictor at startup
predictor = Predict("./cogito.yaml")
predictor.setup()

@app.route('/analyze', methods=['POST'])
def analyze():
    data = request.json
    
    try:
        # Use the Cogito predictor
        result = predictor.run(data)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 400

if __name__ == '__main__':
    app.run(debug=True)
```

#### Batch Processing Example

For processing multiple items efficiently:

```python
from cogito.lib.prediction import Predict
import pandas as pd
from tqdm import tqdm

# Initialize predictor
predictor = Predict("./cogito.yaml")
predictor.setup()

# Load data for batch processing
df = pd.read_csv("input_data.csv")

# Process each row
results = []
for _, row in tqdm(df.iterrows(), total=len(df)):
    payload = {
        "input_text": row['text'],
        "threshold": 0.5
    }
    
    # Run prediction and store result
    result = predictor.run(payload)
    results.append(result)

# Create a results dataframe
results_df = pd.DataFrame(results)
results_df.to_csv("prediction_results.csv", index=False)
```

#### Checking Version

You can also check the installed Cogito version programmatically:

```python
from cogito.lib.version import get_version

print(f"Using Cogito version: {get_version()}")
```

By using the SDK interface, you can seamlessly integrate your Cogito models into larger applications, batch processing workflows, or custom environments where a direct API call might not be optimal.

---

## Multi-Model Serving and GPU Sharing

A single cogito application can serve several predictors, each with a fraction of a GPU. Each predictor runs in its own worker process, pinned to the GPU it is placed on and capped to its share of that GPU's memory and compute.

### Index
- [Config v2: Several Predictors](#config-v2-several-predictors)
- [GPU Resources](#gpu-resources)
- [Scheduling: Placing Predictors on GPUs](#scheduling-placing-predictors-on-gpus)
- [MIG: Full Isolation on a MIG Instance](#mig-full-isolation-on-a-mig-instance)
- [Enforcement Modes](#enforcement-modes)
- [Example: Two Predictors Sharing a GPU](#example-two-predictors-sharing-a-gpu)

### Config v2: Several Predictors

Config version 2 replaces the single `predictor` of version 1 with a `predictors` list. Version 1 configs keep working unchanged; version 2 is opt-in: generate one with `cogito-cli init --config-version 2` or write `config_version: 2` yourself.

```yaml
cogito:
  predictors:
  - name: classifier            # unique
    class: classifier:Predictor # module:Class, as predictor in version 1
    route:                      # optional, its path must be unique
      name: Classify
      description: Classify the sentiment of a text
      path: /v1/classify
      tags: [classify]
    threads: 2                  # requests it runs at once (default: server.threads)
    start_timeout: 300          # optional: seconds its worker may take to set up
    resources:
      gpus: 0.5
      gpu_memory: 0.4
      gpu_compute: 50
  server:
    # ... as in version 1
config_version: 2
```

A config with a single predictor and no GPU resources runs it in process, as version 1 does. Several predictors, or any GPU resource, switch to **worker mode**: a gateway process serves one route per predictor and forwards each request to that predictor's worker. Routes, `start_timeout` and the per-predictor `/health-check` response are described in [Health Check Endpoint](#health-check-endpoint).

To run one of the predictors outside the server, name it with `--predictor` in [`cogito-cli predict`](#predict) or `predictor=` in the [Predict Class](#predict-class). A predictor that declares GPU resources only runs under `cogito-cli run`.

### GPU Resources

`resources` declares what a predictor needs from the GPUs. Every field is optional:

| Field | Values | Meaning |
|-------|--------|---------|
| `gpus` | `0` (default), a fraction in `(0, 1]`, or a positive integer | How many GPUs the predictor is placed on. `0` means no GPU constraint: the predictor is not placed and inherits the GPUs of the gateway. A fraction shares one GPU with other predictors; an integer `n` takes `n` whole GPUs. |
| `gpu_memory` | a fraction in `(0, 1]` | The GPU memory (VRAM) cap, as a fraction of the device memory. It becomes a cap in bytes on the smallest device the worker sees (see [GPU Memory Limit](#gpu-memory-limit)). |
| `gpu_compute` | a percentage, `1` to `100` | The share of the GPU's streaming multiprocessors (see [GPU Compute Share](#gpu-compute-share)). |
| `isolation` | `mig` | Full isolation: the predictor runs alone on a whole MIG instance whose share of its GPU is at least `gpus` (see [MIG: Full Isolation on a MIG Instance](#mig-full-isolation-on-a-mig-instance)). |

`gpus` decides where a predictor runs; `gpu_memory` and `gpu_compute` cap it on every GPU it sees, so they also apply with `gpus: 0`. Placing two predictors with `gpus: 0.5` on one GPU does not cap them by itself: set `gpu_memory` and `gpu_compute` too.

### Scheduling: Placing Predictors on GPUs

At startup the gateway lists the GPUs it may use (see [GPU Inventory](#gpu-inventory)) and places every predictor with `gpus > 0` on them (`cogito.scheduler.allocate`). Each worker then starts with `CUDA_VISIBLE_DEVICES` set to its devices.

- A fraction goes to a single GPU: it never spans two. The fractions placed on a GPU add up to at most `1`, computed exactly, so ten predictors of `0.1` fit one GPU.
- An integer takes that many whole GPUs, the free ones with the lowest indices, and nothing else is placed on them.
- Requests are placed whole GPUs first, then fractions, each from largest to smallest, ties in declaration order, so the same config on the same GPUs always gets the same placement.

Two strategies choose the GPU for a fraction:

- **`pack`** (default): the GPU with the least free capacity that still fits it, keeping whole GPUs free for later requests.
- **`spread`**: the GPU with the most free capacity, spreading the predictors across GPUs.

`cogito-cli run` always uses `pack`: the strategy cannot be set in `cogito.yaml`. `spread` is available through the Python API, `allocate(requests, inventory, strategy="spread")`.

When a request does not fit, the application does not start and the error reports the requested and the free capacity, e.g. `Unable to place predictor 'classifier': it requests 0.5 GPU and no device has that much free.` This is also what a predictor with `gpus > 0` gets on a host without GPUs. Placement is a heuristic (bin-packing is NP-hard): a set of requests it rejects may still fit some other placement.

### MIG: Full Isolation on a MIG Instance

On an A100, A30 or H100 the operator can split a GPU into MIG (Multi-Instance GPU) instances, each with its own memory and streaming multiprocessors, so a fault or an out-of-memory error in one instance does not reach the others. Cogito lists the instances it finds through NVML (see [GPU Inventory](#gpu-inventory)) and places predictors on them; it never creates, destroys or reconfigures them. Create them first, e.g. on an A100-40GB:

```bash
sudo nvidia-smi -i 0 -mig 1                       # MIG mode on GPU 0 (idle GPU, may need a reset)
sudo nvidia-smi mig -i 0 -cgi 1g.5gb,3g.20gb -C   # two GPU instances, each with its compute instance
nvidia-smi -L                                     # lists MIG-<uuid> for each instance
```

```yaml
predictors:
  - name: tagger
    class: predict_tagger:Predictor
    resources:
      gpus: 0.1          # fits a 1g.5gb (size ~0.119)
      isolation: mig
  - name: sdxl
    class: predict_sdxl:Predictor
    resources:
      gpus: 0.45         # fits a 3g.20gb (size ~0.488)
      isolation: mig
```

- **Which predictors go to MIG.** A predictor with `isolation: mig`; and, on a host where **every** GPU the gateway sees is in MIG mode, any predictor with `gpus > 0`. On a host with GPUs both in and out of MIG mode, only `isolation: mig` goes to a MIG instance: the other requests are placed on the GPUs out of MIG mode exactly as on a host without MIG. This is narrower than "any predictor on a GPU in MIG mode" on purpose: a mixed host keeps placing its shared and whole-GPU requests as before, and an instance is only taken by a predictor that asked for one or that has nowhere else to run. A GPU in MIG mode never takes a fraction or a whole-GPU request: CUDA cannot run on it as a whole device.
- **Size and fit.** An instance's size is its memory over its GPU's memory (`/resources` shows it as `size`, e.g. about `0.119` for a 1g.5gb and `0.488` for a 3g.20gb of an A100-40GB, since NVML reports slightly less than the nominal memory). A predictor takes the **smallest free instance whose size is at least `gpus`**, ties to the one with fewer GPU slices (a 3g.20gb before a 4g.20gb), then the lowest GPU index and instance ids. An instance is never shared, nor is its GPU instance: compute instances of one GPU instance (`nvidia-smi mig -cci`) share its memory, so a predictor placed on one of them takes them all. MIG requests are placed before the others, from largest to smallest, ties in declaration order.
- **Pinning.** The worker starts with `CUDA_VISIBLE_DEVICES=MIG-<uuid>`, so it sees that instance alone, and without CUDA MPS (`WorkerSpec.mps=False`): its `CUDA_MPS_PIPE_DIRECTORY` and `CUDA_MPS_LOG_DIRECTORY` point to a private, empty directory no MPS daemon serves, so it never joins an MPS daemon the gateway's environment would lead it to. A fatal GPU fault then restarts its worker alone; the predictors on other instances keep serving. NVML Xid events of a GPU only restart the MPS workers on it, never a MIG worker: a MIG worker is restarted by its own CUDA error or exit, alone.
- **Limits.** With `isolation: mig`, `gpus` must be in `(0, 1)` (a CUDA process runs on one MIG instance, and an instance is always smaller than its GPU, so `1` would never fit) and `gpu_compute` is rejected (the instance has its own compute). `gpu_memory` is still accepted, as a fraction of the **instance's** memory, and only caps PyTorch's allocator within the instance, which is itself the hard limit: no degraded-mode warning is logged for it. A predictor with `gpus: 0` is not placed and inherits the gateway's GPUs as usual; with `gpu_memory` or `gpu_compute` it is rejected as soon as **any** GPU it would inherit is in MIG mode (also on a mixed host), since CUDA cannot use such a GPU as a whole device: neither listing it nor capping its whole memory would be right. Give it `gpus > 0` to place it, or drop its caps.
- **Errors.** When no free instance is large enough, the application does not start: `Unable to place predictor 'sdxl' on a MIG instance: it requests 0.6 of a GPU and no free MIG instance is that large.`, followed by the requests and every instance with its profile, memory, size and whether it is free or taken by a predictor. The sizes are rounded down, so asking for the size shown always fits. On a host whose GPUs are all in MIG mode a request of `1` or more is rejected too.

To check the isolation on a real GPU, see [Validating MIG Isolation on a Real GPU](#validating-mig-isolation-on-a-real-gpu).

### Enforcement Modes

How strictly the caps hold depends on the host:

- **CUDA MPS** (recommended when predictors share a GPU): start the MPS control daemon (`nvidia-cuda-mps-control -d`) before cogito. Each worker gets a hard memory cap (`CUDA_MPS_PINNED_DEVICE_MEM_LIMIT`) and its compute share (`CUDA_MPS_ACTIVE_THREAD_PERCENTAGE`, Volta and newer). Isolation is partial: every worker on a GPU shares the MPS server, so a fatal GPU fault in one predictor (e.g. an illegal memory access) can break the others. Cogito then restarts every worker on that GPU together; a worker that exits on its own is restarted with an exponential backoff.
- **Without MPS** (degraded mode): the predictors are still placed, but the compute share is not enforced and the memory cap only applies to PyTorch's allocator (when `torch` is installed). Cogito logs `GPU limits are not enforced: CUDA MPS is not running (degraded mode)` once at startup, naming each affected predictor.
- **MIG** (Multi-Instance GPU): a predictor placed on a MIG instance (see [MIG: Full Isolation on a MIG Instance](#mig-full-isolation-on-a-mig-instance)) has its own memory and compute, enforced by the GPU, and full fault isolation: a fatal fault restarts its worker alone. MPS does not serve it.

On Kubernetes, the NVIDIA device plugin can run the MPS control daemon for you: see [Running Cogito on Kubernetes with the NVIDIA Device Plugin and CUDA MPS](docs/kubernetes-mps.md).

A predictor that runs out of its memory cap gets a `PredictorOutOfMemoryError` (an HTTP 500 that names the predictor and its cap) without affecting the others: see [Degraded Mode and Out-of-Memory Errors](#degraded-mode-and-out-of-memory-errors). To check the caps on your GPU, see [Validating GPU Limits on a Real GPU](#validating-gpu-limits-on-a-real-gpu).

### Example: Two Predictors Sharing a GPU

[`examples/multi-model`](examples/multi-model) serves two predictors on one GPU, each with half of it (`gpus: 0.5`), 40% of its memory and 50% of its compute. Both are toy predictors with no model to download; their responses show the GPU their worker was placed on (`cuda_visible_devices`) and its compute share under MPS (`mps_active_thread_percentage`, empty without MPS).

```bash
pip install "cogito[gpu]"          # NVML, to list the GPUs
nvidia-cuda-mps-control -d         # optional: enforce the caps
cd examples/multi-model
cogito-cli run
```

On a host without an NVIDIA GPU the application stops with the allocation error above; set `gpus: 0` on both predictors to try the example there. With no GPU to cap, `gpu_memory` is ignored with a warning (`No GPU to cap: gpu_memory is ignored`) and `gpu_compute` is not applied, so both predictors run on the CPU.

```bash
curl -s localhost:8000/health-check
# {"status":"OK","predictors":{"classifier":"ready","embedder":"ready"}}

curl -s -X POST localhost:8000/v1/classify \
  -H 'Content-Type: application/json' -d '{"text": "I love this great product"}'
# {..., "result": {"label": "positive", "score": 0.4, "cuda_visible_devices": "0", "mps_active_thread_percentage": "50"}}

curl -s -X POST localhost:8000/v1/embed \
  -H 'Content-Type: application/json' -d '{"text": "hello"}'
# {..., "result": {"embedding": [...], "cuda_visible_devices": "0", "mps_active_thread_percentage": "50"}}
```

---

## Usage Guide: Cogito CLI

The **Cogito CLI** provides several commands to initialize, scaffold, and run your inference-based projects.

## CLI Reference

- [Global Options](#global-options)
- [Commands](#commands)
  - [Initialize](#initialize)
  - [Scaffold](#scaffold)
  - [Run](#run)
  - [Config](#config)
  - [Version](#version)
  - [Train](#train)
  - [Predict](#predict)
  - [Batch](#batch)
  - [Help](#help)
---

### Global Options

These options can be used with any command:

- `-c, --config-path TEXT`: Path to the configuration file (default: ./cogito.yaml)
- `--help`: Show help message and exit

**Examples:**

1. Specify a custom configuration file:
   ```bash
   cogito-cli -c ./configs/my-config.yaml run
   ```

2. Get help for any command:
   ```bash
   cogito-cli init --help
   ```

---

### Initialize

Command: `init`

**Description:** Initialize the project configuration with default or custom settings.

#### Options:

- `-s, --scaffold`: Generate a scaffold prediction class during initialization.
- `-d, --default`: Initialize with default values without prompts.
- `-f, --force`: Force initialization even if a configuration file already exists.

#### Usage:

```bash
cogito-cli [-c config_path] init [OPTIONS]
```

**Examples:**

1. Initialize with prompts in the current directory:
   ```bash
   cogito-cli init
   ```

2. Initialize with default values:
   ```bash
   cogito-cli init --default
   ```

3. Initialize and scaffold prediction classes:
   ```bash
   cogito-cli init --scaffold
   ```

4. Force initialization over existing configuration:
   ```bash
   cogito-cli init --force
   ```

5. Initialize project in a specific directory:
   ```bash
   cogito-cli -c ./my-project/cogito.yaml init
   ```

**Note:** The init command supports the global `-c, --config-path` option to specify where the configuration file should be created.

---

### Scaffold

Command: `scaffold`

**Description:** Generate prediction and/or training class files based on the routes defined in the configuration file (`cogito.yaml`).

#### Options:

- `-f, --force`: Overwrite existing files if they already exist.
- `--predict/--no-predict`: Generate prediction classes (enabled by default).
- `--train/--no-train`: Generate training classes (disabled by default).

#### Usage:

```bash
cogito-cli [-c config_path] scaffold [OPTIONS]
```

**Examples:**

1. Scaffold prediction classes only (default behavior) using configuration in current directory:
   ```bash
   cogito-cli scaffold
   ```

2. Scaffold and overwrite existing files:
   ```bash
   cogito-cli scaffold --force
   ```

3. Scaffold training classes only:
   ```bash
   cogito-cli scaffold --no-predict --train
   ```

4. Scaffold both prediction and training classes:
   ```bash
   cogito-cli scaffold --predict --train
   ```

5. Scaffold using a configuration file in a specific directory:
   ```bash
   cogito-cli -c ./my-project/cogito.yaml scaffold
   ```

**Note:** The scaffold command uses the global `-c, --config-path` option to locate the configuration file that defines the classes to be generated.

---

### Run

Command: `run`

**Description:** Run the cogito application based on the configuration file.

#### Usage:

```bash
cogito-cli [-c config_path] run
```

**Examples:**

1. Run the cogito application using the default configuration file in the current directory:
   ```bash
   cogito-cli run
   ```

2. Run the cogito application using a specific configuration file:
   ```bash
   cogito-cli -c ./examples/cogito.yaml run
   ```

3. Run the cogito application from a specific directory:
   ```bash
   cogito-cli -c ./my-project/cogito.yaml run
   ```

**Behavior:**
- The command will look for the specified configuration file (defaults to ./cogito.yaml if not provided)
- The directory of the configuration file will be added to the Python path
- Errors during initialization or execution will be printed to stderr with a traceback

**Note:** The run command uses the global `-c, --config-path` option to specify the configuration file location.

---

### Config

Command: `config`

**Description:** Manage configuration settings for Cogito projects.

#### Subcommands:

- `version`: Display the current configuration version and check for updates.
- `upgrade`: Upgrade the configuration file to the latest version.

#### Usage:

```bash
cogito-cli [-c config_path] config [SUBCOMMAND] [OPTIONS]
```

#### Subcommand: `version`

**Description:** Show the current configuration version and check if updates are available.

**Usage:**
```bash
cogito-cli [-c config_path] config version
```

**Example:**
```bash
$ cogito-cli config version
Configuration version: 1.0
Server version: 2.1
Latest available config version: 1.2 (upgrade available)
```

#### Subcommand: `upgrade`

**Description:** Upgrade the configuration file to the latest available version.

**Options:**
- `--backup/--no-backup`: Create a backup before upgrading (default: --backup)

**Usage:**
```bash
cogito-cli [-c config_path] config upgrade [OPTIONS]
```

**Examples:**

1. Upgrade configuration with automatic backup:
   ```bash
   cogito-cli config upgrade
   ```

2. Upgrade without creating a backup:
   ```bash
   cogito-cli config upgrade --no-backup
   ```

3. Upgrade a specific configuration file:
   ```bash
   cogito-cli -c ./my-project/cogito.yaml config upgrade
   ```

**Behavior:**
- Checks if an upgrade is available
- Creates a timestamped backup of the original configuration file (unless --no-backup is specified)
- Performs the upgrade
- Saves the upgraded configuration to the original file

**Note:** The config command uses the global `-c, --config-path` option to specify which configuration file to manage.

---

### Version

Command: `version`

**Description:** Show the current version of the Cogito package.

#### Usage:

```bash
cogito-cli version
```

**Example:**

```bash
$ cogito-cli version
Version: 1.2.3
```

**Behavior:**
- Displays the current version of the Cogito package
- This version information comes from the package's `__version__` attribute
- The version command doesn't require or use a configuration file

**Note:** Unlike most other commands, the version command doesn't use the `-c, --config-path` option as it's checking the installed package version, not a specific project.

---

### Train

Command: `train`

**Description:** Run a training process using a Cogito Trainer class defined in your project.

#### Options:

- `--payload TEXT`: Required. JSON payload containing the training data and parameters.

#### Usage:

```bash
cogito-cli [-c config_path] train --payload JSON_STRING
```

**Examples:**

1. Run training with a simple payload:
   ```bash
   cogito-cli train --payload '{"data": [1, 2, 3], "epochs": 10}'
   ```

2. Run training with a specific configuration file:
   ```bash
   cogito-cli -c ./my-project/cogito.yaml train --payload '{"dataset": "images", "batch_size": 32}'
   ```

3. Load payload from a file using command substitution:
   ```bash
   cogito-cli train --payload "$(cat training_config.json)"
   ```

**Behavior:**
- Loads the configuration file specified by `-c` or uses the default path
- Parses the JSON payload provided in the `--payload` option
- Initializes a Trainer instance based on the configuration
- Calls the `setup()` method if available (warns if not implemented)
- Runs the training process via the `run()` method
- Prints the result to stdout
- Handles and reports errors that occur during setup or execution

**Note:** 
- The train command requires a properly configured Cogito project with a trainer class defined
- The payload structure depends on your specific trainer implementation
- Training output will be printed to the console, which you can redirect to a file if needed

---

### Predict

Command: `predict`

**Description:** Run a prediction using a Cogito Predict class defined in your project.

#### Options:

- `--payload TEXT`: Required. JSON payload containing the input data for prediction.
- `--predictor TEXT`: Optional. Name of the predictor to run when the configuration declares several. Defaults to the only predictor when there is one.

#### Usage:

```bash
cogito-cli [-c config_path] predict [--predictor NAME] --payload JSON_STRING
```

**Examples:**

1. Run prediction with a simple payload:
   ```bash
   cogito-cli predict --payload '{"input": "image.jpg"}'
   ```

2. Run prediction with a specific configuration file:
   ```bash
   cogito-cli -c ./my-project/cogito.yaml predict --payload '{"text": "Analyze this sentence"}'
   ```

3. Load payload from a file using command substitution:
   ```bash
   cogito-cli predict --payload "$(cat input_data.json)"
   ```

4. Run one of the predictors of a configuration that declares several:
   ```bash
   cogito-cli predict --predictor sdxl --payload '{"prompt": "a red bicycle"}'
   ```

**Behavior:**
- Loads the configuration file specified by `-c` or uses the default path
- Parses the JSON payload provided in the `--payload` option
- Initializes a Predict instance based on the configuration, for the predictor named by `--predictor` or the only one declared
- Fails, listing the declared names, when the configuration declares several predictors and `--predictor` is missing or unknown
- Fails when the selected predictor declares GPU resources, which only a worker started by `cogito-cli run` applies
- Calls the `setup()` method if available (warns if not implemented)
- Executes the prediction via the `run()` method with the provided payload
- Prints the prediction result to stdout as formatted JSON (with 4-space indentation)
- Handles and reports errors that occur during initialization, setup, or execution

**Note:** 
- The predict command requires a properly configured Cogito project with a predictor class defined
- The payload structure depends on your specific predictor implementation
- The output is formatted as indented JSON for better readability
- To process the output programmatically, you can pipe the result to tools like `jq`

### Batch

Command: `batch`

**Description:** Run a predictor offline over a JSONL file: one prediction payload per input line, one result per output line, in the same order.

#### Options:

- `--input FILE`: Required. JSONL file with one prediction payload (a JSON object) per line. Empty lines are skipped.
- `--output FILE`: Required. JSONL file to write, with one result per input line, in the same order. Overwritten if it exists.
- `--predictor TEXT`: Optional. Name of the predictor to run when the configuration declares several. Defaults to the only predictor when there is one.
- `--batch-size INTEGER`: Optional. Number of input lines passed to each `predict_batch` call. Default: 8.
- `--concurrency INTEGER`: Optional. Maximum number of batches predicted at the same time. Default: 1.

#### Usage:

```bash
cogito-cli [-c config_path] batch --input FILE --output FILE [--predictor NAME] [--batch-size N] [--concurrency N]
```

**Example:**

```bash
printf '%s\n' '{"text": "hello"}' '{"text": "world"}' > in.jsonl
cogito-cli batch --input in.jsonl --output out.jsonl --batch-size 2
cat out.jsonl
# {"status": "ok", "result": {...}}
# {"status": "ok", "result": {...}}
```

**Behavior:**
- Selects the predictor as `predict` does, and fails the same way when the selected predictor declares GPU resources
- Calls the `setup()` method once, before the first batch (warns if not implemented)
- Reads the input file line by line, without loading it whole, in batches of `--batch-size` lines
- Calls the predictor's `predict_batch` once per batch or, without a `predict_batch` override, `predict` once per line
- Predicts up to `--concurrency` batches at a time; a slow batch does not hold back the others, and the output is still written in input order
- Writes `{"status": "ok", "result": ...}` for a line that succeeded and `{"status": "error", "kind": "bad_request" | "internal", "error": {"message": ...}}` for one that failed, as the server's batch responses do
- A line that is not valid JSON or not a valid payload gets a `bad_request` error line; a failed item or batch gets `internal` error lines; the job goes on
- Exits with 1 when the configuration, the predictor's setup or the input/output files fail; failed lines alone do not change the exit code

---

### Help

Command: `help` or `--help`

**Description:** Display help information about Cogito CLI commands and options.

#### Usage:

```bash
cogito-cli help
cogito-cli --help
cogito-cli [COMMAND] --help
```

**Examples:**

1. Display general help information:
   ```bash
   cogito-cli help
   ```

2. Alternative way to display general help:
   ```bash
   cogito-cli --help
   ```

3. Get help for a specific command:
   ```bash
   cogito-cli init --help
   ```

4. Get help for a subcommand:
   ```bash
   cogito-cli config upgrade --help
   ```

**Behavior:**
- Displays a list of available commands when used without arguments
- Shows detailed help information for a specific command when used with a command name
- Shows applicable global options, such as `-c, --config-path`, in command help
- Includes information about available options, arguments, and basic usage examples
- Can be used with any command or subcommand to get context-specific help

**Note:** 
- The help command is one of the most useful tools for learning how to use Cogito CLI
- Using `--help` with any command is a good way to understand its options and usage
- Help output is automatically generated based on the command documentation

---

## Development

This section covers how to set up and work with the Cogito codebase for development purposes.

### Build the local development environment

```sh
make build
```

### Development Environment Commands

The project includes various make targets to simplify development workflows:

#### Environment Setup

- `make build` - Create a virtual environment and install dependencies
- `make build-dev` - Build the development environment with additional dev dependencies
- `make .venv` - Create only the virtual environment
- `make clean` - Remove build artifacts
- `make mr-proper` - Clean the project completely including the virtual environment

#### Code Quality

- `make code-style-check` - Check code style with Black without making changes
- `make code-style-dirty` - Apply Black code formatting without committing changes
- `make pre-commit-install` - Install pre-commit hooks
- `make pre-commit-tests` - Run pre-commit hooks for tests
- `make pre-commit-black` - Run pre-commit hooks for Black formatting

#### Dependencies Management

- `make dependencies-compile` - Compile dependencies to requirements.txt
- `make dependencies-install` - Install the dependencies
- `make dependencies-dev-install` - Install the development dependencies

#### Testing

- `make run-test` - Run the test suite

#### Installation & Publishing

- `make install` - Install the package in development mode
- `make dist` - Build the distribution package
- `make upload` - Upload the distribution to the repository (default: testpypi)
- `make alpha` - Bump the version to alpha
- `make beta` - Bump the version to beta
- `make patch` - Bump the version to patch and update changelog
- `make minor` - Bump the version to minor and update changelog
- `make major` - Bump the version to major and update changelog

#### Git Workflow

- `make git-prune` - Clean up remote tracking branches that no longer exist

### Variables

The following variables can be customized when running make commands:

- `PYTHON_VERSION` - Python version to use (default: 3.10)
- `REPOSITORY` - Repository to upload the package to (default: testpypi)
- `BUMP_INCREMENT` - Version increment for alpha/beta releases (default: MINOR)

Examples:

```sh
# Build with a specific Python version
make build PYTHON_VERSION=3.9

# Upload to PyPI instead of TestPyPI
make upload REPOSITORY=pypi

# Create a major alpha release
make alpha BUMP_INCREMENT=MAJOR
```

For a complete list of available commands, run:

```sh
make help
```

### Versioning Strategy

We use [semantic versioning](https://semver.org/) and a milestone-based approach:

#### Alpha and Beta Releases

For feature development and testing, use alpha and beta releases:

```bash
# Create an alpha release with MINOR version bump
make alpha BUMP_INCREMENT=MINOR

# Create a beta release with PATCH version bump (default)
make beta

# Create a beta release with MAJOR version bump
make beta BUMP_INCREMENT=MAJOR
```

### Building and Publishing

The CI pipeline handles building and publishing, but you can test locally:

```bash
# Build the distribution
make dist

# Upload to TestPyPI (default)
make upload

# Upload to PyPI
make upload REPOSITORY=pypi
```

### Standard API Endpoints

When you deploy a Cogito application as a RESTful API, several standard endpoints are automatically included, regardless of your custom prediction endpoints:

#### Index
- [Health Check Endpoint](#health-check-endpoint)
  - [Kubernetes Integration](#kubernetes-integration)
  - [Using the Readiness File](#using-the-readiness-file)
- [Metrics Endpoint](#metrics-endpoint)
- [Resources Endpoint](#resources-endpoint)
- [Version Endpoint](#version-endpoint)

#### Health Check Endpoint

- **URL**: `/health-check`
- **Method**: `GET`
- **Description**: Verifies that the service is up and ready to serve traffic by checking the `readiness_file` configured in `cogito.yaml` (see [Using the Readiness File](#using-the-readiness-file)).
- **Response when ready** (`200 OK`):
  ```json
  {
    "status": "OK"
  }
  ```
- **Response when not ready** (`503 Service Unavailable`):
  ```json
  {
    "status": "ERROR",
    "message": "Service is not ready"
  }
  ```
- **Worker mode** (a config v2 with several predictors, or with GPU resources): each predictor runs in its own worker process and is served on its own POST route. A single predictor keeps the route it gets in process (its `route`, else `server.route`, else `/v1/predict`). With several, each one is served on its `route.path`, or on `/v1/<name>` when it declares none (`server.route` no longer applies), and routes that a request could match twice (e.g. `/v1/{model}` and `/v1/sdxl`, or `/v1/{model}/predict` and `/v1/sdxl/{action}`) are rejected at startup: a path parameter is taken to match any segment whatever its convertor, and a `{name:path}` parameter everything after it. The gateway imports each predictor module to read the signature of its `predict()`, so keep heavy work (loading weights, initialising CUDA) in `setup()`, which only runs in the worker; workers are spawned, so nothing the gateway initialises leaks into them. A worker may take as long as its `setup()` needs, as in process; set `start_timeout` (seconds) on a predictor to stop the application when its worker is not set up in time (restarts get the same limit). `/health-check` returns `200` only while the readiness file is ready **and** the worker of every predictor is running, so it also returns `503` while a worker restarts. Both responses list the state of each predictor:
  ```json
  {
    "status": "ERROR",
    "message": "Service is not ready",
    "predictors": {"sdxl": "ready", "upscaler": "unavailable"}
  }
  ```
- **Usage**: Commonly used by container orchestration systems (like Kubernetes) for liveness and readiness probes. Note that this endpoint reflects the application's *readiness*, not just process liveness — see the warning under [Kubernetes Integration](#kubernetes-integration) before wiring it to a liveness probe.

##### Kubernetes Integration

The health endpoint can be used to configure Kubernetes probes for proper container lifecycle management:

> **Warning**: The `readiness_file` is only created once the predictor's `setup()` method finishes (see [Using the Readiness File](#using-the-readiness-file)), so `/health-check` reports **readiness**, not process liveness. If your model takes longer to load than `initialDelaySeconds + periodSeconds × failureThreshold` in the example below, Kubernetes will repeatedly restart the container before it ever becomes ready. Prefer a [`startupProbe`](https://kubernetes.io/docs/tasks/configure-pod-container/configure-liveness-readiness-startup-probes/#define-startup-probes) on `/health-check` to cover the loading window, and either point the liveness probe at `/version` (which always returns `200`) or give it a generous `initialDelaySeconds`/`failureThreshold` that accounts for your model's load time.

1. **Liveness Probe**: Determines if the application is running properly. If it fails, Kubernetes will restart the container.

   a) **HTTP Endpoint Method**: Uses the `/health-check` endpoint which checks the `readiness_file` internally:

   ```yaml
   livenessProbe:
   httpGet:
      path: /health-check
      port: 8000
   initialDelaySeconds: 30
   periodSeconds: 10
   timeoutSeconds: 5
   failureThreshold: 3
   ```

   b) **File Content Method**: Checks the `readiness_file`'s content directly. Note this must check the *content*, not just existence — the file is only ever considered ready when it holds exactly `ready`, the same check `/health-check` performs:

   ```yaml
   livenessProbe:
     exec:
       command:
       - grep
       - -qx
       - ready
       - /tmp/cogito-readiness.lock  # Must match readiness_file in cogito.yaml
     initialDelaySeconds: 5
     periodSeconds: 5
   ```

2. **Readiness Probe**: Determines if the container is ready to receive traffic. There are two approaches you can use:

   a) **HTTP Endpoint Method**: Uses the `/health-check` endpoint which checks the `readiness_file` internally:

   ```yaml
   readinessProbe:
     httpGet:
       path: /health-check
       port: 8000
     initialDelaySeconds: 5
     periodSeconds: 5
   ```

   b) **File Content Method**: Checks the `readiness_file`'s content directly (same caveat as above — `test -f` alone is not enough):

   ```yaml
   readinessProbe:
     exec:
       command:
       - grep
       - -qx
       - ready
       - /tmp/cogito-readiness.lock  # Must match readiness_file in cogito.yaml
     initialDelaySeconds: 5
     periodSeconds: 5
   ```

##### Using the Readiness File

The `readiness_file` parameter in your `cogito.yaml` (e.g., `/tmp/cogito-readiness.lock`) provides an additional mechanism to control when your service is considered ready:

**How it works**:
   - Cogito automatically creates this file, with the content `ready`, once your predictor's `setup()` method has finished — i.e. once the model is fully loaded. In worker mode, once the `setup()` of every predictor has finished
   - The file is removed automatically when the application shuts down
   - `GET /health-check` returns `200 OK` while the file exists and contains `ready`, and `503 Service Unavailable` otherwise
   - Kubernetes (or any orchestrator) can check this file's *content* directly (e.g. `grep -qx ready <file>`) or indirectly through the `/health-check` endpoint — a plain existence check (`test -f`) is **not** equivalent and can report ready when `/health-check` correctly reports `503` (e.g. if the file was created with `touch` instead of the expected content)
   - You can also create or remove the file yourself (e.g. to drain traffic from a running instance for maintenance) — just make sure its content is exactly `ready`, since that's what both the health check and the probe examples above validate

**Choosing between methods**:
   - **HTTP endpoint method**: Provides more information (status codes, potential error messages) and follows standard HTTP patterns
   - **File content method**: Slightly more efficient as it doesn't require an HTTP call and works even if the application is temporarily unable to respond to HTTP requests

This approach ensures that traffic is only directed to your service when it's fully ready to handle requests, preventing errors during startup or maintenance periods.

> **Note**: The readiness file is only created inside the application's FastAPI `lifespan`. If you embed the underlying `Application` object without running its `lifespan` (for example, mounting `Application(...).app` into a custom ASGI setup without a lifespan-aware server), `/health-check` will always return `503`.

#### Metrics Endpoint

- **URL**: `/metrics`
- **Method**: `GET`
- **Description**: Exposes Prometheus-compatible metrics about the service's performance and usage.
- **Response**: Plain text in Prometheus exposition format
- **Usage**: Can be scraped by Prometheus to monitor application metrics like request count, latency, and resource usage.
- **GPU gauges**: read from the same NVML read as `/resources` (it needs the `cogito[gpu]` extra), labelled with `device`, the NVML index of the GPU, and, but for the last one, `predictor`:
  - `gpu_allocated_fraction`: the share of the GPU allocated to the predictor, its `resources.gpus` on its device, or `1` on each device of a whole-GPU request. A predictor on a MIG instance has the instance's `size`, labelled with the index of the instance's GPU, and no series when the NVML read does not list its instance. No series for a predictor that is not placed (`gpus: 0`) or that runs in process.
  - `gpu_memory_used_bytes`: the device memory NVML reports for the predictor's process on the GPU.
  - `gpu_utilization_percent`: the percent of time the predictor's process used the GPU's streaming multiprocessors since the previous read, in NVML's latest sample of it. No series when NVML has no sample of the process in that window. NVML may return no samples for an idle predictor, and `/resources` and `/metrics` share the window, so two reads close together can leave the second one without a sample. An absent series therefore proves neither that the predictor was idle nor that the read failed: `0` is exported only when NVML measured it. Dashboards and alerts should not read an absent `gpu_utilization_percent` (e.g. `absent()`) as idle or as down.
  - `gpu_device_utilization_percent`: the utilisation of the whole GPU, every process on it.

  A predictor on a MIG instance is read on its instance's GPU: `gpu_memory_used_bytes` comes from that GPU's process list (an A100 reports it), but NVML reports no utilisation for a GPU in MIG mode, so it has no `gpu_utilization_percent` series and its GPU no `gpu_device_utilization_percent` (both `null` on `/resources`). Some drivers or unprivileged containers also leave the process list of a GPU in MIG mode empty, and then `gpu_memory_used` is `null` too.

  A value that cannot be told has no series, never `0`: a GPU NVML cannot read, a process NVML does not list on the GPU (e.g. under CUDA MPS), a process outside the host's PID namespace, or several predictors in process, which share one process. A scrape waits up to 2 seconds for the NVML read; past that, or when the read fails, it answers without GPU gauges rather than with stale ones. Each application exports only its own predictors. Like `/resources`, keep it off public ingress.

- **Batching histograms**: exported for each predictor that enables batching, labelled with `predictor` (its class name in process, its name in worker mode, as the inference duration histogram):
  - `batch_size`: the requests in each batch the predictor ran, one observation per batch. Buckets `1, 2, 4, 8, 16, 32, 64, 128, 256, 512`.
  - `batch_queue_wait_milliseconds`: how long each batched request waited in the batcher's queue, from its submission to the dispatch of its batch, one observation per request. Buckets `0, 1, 2, 5, 10, 25, 50, 100, 250, 500, 1000, 2500, 5000, 10000`. A request cancelled while queued is not counted. In worker mode the batches are formed inside the worker, which reports each one to the gateway that serves `/metrics`: the wait starts when the worker receives the request, so it leaves out the trip from the gateway.

#### Resources Endpoint

- **URL**: `/resources`
- **Method**: `GET`
- **Description**: Lists the GPUs this process may use with their current memory and utilisation, and, for each predictor, its GPU allocation and the device memory its process uses, all read from NVML. It needs the `cogito[gpu]` extra; on a CPU-only host, or without the extra, `devices` is empty. The GPUs are the ones found at startup, the ones predictors are placed on: a GPU NVML can no longer read stays listed, with `memory.used`, `memory.free` and `utilization` set to `null`. One NVML read runs at a time, shared by every request that comes while it runs (a request that times out or is cancelled leaves it to the next one), and its response is served again for a second, so polling the endpoint, or an NVML call that hangs, never holds more than one thread. Like `/metrics`, it has no authentication and lists GPU UUIDs and process PIDs: keep it off public ingress.
- **Response** (`200 OK`):
  ```json
  {
    "devices": [
      {
        "index": 0,
        "uuid": "GPU-5c3a...",
        "name": "NVIDIA L40S",
        "memory": {"total": 48318382080, "used": 20401094656, "free": 27917287424},
        "utilization": {"gpu": 37, "memory": 12},
        "mig_mode": false,
        "mig_instances": []
      }
    ],
    "predictors": {
      "sdxl": {
        "allocation": {
          "gpus": 0.5,
          "isolation": null,
          "mig_instance": null,
          "devices": [0],
          "cuda_visible_devices": "0",
          "gpu_memory_limit": 24159191040,
          "gpu_compute": 0.5
        },
        "usage": {"pid": 1234, "gpu_memory_used": 9876543210}
      }
    }
  }
  ```
- **MIG**: `mig_mode` tells whether the GPU is in MIG mode, and `mig_instances` lists the MIG instances of a GPU in MIG mode that this process may use: `uuid` (`MIG-…`), `name`, `profile` (e.g. `3g.20gb`), `memory_total` in bytes, `size` (its share of the GPU rounded down to 4 decimals, so a `gpus` of that value always fits it, see [MIG: Full Isolation on a MIG Instance](#mig-full-isolation-on-a-mig-instance)), `gpu_slices`, `compute_slices`, `gpu_instance_id` and `compute_instance_id`. NVML reports no utilisation for a GPU in MIG mode, so its `utilization` is `null`.
- **Allocation**: in worker mode, what the predictor's worker was started with: its `resources.gpus` and `resources.isolation`, `mig_instance` (the UUID of the MIG instance it is pinned to, as its worker was started, even when the NVML read does not list it; else `null`), the devices it sees (the `MIG-…` UUID for a MIG instance), its memory cap in bytes per device and its compute share in (0, 1]. `devices` are NVML indices, the same as `devices[].index` (workers run with `CUDA_DEVICE_ORDER=PCI_BUS_ID`); it is `null` only for a predictor with `gpus: 0` and no `gpu_memory` or `gpu_compute`, which inherits the GPUs of the gateway. With a cap, it lists every GPU it inherits. In process `allocation` is `null`: the predictor uses the GPUs of the process.
- **Usage**: the PID of the predictor's process (its worker, or the gateway in process) and the device memory NVML reports for it, summed over the GPUs it sees. `gpu_memory_used` is never a partial total: it is `null` when one of those GPUs cannot be read or NVML cannot list its processes, when NVML cannot tell the memory of the PID, when NVML does not list the PID (under CUDA MPS, or before the process uses a GPU), and always when cogito runs outside the host's PID namespace (a container without `hostPID`), where its PIDs cannot be matched with the host PIDs NVML reports. Only the predictor's own process counts: GPU work done in its child processes (e.g. a vLLM engine core, `torch.multiprocessing` workers) is not included.

#### Version Endpoint

- **URL**: `/version`
- **Method**: `GET`
- **Description**: Returns the current version of the deployed Cogito application.
- **Response**:
  ```json
  {
    "version": "1.2.3"
  }
  ```
- **Usage**: Helpful for verifying which version is currently deployed, especially in multi-environment setups.

## SDK API Reference

This section documents the core classes and methods available in the Cogito SDK for programmatic integration.

### Index
- [Prediction Module](#prediction-module)
  - [Predict Class](#predict-class)
- [Training Module](#training-module)
  - [Trainer Class](#trainer-class)
- [Version Module](#version-module)
  - [get_version Function](#get_version-function)
- [GPU Module](#gpu-module)
  - [GPU Memory Limit](#gpu-memory-limit)
  - [Degraded Mode and Out-of-Memory Errors](#degraded-mode-and-out-of-memory-errors)
  - [Validating GPU Limits on a Real GPU](#validating-gpu-limits-on-a-real-gpu)
  - [Validating MIG Isolation on a Real GPU](#validating-mig-isolation-on-a-real-gpu)
  - [Benchmarking Predictors Sharing a GPU](#benchmarking-predictors-sharing-a-gpu)

### Prediction Module

The prediction module (`cogito.lib.prediction`) provides functionality for making predictions using your Cogito models programmatically.

#### Predict Class

The `Predict` class is the main interface for making predictions with your models.

**Import**:
```python
from cogito.lib.prediction import Predict
```

**Constructor**:
```python
Predict(config_path: str, predictor: Optional[str] = None)
```
- `config_path`: Path to the cogito.yaml configuration file
- `predictor`: Name of the predictor to run when the configuration declares several (`predictors:` in a `config_version: 2` file). Defaults to the only predictor when there is one.
- Raises: `PredictorSelectionError` if the configuration declares several predictors and none is named, if the name is unknown, or if a name is given for a configuration without named predictors (versions 0 and 1)
- Raises: `WorkerModeRequiredError` if the selected predictor declares GPU resources (`gpus`, `gpu_memory` or `gpu_compute`), which only a worker started by `cogito-cli run` applies

**Methods**:

- `setup()` → `None`
  - Initializes the predictor by calling the setup method of your predictor class
  - This method should be called before making predictions
  - Raises: `NoSetupMethodError` if the predictor class doesn't implement a setup method
  - Raises: `Exception` if any error occurs during setup

- `run(payload_data: dict)` → `dict`
  - Executes a prediction using the provided payload data
  - Parameters:
    - `payload_data`: A dictionary containing the input data for prediction, matching the parameters of your `predict()` method
  - Returns: A dictionary containing the prediction results
  - Raises: `Exception` if any error occurs during prediction

**Example Usage**:
```python
from cogito.lib.prediction import Predict
import json

# Initialize predictor with configuration file
predictor = Predict("./cogito.yaml")

# Set up the predictor (load models, etc.)
predictor.setup()

# Prepare input data
data = {
    "input_text": "Sample text for prediction",
    "threshold": 0.7
}

# Run prediction
try:
    result = predictor.run(data)
    print(json.dumps(result, indent=2))
except Exception as e:
    print(f"Prediction failed: {e}")
```

### Training Module

The training module (`cogito.lib.training`) provides functionality for training models using your Cogito trainers programmatically.

#### Trainer Class

The `Trainer` class is the main interface for training models.

**Import**:
```python
from cogito.lib.training import Trainer
```

**Constructor**:
```python
Trainer(config_path: str)
```
- `config_path`: Path to the cogito.yaml configuration file

**Methods**:

- `setup()` → `None`
  - Initializes the trainer by calling the setup method of your trainer class
  - This method should be called before training
  - Raises: `NoSetupMethodError` if the trainer class doesn't implement a setup method
  - Raises: `Exception` if any error occurs during setup

- `run(payload_data: dict, run_setup: bool = True)` → `dict`
  - Executes the training process using the provided payload data
  - Parameters:
    - `payload_data`: A dictionary containing the training parameters, matching the parameters of your `train()` method
    - `run_setup`: Boolean flag indicating whether to run setup automatically (default: True)
  - Returns: A dictionary containing the training results or metrics
  - Raises: `Exception` if any error occurs during training

**Example Usage**:
```python
from cogito.lib.training import Trainer

# Initialize trainer with configuration file
trainer = Trainer("./cogito.yaml")

# Set up the trainer (initialize resources)
trainer.setup()

# Prepare training parameters
training_params = {
    "dataset_path": "data/training_data.csv",
    "epochs": 20,
    "learning_rate": 0.001,
    "batch_size": 64
}

# Run training
try:
    result = trainer.run(training_params)
    print(f"Training completed with metrics: {result}")
except Exception as e:
    print(f"Training failed: {e}")
```

### Version Module

The version module (`cogito.lib.version`) provides functionality for retrieving the current version of Cogito.

#### get_version Function

The `get_version` function returns the current version of the Cogito package.

**Import**:
```python
from cogito.lib.version import get_version
```

**Signature**:
```python
get_version() -> str
```
- Returns: A string containing the current version of Cogito

**Example Usage**:
```python
from cogito.lib.version import get_version

version = get_version()
print(f"Using Cogito version: {version}")
```

This allows you to programmatically check which version of Cogito is being used in your application, which can be helpful for debugging or ensuring compatibility.

### GPU Module

The GPU module (`cogito.gpu`) lists the GPUs of the host, and caps the GPU memory (VRAM) a predictor worker can allocate and its share of the GPU's compute.

#### GPU Inventory

`cogito.gpu.gpu_inventory()` lists the GPUs the process may use through NVML. It needs the optional `gpu` extra, which installs NVIDIA's NVML bindings (`nvidia-ml-py`, the `pynvml` module):

```bash
pip install "cogito[gpu]"
```

```python
from cogito.gpu import gpu_inventory

inventory = gpu_inventory()
for device in inventory.devices:
    print(device.index, device.uuid, device.name, device.total_memory)
```

The result is a plain dataclass, `GPUInventory`, whose `devices` is a tuple of `GPUDevice(index, uuid, name, total_memory, mig_mode)`. `index` is the NVML index, which follows PCI bus order, `uuid` is the one `nvidia-smi -L` shows (`GPU-…`), `total_memory` is in bytes and `mig_mode` tells whether the GPU is in MIG mode.

Its `mig_devices` is a tuple of `MIGDevice`, one per MIG instance of the GPUs in MIG mode, by GPU and instance index: `parent_index` and `parent_uuid` (its GPU), `uuid` (`MIG-…`, as `nvidia-smi -L` shows it), `name`, `profile` (e.g. `1g.5gb`), `total_memory` and `parent_total_memory` in bytes, `gpu_slices`, `compute_slices`, `gpu_instance_id`, `compute_instance_id`, and the property `size`, its memory over its GPU's. They are the instances the operator created: cogito only reads them. A GPU without MIG support is listed with `mig_mode` false; an instance NVML cannot read is left out with a warning.

It never raises. Without the `gpu` extra, without an NVIDIA driver, or when NVML cannot count the GPUs, the inventory is empty, as on a CPU-only host. A single GPU that NVML cannot read (no permission for this process, or fallen off the bus) is left out with a warning; the others are kept with their index.

NVML sees every GPU of the host, so the inventory is filtered with `CUDA_VISIBLE_DEVICES`. You can pass it as an argument; by default it is read from the environment.

- Unset: every GPU.
- `""`: none.
- Otherwise its entries, in order. An entry is an index (ASCII digits) or a UUID prefix (`GPU-8f3a`). As in CUDA, the list ends at the first invalid entry: an empty one, a negative index, or one that names no GPU. It also ends at an ambiguous UUID prefix or a GPU already listed; CUDA does not document these cases, so the inventory neither guesses nor counts a GPU twice. A GPU in MIG mode brings its MIG instances along. An entry can also be the full UUID of a MIG instance (`MIG-…`, as a Kubernetes node hands a container one instance): that instance is listed with its GPU, and the GPU's other instances are not. A MIG entry that names no instance NVML lists, or one already listed, ends the list as well. Except for an empty entry or a negative index, the entry that ends the list is logged as a warning, together with the entries it drops.

Indices are NVML indices. They are the CUDA ordinals only under `CUDA_DEVICE_ORDER=PCI_BUS_ID`, which every worker is given; give it to the gateway as well when its `CUDA_VISIBLE_DEVICES` lists indices. Without it, a warning is logged for each index read.

#### CUDA MPS Detection

Both limits are enforced best through a CUDA MPS control daemon. `WorkerSpec.mps` says whether one serves the worker: leave it as `None` (the default) and cogito detects it with `cogito.gpu.mps_running()`, or set `True`/`False` to skip the detection.

The control daemon listens on the `control` pipe of its pipe directory: `CUDA_MPS_PIPE_DIRECTORY` (the one in the worker's `WorkerSpec.env`, or else the one cogito inherits), or `/tmp/nvidia-mps` when it is unset. MPS counts as running when that pipe exists; cogito never opens it. A pipe left behind by a daemon that was killed still counts as running. The detection only runs for workers with a memory limit or a compute share.

#### GPU Memory Limit

A worker gets its cap, in bytes per visible device, from `WorkerSpec.gpu_memory_limit`. How strictly it is enforced depends on whether a CUDA MPS control daemon serves the worker (`WorkerSpec.mps`):

| | With CUDA MPS | Without CUDA MPS |
|---|---|---|
| Mechanism | `CUDA_MPS_PINNED_DEVICE_MEM_LIMIT`, set in the worker's environment (e.g. `0=4096MB`) | `torch.cuda.set_per_process_memory_fraction` only |
| Applies to | Every library in the worker: PyTorch, cuDNN, TensorRT, JAX, custom kernels | PyTorch's caching allocator only |
| Kind of limit | Hard: the driver fails an allocation beyond the cap, in that worker only | Soft: other libraries can still allocate past it |

In both cases the worker calls `cogito.gpu.apply_memory_limit()` before loading the predictor. When `torch` is installed, it caps PyTorch's allocator at the same number of bytes, so PyTorch fails early with a clear out-of-memory error. Without `torch` it does nothing: cogito does not depend on it. A predictor running in-process can call it at the top of `setup()`:

```python
from cogito.gpu import apply_memory_limit

apply_memory_limit(8 * 1024**3)  # 8 GiB on each visible device
```

`CUDA_MPS_PINNED_DEVICE_MEM_LIMIT` can only lower the limit set by the MPS control daemon, never raise it. Its devices are named by their ordinal inside the worker (`0`, `1`, … in `CUDA_VISIBLE_DEVICES` order), not by the physical index: an entry for a device the worker cannot see makes the driver drop every limit, so every device listed in `CUDA_VISIBLE_DEVICES` must exist. When the worker does not set `CUDA_VISIBLE_DEVICES`, the cap follows the one it inherits; with none at all, the number of visible GPUs is unknown, so no MPS cap is set and a warning is logged.

Other frameworks have their own setting, passed through `WorkerSpec.env`. For example, JAX preallocates a fraction of the device memory, set with `XLA_PYTHON_CLIENT_MEM_FRACTION` (e.g. `"0.5"`); cogito does not set it for you.

#### GPU Compute Share

A worker gets its share of each visible GPU's streaming multiprocessors from `WorkerSpec.gpu_compute`, a fraction in `(0, 1]`. With CUDA MPS, cogito starts the worker with `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE` set to that share as a whole percentage, rounded half up and never below 1 (e.g. `0.25` → `25`). Without MPS nothing enforces it, and the variable is not set.

`CUDA_MPS_ACTIVE_THREAD_PERCENTAGE` applies to Volta and newer GPUs, and can only lower the default set by the MPS control daemon, never raise it. It is not set for a worker that hides every GPU (`CUDA_VISIBLE_DEVICES=""`), and a value in `WorkerSpec.env` is kept as is.

#### Degraded Mode and Out-of-Memory Errors

When a worker has a memory cap or a compute share but no CUDA MPS daemon serves it (not detected, or `WorkerSpec.mps=False`), its limits are only partly enforced: the compute share not at all, the memory cap only in PyTorch's allocator. `WorkerSupervisor.start()` then logs a single warning, `GPU limits are not enforced: CUDA MPS is not running (degraded mode)`, whose `predictors` field names each affected predictor and what is not enforced. Restarts do not repeat it. Workers that hide every GPU are left out.

A CUDA out-of-memory error in a worker (any torch `OutOfMemoryError`, or an error with a line of its message starting with `CUDA out of memory` or `CUDA error: out of memory`, maybe after an exception name such as `RuntimeError: `, as when the MPS cap stops an allocation outside PyTorch) names the predictor and its cap. An error raised from one (`raise ... from oom`) counts as one too, and so does one raised while handling it whose message quotes its whole message (`raise RuntimeError(f"inference failed: {oom}")`, not suppressed with `from None`), unless a fatal CUDA error comes after it in the chain; any other error only raised while handling one (e.g. in a fallback) does not, nor does a message that only quotes those words further into a line:

- In `predict()`, the gateway raises `PredictorOutOfMemoryError`, a `WorkerPredictionError` with `gpu_memory_limit`, e.g. `Predictor sdxl ran out of GPU memory (cap: 4096MB per device): CUDA out of memory. …`. The application answers it with a 500 and that message as `detail`.
- While loading or in `setup()`, the `WorkerStartError` detail reads `out of GPU memory (cap: 4096MB per device): <traceback>`.

`cogito.gpu.is_cuda_out_of_memory()` makes that check without importing torch.

#### Validating GPU Limits on a Real GPU

`scripts/validate_gpu_limits.py` checks these limits on a host with an NVIDIA GPU (Volta or newer), CUDA and `torch`, from a checkout with cogito installed (`pip install -e .`). Run it once without CUDA MPS and once with it:

```bash
python scripts/validate_gpu_limits.py          # degraded mode: soft memory cap, warning logged
nvidia-cuda-mps-control -d                     # start the MPS control daemon
python scripts/validate_gpu_limits.py          # hard memory cap and compute share
echo quit | nvidia-cuda-mps-control            # stop it
```

It starts two workers per check and prints a JSON report: a worker capped with `--cap-mb` (2048 by default) gets a `PredictorOutOfMemoryError` beyond its cap while its uncapped sibling keeps allocating; with MPS the cap still holds after the predictor lifts PyTorch's own cap, and a worker with a `0.25` compute share is clearly slower at a matmul than one with the whole GPU: the median of 5 interleaved measurements is at most `0.75` of it. Not `0.25`, because a power- or clock-bound GPU runs fewer SMs faster (an L4 measured `0.45`). It exits with 1 if a check fails. It tests a single GPU, `--device` (an index or a UUID as `nvidia-smi` names it, `0` by default), and overrides `CUDA_VISIBLE_DEVICES` with it.

#### Validating MIG Isolation on a Real GPU

`scripts/validate_mig_isolation.py` checks MIG placement on a host with a GPU that supports MIG (A100, A30, H100), CUDA and `torch`, from a checkout with cogito installed (`pip install -e ".[gpu]"`), once the operator has created at least two MIG GPU instances on the same GPU:

```bash
sudo nvidia-smi -i 0 -mig 1                          # MIG mode on GPU 0 (reset the GPU if it asks)
sudo nvidia-smi mig -i 0 -cgi 1g.5gb,3g.20gb -C      # two instances on an A100-40GB
python scripts/validate_mig_isolation.py
```

It places two predictors with `isolation: mig` through the gateway's own `build_worker_specs`, `faulty` on the smallest instance of a GPU and `sibling` on the next one of the same GPU, and prints a JSON report. It checks that the instances are listed in the inventory and on `/resources`, that the two predictors are on the same physical GPU in different GPU instances (isolation between GPUs would prove nothing), that each worker runs with `CUDA_VISIBLE_DEVICES=MIG-<uuid>` of its own instance and without CUDA MPS, and that a real illegal memory access in `faulty` fails its request with a `GPUFaultError` and restarts its worker, while `sibling` keeps serving on the same process with the tensor it allocated at setup intact. It exits with 1 if a check fails.

#### Validating MPS Fault Recovery on a Real GPU

`scripts/validate_mps_fault_recovery.py` checks that a fatal fault under CUDA MPS restarts every worker on the GPU, on a host with an NVIDIA GPU (Volta or newer), CUDA and `torch`, from a checkout with cogito installed (`pip install -e ".[gpu]"`):

```bash
nvidia-cuda-mps-control -d                     # start the MPS control daemon
python scripts/validate_mps_fault_recovery.py
echo quit | nvidia-cuda-mps-control            # stop it
```

It places two predictors on the first GPU it may use (`gpus: 0.5`, `gpu_memory: 0.4`, `gpu_compute: 50`) through the gateway's own `build_worker_specs` and prints a JSON report. It keeps `CUDA_VISIBLE_DEVICES`, so set it to choose the GPU the fault is injected on: every MPS client on that GPU is affected. It checks that both workers are clients of the same live MPS server with their memory cap and compute share, that a real illegal memory access in `faulty`, made once `sibling` has started a long request on the GPU, fails `faulty`'s request with a `GPUFaultError` and `sibling`'s request with an error instead of a hang, that both workers are restarted on new processes while the supervisor reports not ready, that the fault is counted once, and that both predictors serve again. It exits with 1 if a check fails.

#### Benchmarking Predictors Sharing a GPU

`scripts/benchmark_gpu_sharing.py` measures what sharing costs: 2 and 3 predictors on one GPU against each of them alone on it, on the same host. It needs an NVIDIA GPU, CUDA, `torch` and `torchvision`, and a checkout with cogito installed (`pip install -e ".[gpu]"`). The predictors are torchvision models (`resnet50`, `vit_b_16`, `convnext_tiny`) in fp16 with random weights, so nothing is downloaded:

```bash
python scripts/benchmark_gpu_sharing.py > no-mps.json   # without CUDA MPS
nvidia-cuda-mps-control -d                              # start the MPS control daemon
python scripts/benchmark_gpu_sharing.py > mps.json      # with CUDA MPS
echo quit | nvidia-cuda-mps-control                     # stop it
python scripts/benchmark_gpu_sharing.py --table no-mps.json mps.json
```

Each scenario starts `cogito-cli run` with its own config v2 and loads every predictor's route at once, at a fixed concurrency: `dedicated-<model>` (the whole GPU, the baseline), `shared-2` (`gpus: 0.5`, `gpu_memory: 0.4`, `gpu_compute: 50`), `shared-3` (`gpus: 0.33`, `gpu_memory: 0.3`, `gpu_compute: 33`) and `overshoot`, `shared-3` while one request makes `resnet50` allocate beyond its cap: it must get a 500 naming the predictor and its cap while the others keep answering. Scenarios run `--repeats` times (3 by default), interleaved, and the report takes the medians: latency p50/p95/p99, requests per second, the ratios to the dedicated baseline and the peak GPU memory. `--table` renders the reports as markdown. Only requests that finish within the measured seconds count. A scenario that fails to run is recorded and the others go on. It exits with 1 if a scenario fails to run, a request fails outside the induced OOM, a worker restarts, or an overshoot check fails.
