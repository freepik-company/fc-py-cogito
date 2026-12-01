# Running Cogito on Kubernetes with the NVIDIA Device Plugin and CUDA MPS

This guide covers the Kubernetes side of the [Enforcement Modes](../README.md#enforcement-modes) described in the README: how to let several cogito predictors, or several cogito pods, share one GPU under CUDA MPS using the [NVIDIA device plugin](https://github.com/NVIDIA/k8s-device-plugin). What a predictor declares in `resources` is described in [GPU Resources](../README.md#gpu-resources).

The device plugin behaviour described here is the one of its release `v0.20.2`. The plugin marks its MPS support as experimental.

## Index
- [How the Pieces Fit](#how-the-pieces-fit)
- [Configuring the Device Plugin for MPS](#configuring-the-device-plugin-for-mps)
- [Requests and Limits](#requests-and-limits)
- [Pattern A: One Predictor per Pod](#pattern-a-one-predictor-per-pod)
- [Pattern B: Several Predictors in One Pod](#pattern-b-several-predictors-in-one-pod)
- [Checking that a Pod Runs Under MPS](#checking-that-a-pod-runs-under-mps)
- [MPS vs Time-Slicing vs MIG](#mps-vs-time-slicing-vs-mig)
- [Caveats](#caveats)

## How the Pieces Fit

With MPS sharing enabled, the device plugin:

- advertises every GPU of the node as `replicas` units of `nvidia.com/gpu` (or `nvidia.com/gpu.shared` with `renameByDefault: true`);
- runs an MPS control daemon (the `mps-control-daemon` DaemonSet) that sets, for **each MPS client process**, a default pinned memory limit of `total memory / replicas` and a default active thread percentage of `100 / replicas`;
- injects `CUDA_MPS_PIPE_DIRECTORY` into every container that gets one of those units, and mounts the daemon's pipe directory and its `/dev/shm` into it.

Cogito detects MPS by looking for the daemon's `control` pipe (a FIFO or a socket) in `CUDA_MPS_PIPE_DIRECTORY` (see [CUDA MPS Detection](../README.md#cuda-mps-detection)), so a pod that gets an MPS unit is detected as running under MPS with no extra configuration.

Both MPS limits apply **per client process, not per pod**. A cogito pod in [worker mode](../README.md#config-v2-several-predictors) runs one process per predictor, and each one is a separate MPS client: each worker gets its own `total / replicas` memory and `100 / replicas` compute, so a pod with several predictors can use more than its one unit. The `gpu_memory` and `gpu_compute` a predictor declares become per-worker MPS limits (`CUDA_MPS_PINNED_DEVICE_MEM_LIMIT`, `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE`), and a client limit can only **lower** the daemon's: when the daemon's value is lower, the daemon's value wins.

## Configuring the Device Plugin for MPS

MPS sharing is set in the plugin's configuration file. `replicas` must be at least `2`, the same sharing applies to every GPU of the node, and only whole GPUs (`nvidia.com/gpu`) can be shared; MPS is not supported on GPUs with MIG enabled.

```yaml
# mps-config.yaml
version: v1
sharing:
  mps:
    resources:
    - name: nvidia.com/gpu
      replicas: 2
```

Install the plugin with Helm, with GPU Feature Discovery enabled: it labels the nodes whose GPUs are configured for MPS with `nvidia.com/mps.capable=true`, and the MPS control daemon only runs on nodes with that label.

```bash
helm repo add nvdp https://nvidia.github.io/k8s-device-plugin
helm repo update
helm upgrade -i nvdp nvdp/nvidia-device-plugin \
  --version=0.20.2 \
  --namespace nvidia-device-plugin \
  --create-namespace \
  --set gfd.enabled=true \
  --set config.default=mps \
  --set-file config.map.mps=mps-config.yaml
```

To use MPS only on some nodes, add more named configs to `config.map` and select one per node with the `nvidia.com/device-plugin.config=<name>` label (see [Updating Per-Node Configuration With a Node Label](https://github.com/NVIDIA/k8s-device-plugin#updating-per-node-configuration-with-a-node-label)).

Check the node:

```bash
kubectl get node <node> -L nvidia.com/mps.capable,nvidia.com/gpu.sharing-strategy
# ... nvidia.com/mps.capable=true, nvidia.com/gpu.sharing-strategy=mps
kubectl describe node <node> | grep nvidia.com/gpu
#   nvidia.com/gpu: 2     (one GPU, replicas: 2)
kubectl get pods -n nvidia-device-plugin
# an nvdp-nvidia-device-plugin-mps-control-daemon-* pod runs on the node
```

## Requests and Limits

- Request **one** unit per container: `nvidia.com/gpu: 1` in `limits` (Kubernetes sets the request equal to the limit for extended resources). Under MPS the plugin rejects a request for more than one unit by default (`failRequestsGreaterThanOne`): the pod fails with `UnexpectedAdmissionError`. A request for `2` would not give a bigger share anyway, only access to the same GPU.
- One unit is one GPU as seen by cogito: the container sees a single whole GPU, and cogito's `gpus`, `gpu_memory` and `gpu_compute` refer to that whole GPU, not to the unit. `gpus` and `gpu_memory` are fractions (`gpu_memory: 0.5` is half of the GPU's memory) and `gpu_compute` is a whole percentage (`gpu_compute: 50` is half of its streaming multiprocessors). With `replicas: 2`, a unit is `gpu_memory: 0.5` and `gpu_compute: 50`.
- A predictor with `gpus` greater than `1` cannot be placed in a pod that has one unit: use a node without sharing for it.
- Install the `gpu` extra in the image (`pip install "cogito[gpu]"`). Without NVML cogito sees no GPU: a predictor with `gpus > 0` cannot be placed, and `gpu_memory` is ignored with a warning (`No GPU to cap: gpu_memory is ignored`).

## Pattern A: One Predictor per Pod

The simplest setup: every pod serves one predictor and takes one unit, and the plugin's daemon enforces the share. With `replicas: 2`, each pod gets at most half of the memory and half of the streaming multiprocessors of the GPU.

Keep the predictor without `resources` (or with a version 1 config): a single predictor without GPU resources runs in process, as one MPS client with the daemon's limits. To cap it below its unit, give it `gpus: 1` and a `gpu_memory` (a fraction) lower than `1 / replicas` or a `gpu_compute` (a whole percentage, `1` to `100`) lower than `100 / replicas`; with `replicas: 2`, below `0.5` and `50`. A higher value has no effect, because the daemon's lower limit wins.

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: sdxl
spec:
  replicas: 2
  selector:
    matchLabels:
      app: sdxl
  template:
    metadata:
      labels:
        app: sdxl
    spec:
      containers:
      - name: cogito
        image: registry.example.com/sdxl:1.0.0  # your image, with cogito[gpu] installed
        command: ["cogito-cli", "run"]
        ports:
        - containerPort: 8000
        resources:
          limits:
            nvidia.com/gpu: 1   # one MPS unit
        startupProbe:
          httpGet:
            path: /health-check
            port: 8000
          periodSeconds: 10
          failureThreshold: 60  # covers up to 10 minutes of model loading
        readinessProbe:
          httpGet:
            path: /health-check
            port: 8000
          periodSeconds: 5
        livenessProbe:
          httpGet:
            path: /version
            port: 8000
          periodSeconds: 10
```

The probes follow [Kubernetes Integration](../README.md#kubernetes-integration): `/health-check` reports readiness, so it covers the loading window through a `startupProbe`, and the liveness probe points at `/version`.

## Pattern B: Several Predictors in One Pod

A config version 2 with several predictors runs each one in its own worker process (see [Multi-Model Serving and GPU Sharing](../README.md#multi-model-serving-and-gpu-sharing)). In a pod with one MPS unit:

- Each worker is an MPS client, capped by the daemon at `1 / replicas` of the memory and `100 / replicas` percent of the compute.
- Each worker is also capped by its own `gpu_memory` (a fraction of the GPU memory) and `gpu_compute` (a whole percentage, `1` to `100`), which cogito passes to MPS. A `gpu_memory` above `1 / replicas` or a `gpu_compute` above `100 / replicas` is lowered to the daemon's; with `replicas: 2`, `0.5` and `50`.
- Nothing caps the pod as a whole: two workers can use twice its unit. To keep the pod within its unit, make the `gpu_memory` of its predictors add up to at most `1 / replicas`, and their `gpu_compute` to at most `100 / replicas` (compute above that is not an error, only contention with the other pods on the GPU).

A fraction of `gpus` controls placement, not enforcement: it places the predictor on the pod's GPU next to the others (two `gpus: 0.5` share its one GPU). The MPS caps come from `gpu_memory` and `gpu_compute`, also with `gpus: 0`. Cogito passes the memory cap to MPS as one entry per GPU in the worker's `CUDA_VISIBLE_DEVICES`, and sets that variable itself for every worker with a cap: the GPU it is placed on or, with `gpus: 0`, every GPU the pod sees. It needs NVML to list them (the `cogito[gpu]` extra); the device plugin sets `NVIDIA_VISIBLE_DEVICES`, not `CUDA_VISIBLE_DEVICES`. A worker left without `CUDA_VISIBLE_DEVICES` gets no MPS memory limit from cogito for its predictor, but the daemon's default limit of `total / replicas` still applies to it.

With `replicas: 2`, to serve [`examples/multi-model`](../examples/multi-model) within the pod's half of the GPU, change only the `resources` of its two predictors in `examples/multi-model/cogito.yaml` (the rest of the file stays as it is):

```yaml
    resources:           # classifier
      gpus: 0.5
      gpu_memory: 0.25   # 0.25 + 0.25 <= 1 / replicas = 0.5
      gpu_compute: 25    # 25 + 25 <= 100 / replicas = 50
```

```yaml
    resources:           # embedder
      gpus: 0.5
      gpu_memory: 0.25
      gpu_compute: 25
```

The Deployment is the one of Pattern A, with this project in the image. A fatal GPU fault in one worker can break every MPS client on that GPU, including the workers of other pods: cogito restarts the workers of its own pod on that GPU together (see [Enforcement Modes](../README.md#enforcement-modes)), but the other pods are on their own.

## Checking that a Pod Runs Under MPS

Two different things to check: that cogito **detects** the MPS daemon, and that the caps it asks for are **applied**.

**Detection.** Cogito treats MPS as running when `$CUDA_MPS_PIPE_DIRECTORY/control` exists and is a FIFO or a socket:

```bash
kubectl exec <pod> -- sh -c 'echo "$CUDA_MPS_PIPE_DIRECTORY"; ls -l "$CUDA_MPS_PIPE_DIRECTORY/control"'
# the directory is set and "control" is a pipe ("p") or a socket ("s")
```

A pipe left behind by a daemon that was killed still counts, so this shows that cogito will pass the caps to MPS, not that a daemon enforces them.

**The degraded-mode warning.** `GPU limits are not enforced: CUDA MPS is not running (degraded mode)` in the pod's logs means at least one predictor's caps are not enforced: fix that first. Its absence proves nothing by itself: it is also absent when no predictor declares `gpu_memory` or `gpu_compute`, or when the workers hide every GPU.

```bash
kubectl logs <pod> | grep 'GPU limits are not enforced'
```

**The caps each worker was started with.** `/resources` lists, per predictor, the devices it was placed on and the caps cogito computed (`gpu_memory_limit` in bytes, `gpu_compute` in `(0, 1]`):

```bash
kubectl port-forward <pod> 8000:8000 &
curl -s localhost:8000/resources
```

With [`examples/multi-model`](../examples/multi-model), each response also shows the worker's own environment: `cuda_visible_devices`, which must not be empty for the MPS memory cap to be set, and `mps_active_thread_percentage`, set to the predictor's `gpu_compute` under MPS and empty otherwise. These are what cogito asked for; the daemon still applies the lower of its own limit and that value.

**Whether the caps hold.** Only an allocation or a load that hits them shows it. [`scripts/validate_gpu_limits.py`](../scripts/validate_gpu_limits.py) does that (see [Validating GPU Limits on a Real GPU](../README.md#validating-gpu-limits-on-a-real-gpu)): run it in a pod that gets one MPS unit, from an image with a cogito checkout and `torch`. Every worker it starts is also capped by the daemon at the unit's share, which changes how to read its report:

- `"mps": true` in the JSON report only says that MPS was **detected**. Without MPS the script runs in degraded mode, can print `PASS` and skips the compute check altogether (the report has no `compute` section).
- The memory checks (`memory.checks`) hold on any MPS node, as long as `--cap-mb` is sized for the unit: the script's uncapped worker allocates one and a half times `--cap-mb`, which must fit in `total / replicas`.
- The compute check compares a worker with a `0.25` share against one that asks for the whole GPU (`1.0`), which the daemon holds to `100 / replicas`, and requires the first to be at most `0.75` as fast. That comparison is only meaningful with `replicas: 2` (25% against 50%): use `replicas: 2` to check compute. With `replicas: 3` it is 25% against about 33%, a nominal ratio right at the `0.75` threshold, so ordinary variation in performance (a power- or clock-bound GPU runs a smaller share relatively faster) can turn the verdict either way. With `replicas: 4` or more, both workers have the same ceiling and the ratio is expected to be close to `1`.

A failed compute comparison makes the script print `FAIL` and exit with `1`, but with `replicas: 3` or more that does not show that MPS is broken. On those nodes, judge the run by `"mps": true` together with `memory.checks`, not by the final `PASS` or `FAIL`.

## MPS vs Time-Slicing vs MIG

| | MPS (device plugin `sharing.mps`) | Time-slicing (`sharing.timeSlicing`) | MIG |
|---|---|---|---|
| How the GPU is shared | Space partitioning: clients run at the same time on a share of the SMs | Clients take turns on the whole GPU | Hardware partitions, each with its own memory and SMs |
| Memory limit | Hard, per client process: `total / replicas` by default, lowered by cogito's `gpu_memory` | None: every pod sees and can take the whole memory | Hard, the size of the instance |
| Compute limit | Per client process: `100 / replicas` percent of the SMs by default, lowered by cogito's `gpu_compute` (Volta and newer) | None: equal time slices | The instance's SMs |
| Fault isolation | Partial: a fatal fault in one client can break every client on the GPU | None: all pods share one fault domain | Full |
| What cogito does | Detects MPS and passes each predictor's caps to it | Runs in [degraded mode](../README.md#degraded-mode-and-out-of-memory-errors): logs `GPU limits are not enforced: CUDA MPS is not running (degraded mode)`, caps only PyTorch's allocator and not the compute | Placement on MIG instances is not supported: cogito does not list them (see [GPU Inventory](../README.md#gpu-inventory)) |

Time-slicing and MPS are mutually exclusive on a node, and the device plugin does not support MPS on GPUs with MIG enabled.

## Caveats

- **`/resources` memory usage.** Under MPS, NVML does not list the predictors' processes, so `usage.gpu_memory_used` in [`/resources`](../README.md#resources-endpoint) is `null`; it is also `null` in any container without `hostPID`. The `allocation` part is still reported.
- **`/dev/shm` comes from the plugin.** The plugin mounts the MPS daemon's `/dev/shm` into the container: MPS clients use it to talk to the daemon. Leave that mount in place rather than mounting another volume on `/dev/shm`.
- **Limits only go down.** Neither cogito nor a container environment variable can give a client more than the daemon's `1 / replicas`. To give a predictor more of the GPU, lower `replicas` on its nodes or use a node without sharing.
- **Experimental.** The device plugin documents MPS sharing as experimental since `v0.15.0`.
