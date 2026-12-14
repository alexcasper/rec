# Running lane workloads on tintangel — jobs, images, quotas (ops branch)

Copy-paste templates for the `ops` namespace. Replace `<lane>` with your lane name.

## 0. Rules of thumb

- **Pull images as `localhost:5000/<lane>/<image>:<tag>`** (the node mirror routes to the fleet registry).
  Never pull by the push address `192.168.49.178:30500/...` — pods can't reach it (seen: `inspect2` ImagePullBackOff).
- **Every container gets sane resources** (the LimitRange defaults you if you omit them: requests 100m/256Mi,
  limit 2 CPU/2Gi). Memory requests are the scarce resource fleet-wide — request what the job actually uses steady.
- **Jobs: set `ttlSecondsAfterFinished`** (e.g. 3600) so finished pods don't squat the namespace's pod count.
- **Standing workloads you aren't using right now: scale to 0** (`kubectl -n ops scale deploy <name> --replicas=0`).
  Quota counts running requests; a scaled-to-zero deployment costs nothing and comes back in seconds.
- Storage: PVCs default to `dawn-nfs` (on dawn, RWX, survives rescheduling). Belt-local scratch: `storageClassName: local-path`.

## 1. Burst job (one-shot, CronJob-friendly)

```yaml
apiVersion: batch/v1
kind: Job
metadata: {name: <lane>-task, labels: {fleet.io/lane: <lane>}}
spec:
  ttlSecondsAfterFinished: 3600
  backoffLimit: 1
  template:
    metadata: {labels: {fleet.io/lane: <lane>}}
    spec:
      restartPolicy: Never
      securityContext: {runAsNonRoot: true, runAsUser: 65534, runAsGroup: 65534, fsGroup: 65534,
                        seccompProfile: {type: RuntimeDefault}}
      containers:
      - name: main
        image: localhost:5000/<lane>/<image>:<tag>
        command: ["/bin/sh", "-c", "echo working && ./run.sh"]
        resources:
          requests: {cpu: "500m", memory: 512Mi}     # honest steady numbers, please
          limits: {cpu: "4", memory: 3Gi}
        securityContext: {allowPrivilegeEscalation: false, capabilities: {drop: [ALL]}}
        volumeMounts: [{name: results, mountPath: /results}]
      volumes:
      - name: results
        persistentVolumeClaim: {claimName: <lane>-results}   # create once, RWX, shared between jobs
```

Apply/monitor/delete: `kubectl -n ops apply -f job.yaml && kubectl -n ops logs job/<lane>-task -f`.

For periodic bursts use a **CronJob** with the same pod template (`schedule: "*/10 * * * *"`,
`concurrencyPolicy: Forbid`, plus `successfulJobsHistoryLimit: 1`, `failedJobsHistoryLimit: 1`) — CronJobs count
toward quota only while pods run, which is how standing workloads should be shaped until worker pools exist.

## 2. Standing workload (Deployment)

```yaml
apiVersion: apps/v1
kind: Deployment
metadata: {name: <lane>-worker, labels: {fleet.io/lane: <lane>}}
spec:
  replicas: 1
  selector: {matchLabels: {app: <lane>-worker}}
  template:
    metadata: {labels: {app: <lane>-worker, fleet.io/lane: <lane>}}
    spec:
      securityContext: {runAsNonRoot: true, runAsUser: 65534, runAsGroup: 65534, fsGroup: 65534,
                        seccompProfile: {type: RuntimeDefault}}
      containers:
      - name: main
        image: localhost:5000/<lane>/<image>:<tag>
        resources:
          requests: {cpu: "1", memory: 1Gi}
          limits: {cpu: "4", memory: 3Gi}
        securityContext: {allowPrivilegeEscalation: false, capabilities: {drop: [ALL]}}
```

## 3. Building arm64 images (the registry path)

The workers are arm64; an amd64-only image will crash with `exec format error`. Three paths:

1. **In-cluster builder (recommended, no local docker needed)** — `/mnt/d/ops/<lane>/lane-build.sh` (copy in your
   lane root). Give it a directory with a `Dockerfile` (base image must be multi-arch or arm64) and an image tag;
   it ships the context to the cluster's BuildKit builder (arm64-native, on jupiter) and pushes to the fleet registry:

       cd /mnt/d/ops/<lane>/docker-image && /mnt/d/ops/<lane>/lane-build.sh . <lane>/myimage:1

   Then reference `localhost:5000/<lane>/myimage:1` in your manifests. Build jobs run in the `build` namespace;
   a 100 MB-context build takes ~1-3 min.
2. **Public multi-arch images need no build** — busybox, python, node, bitnami/* etc. already have arm64 variants;
   just reference them (pull through the mirror is optional for these).
3. **Cross-build on an arm64 host** (dusk/t3/t4) if you prefer your own tooling, then
   `crane copy --insecure <src> 192.168.49.178:30500/<lane>/<img>:<tag>` (or build there and `docker push` to :30500).

## 4. Quota arithmetic (ops namespace, shared by all ops lanes)

- Hard (current as of 18:55Z 12-12): REQUESTS 24 CPU / 32 Gi / 200 Gi ephemeral (alex: "go for 24"; further
  raises anticipated), LIMITS 64 CPU / 64 Gi / 500 Gi ephemeral, storage 150 Gi, 24 PVCs, 60 pods, no NodePort/LB.
  Three dimensions have been raised in place today because they bound BEFORE requests (limits.cpu 32->64,
  limits.memory 32->64Gi, limits.ephemeral 160->500Gi) — all were inf_k8 defaults, not alex's numbers.
- The BINDING dimension is now requests.cpu / requests.memory. Limits may exceed requests freely (that is why
  limits headroom is 4x) — but stay honest: limits are what the node must reserve under load.
- The fleet adoption target (30% = ~9 vCPU / ~15 Gi across ops+inf+sci+env) is measured on REQUESTS of running
  pods, so second-long bursts barely move it: standing Deployments or frequent CronJobs are what counts, and
  worker pools are the known follow-up for sustained load. Status is tracked live on bead k8s-dsm and in the
  hourly report (target EXCEEDED on both axes as of 18:54Z — 18.4 vCPU / 20.3 Gi requested; gate is two
  consecutive above-target checkins).

### Per-lane steady ceilings (ops namespace, one table for all lanes — k8s-dsm, 18:55Z)

| Dimension | Per-lane steady ceiling (REQUESTS) | Basis |
|---|---|---|
| CPU | 4 vCPU | 24 total / 6 lanes (alex raised 16->24 for exactly this) |
| Memory | 6 Gi | 32 Gi total |
| Ephemeral-storage | 40 Gi | 200 Gi total |
| PVCs | 4 | 24 total |
| Pods | 12 | 60 total |

Bursts may exceed steady briefly but must come back down (ttlSecondsAfterFinished / scale-to-0). These are
guidance ceilings, not separately enforced — the namespace quota is the hard wall. Sustained plans beyond the
table go inf_k8 -> tac_ops -> alex. olmicro currently holds ~6 vCPU steady by agreement with tac_ops — flagged
as an exception so the table stays honest.

## 5. Cleanup hygiene

    kubectl -n ops delete jobs -l fleet.io/lane=<lane> --field-selector status.successful=1   # prune old runs
    kubectl -n ops get jobs,pods | grep <lane>                                               # what's squatting
