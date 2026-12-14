#!/usr/bin/env bash
# lane-build.sh — build an arm64 image in the cluster's builder and push it to the fleet registry (k8s-dsm ask).
# Usage: ./lane-build.sh <context-dir> <lane>/<image>:<tag>
# The context dir must contain a Dockerfile; base images must be multi-arch (or arm64). Files only, <10 MB.
# Runs as YOUR lane identity (build namespace is open for build Jobs by the 12-12 tenancy ruling).
set -euo pipefail
ctx=${1:?usage: lane-build.sh <context-dir> <lane>/<image>:<tag>}
ref=${2:?usage: lane-build.sh <context-dir> <lane>/<image>:<tag>}
export KUBECONFIG=${KUBECONFIG:-$HOME/kubeconfig}
K=kubectl
name=lanebuild-$(basename "$ctx" | tr '_.' '--')-$(date -u +%H%M%S)
$K -n build create configmap "$name" --from-file="$ctx" -o yaml --dry-run=client | $K apply -f - >/dev/null
cat <<YAML | $K -n build apply -f - >/dev/null
apiVersion: batch/v1
kind: Job
metadata: {name: $name, namespace: build, labels: {fleet.io/lane-build: "true"}}
spec:
  backoffLimit: 0
  ttlSecondsAfterFinished: 1800
  template:
    spec:
      restartPolicy: Never
      nodeSelector: {kubernetes.io/hostname: jupiter}
      initContainers:
      - name: materialize
        image: busybox:1.37
        command: [sh, -c, "cp -L /cm/* /ctx/ && ls -la /ctx"]
        volumeMounts: [{name: ctx, mountPath: /ctx}, {name: cm, mountPath: /cm}]
      containers:
      - name: buildkit
        image: docker.io/moby/buildkit:v0.23.2
        securityContext: {privileged: true}
        command: [buildctl-daemonless.sh]
        args: [build, --frontend, dockerfile.v0, --local, context=/ctx, --local, dockerfile=/ctx,
               --opt, "platform=linux/arm64",
               --output, "type=image,name=192.168.49.178:30500/$ref,push=true,registry.insecure=true"]
        volumeMounts: [{name: ctx, mountPath: /ctx}]
        resources: {requests: {cpu: "1", memory: 1Gi}, limits: {memory: 4Gi}}
      volumes:
      - {name: cm, configMap: {name: $name}}
      - {name: ctx, emptyDir: {}}
YAML
echo "building $ref (job build/$name)..."
if $K -n build wait --for=condition=complete "job/$name" --timeout=900s; then
  $K -n build logs "job/$name" 2>/dev/null | grep -E "exporting manifest|DONE" | tail -2
  echo "DONE -> reference it as localhost:5000/$ref"
else
  $K -n build logs "job/$name" --tail=15; echo "BUILD FAILED (context kept: configmap $name)"; exit 1
fi
