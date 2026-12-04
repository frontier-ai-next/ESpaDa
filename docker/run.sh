#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
image=${ESPADA_IMAGE:-espada:preprint}
usage() {
    echo 'Usage: bash docker/run.sh {verify-annotation|check-annotation|annotate|build|verify|check|smoke|smoke-espada [task]|lab}'
}

action=${1:-help}
case "$action" in
    help|-h|--help) usage; exit 0 ;;
    verify-annotation|check-annotation|annotate|build|verify|check|smoke|smoke-espada|lab) shift ;;
    *) usage >&2; exit 2 ;;
esac
if [[ $# -gt 1 || ( $# -gt 0 && "$action" != smoke-espada ) ]]; then usage >&2; exit 2; fi
command -v docker >/dev/null || { echo 'Install Docker Engine on the Linux GPU host.' >&2; exit 1; }

case "$action" in
    verify-annotation|check-annotation) image=${ESPADA_IMAGE:-espada:annotation} ;;
    annotate)
        if [[ -z ${ESPADA_IMAGE:-} ]] && docker image inspect espada:annotation >/dev/null 2>&1; then
            image=espada:annotation
        fi ;;
esac

if [[ "$action" == build || "$action" == verify || "$action" == verify-annotation ]]; then
    args=(--platform linux/amd64 --tag "$image")
    if [[ ${ESPADA_BUILD_NO_CACHE:-0} == 1 ]]; then args+=(--no-cache); fi
    if [[ "$action" == verify-annotation ]]; then args+=(--target annotation); fi
    if [[ -n ${TORCH_CUDA_ARCH_LIST:-} ]]; then args+=(--build-arg TORCH_CUDA_ARCH_LIST); fi
    if [[ -n ${MAX_JOBS:-} ]]; then args+=(--build-arg MAX_JOBS); fi
    docker build "${args[@]}" "$root"
    if [[ "$action" == build ]]; then exit 0; fi
    if [[ "$action" == verify-annotation ]]; then action=check-annotation; else action=check; fi
fi

work="$root/docker-data"
mkdir -p "$work/home" "$root/images" "$root/data" "$root/ESpaDa-Ego-Dataset"
args=(--rm --platform linux/amd64 --gpus "${ESPADA_GPUS:-all}" --shm-size=2g
    --user "$(id -u):$(id -g)" -e USER=espada -e LOGNAME=espada
    --mount "type=bind,src=$work,dst=/work"
    --mount "type=bind,src=$root/images,dst=/opt/espada/images,readonly"
    --mount "type=bind,src=$root/data,dst=/opt/espada/data"
    --mount "type=bind,src=$root/ESpaDa-Ego-Dataset,dst=/opt/espada/ESpaDa-Ego-Dataset"
    --mount "type=bind,src=$root/transfer,dst=/opt/espada/transfer")
if [[ -n ${HF_TOKEN:-} ]]; then args+=(-e HF_TOKEN); fi
if [[ "$action" == annotate ]]; then
    file="$root/environments/docker.env"
    [[ -s "$file" ]] || { echo 'Fill in environments/docker.env from docker.env.example first.' >&2; exit 2; }
    args+=(--env-file "$file" --add-host host.docker.internal:host-gateway)
elif [[ "$action" == lab ]]; then
    args+=(-p "127.0.0.1:${ESPADA_LAB_PORT:-8888}:8888")
fi
exec docker run "${args[@]}" "$image" "$action" "$@"
